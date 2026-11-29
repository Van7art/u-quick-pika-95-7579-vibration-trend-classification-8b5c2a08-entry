#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Approach (reimplemented from scratch in this session):
  * Work in log space: vibration amplitudes are positive and changes are
    multiplicative, so a log transform turns level shifts into additive
    steps and makes noise roughly homoscedastic.
  * Split off low "floor" readings logged during inactive periods: the
    value distribution is split at its largest multiplicative gap, but
    only when the low cluster interleaves in time with the active ones
    (or the gap is enormous and the low values are absolutely tiny), so
    a genuine step down/up in level is never mistaken for a floor.
  * Remove isolated sensor glitches: a reading far from the median of
    its +-3 neighbours while those neighbours agree with each other.
  * Apply the insufficient-data rules A (fewer than 15 active readings)
    and B (active span under 14 days) on the active readings.
  * Scan the rolling-median-smoothed log series for a sustained upward
    level shift with sliding window medians (a CUSUM-flavoured scan),
    then refine the split with the best two-constant (piecewise-constant)
    fit found by prefix sums.
  * Confirm the change (enough readings and time span on both sides of
    the split, per the rules) and classify the post-onset shape:
    spike_recovery when the series ends near the baseline after a clear
    peak, sustained_rise when it is still climbing late in the post
    period, otherwise step_stable.
  * Onset is the first sustained departure from the level the change
    actually starts from.  A rise is dated from the slope change
    where the local trend turns upward (a recurring operating level
    above the original baseline must not be mistaken for the rise
    itself); a step or spike is dated from the first sustained
    crossing of a fraction of its departure on the smoothed series,
    linearly interpolated between the bracketing readings, so an
    onset that falls in a sampling gap is dated inside the gap
    instead of at a neighbouring reading.
  * With no confirmed change, test rule C (a short elevated tail at the
    very end) and otherwise answer no_change.

Standard library only, deterministic, O(n log n) with small constants.
"""

import bisect
import json
import math
import os
import sys


# ------------------------------------------------------------------ utils ---

def median(xs):
    """Median of a non-empty sequence (caller's list is not mutated)."""
    s = sorted(xs)
    n = len(s)
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def robust_sigma(residuals):
    """Robust sigma from the median absolute deviation."""
    if not residuals:
        return 0.05
    c = median(residuals)
    return 1.4826 * median([abs(x - c) for x in residuals])


def slope(xs, ys):
    """Least-squares slope of ys against xs (0 when degenerate)."""
    n = len(xs)
    if n < 3:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den <= 1e-12:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


# ------------------------------------------------------------------ floor ---

def find_floor(times, values):
    """Boolean mask of low floor (inactive-period) readings.

    Repeatedly split the remaining values at the largest ratio gap
    between consecutive sorted values.  A split is accepted only if
    the low cluster recurs among the active readings in time, or the
    gap is at least 4x and the low values are at most 0.30 absolute.
    A second, weaker round is not allowed (it would risk eating a
    genuine step), so the second pass needs a 3x gap.
    """
    n = len(values)
    floor = [False] * n
    rest = list(range(n))
    for rnd in range(2):
        if len(rest) < 4:
            break
        order = sorted(rest, key=lambda i: values[i])
        vals = [values[i] for i in order]
        best_ratio, best_j = 1.0, -1
        for j in range(len(vals) - 1):
            if vals[j] <= 0:
                continue
            r = vals[j + 1] / vals[j]
            if r > best_ratio:
                best_ratio, best_j = r, j
        if best_j < 0 or best_ratio < 1.5:
            break
        k = best_j + 1
        if k > 0.55 * len(vals):
            break
        low_idx, high_idx = order[:k], order[k:]
        lo_t = [times[i] for i in low_idx]
        hi_t = [times[i] for i in high_idx]
        overlap = sum(1 for x in lo_t if min(hi_t) <= x <= max(hi_t)) / len(lo_t)
        accept = (overlap >= 0.5 and best_ratio >= 1.5) or (
            best_ratio >= 4.0 and max(vals[:k]) <= 0.30)
        if rnd == 1 and best_ratio < 3.0:
            accept = False
        if not accept:
            break
        for i in low_idx:
            floor[i] = True
        rest = high_idx
    return floor


# --------------------------------------------------------------- glitches ---

def find_glitches(y):
    """Isolated outliers in the log series (active order).

    A reading is a glitch when it sits more than log(2.2) from the
    median of its +-3 neighbours while the neighbours themselves span
    less than log(2.0): the agreement requirement keeps genuine step
    edges (half the neighbours on each side) from being flagged.
    """
    n = len(y)
    glitch = [False] * n
    if n < 5:
        return glitch
    for i in range(n):
        nb = [y[j] for j in range(max(0, i - 3), min(n, i + 4)) if j != i]
        if len(nb) < 4:
            continue
        if abs(y[i] - median(nb)) > math.log(2.2) and \
                max(nb) - min(nb) < math.log(2.0):
            glitch[i] = True
    return glitch


def rolling_median(y, w=5):
    """Centred rolling median, window shrinking at the edges."""
    n = len(y)
    half = w // 2
    return [median(y[max(0, i - half):min(n, i + half + 1)])
            for i in range(n)]


class WindowMedian:
    """Fixed-size sliding median, advanced one element at a time."""

    def __init__(self, vals):
        self.s = sorted(vals)

    def replace(self, old, new):
        i = bisect.bisect_left(self.s, old)
        if i < len(self.s) and self.s[i] == old:
            del self.s[i]
        bisect.insort(self.s, new)

    def value(self):
        n = len(self.s)
        m = n // 2
        if n % 2:
            return self.s[m]
        return 0.5 * (self.s[m - 1] + self.s[m])


# ------------------------------------------------------------ changepoint ---

def best_two_level(times, s, near, window=30):
    """Best two-constant split near index `near` (CUSUM split).

    Prefix sums make every candidate hinge O(1).  Returns
    (hinge, pre_mean, post_mean) or None when no hinge satisfies the
    confirmation spans (10 days before, 14 days after).
    """
    m = len(times)
    if m < 13:
        return None
    ps = [0.0] * (m + 1)
    ps2 = [0.0] * (m + 1)
    for i in range(m):
        ps[i + 1] = ps[i] + s[i]
        ps2[i + 1] = ps2[i] + s[i] * s[i]

    def sse(a, b):
        cnt = b - a
        if cnt <= 0:
            return 0.0
        tot = ps[b] - ps[a]
        return (ps2[b] - ps2[a]) - tot * tot / cnt

    lo = max(6, near - window)
    hi = min(m - 7, near + window)
    best = None
    for h in range(lo, hi + 1):
        if times[h - 1] - times[0] < 10.0:
            continue
        if times[m - 1] - times[h] < 14.0:
            continue
        err = sse(0, h) + sse(h, m)
        if best is None or err < best[0]:
            best = (err, h)
    if best is None:
        return None
    h = best[1]
    return h, ps[h] / h, (ps[m] - ps[h]) / (m - h)


def first_departure(times, s, base, level, start, stop):
    """First sustained crossing of `level` on the smoothed series.

    The crossing must hold above `level` and stay above the midpoint
    between base and level for the next two readings, so a lone noisy
    reading cannot trigger it.  The returned time is linearly
    interpolated between the last below-level reading and the crossing
    reading, so an onset inside a sampling gap is dated inside it.
    """
    mid = base + 0.5 * (level - base)
    stop = min(stop, len(times) - 2)
    for i in range(max(0, start), stop):
        if s[i] > level and s[i + 1] > mid and s[i + 2] > mid:
            if i == 0 or s[i - 1] >= level:
                return times[i]
            span = s[i] - s[i - 1]
            if span <= 1e-12:
                return times[i]
            frac = (level - s[i - 1]) / span
            frac = min(max(frac, 0.0), 1.0)
            return times[i - 1] + frac * (times[i] - times[i - 1])
    return None


def tail_slope(tpost, spost):
    """Log-slope over the last half of the post-onset span."""
    if len(tpost) < 4:
        return 0.0
    cut = tpost[0] + 0.5 * (tpost[-1] - tpost[0])
    xs = [t for t in tpost if t >= cut]
    ys = [spost[i] for i, t in enumerate(tpost) if t >= cut]
    return slope(xs, ys) if len(xs) >= 3 else 0.0


def rise_onset(ct, s, h, thr):
    """Onset of a gradual rise: where the local slope changes most
    (flat before, rising after), searching back up to 30 days from
    the two-constant split.

    A recurring operating level above the original baseline can make
    a pure level-crossing estimator fire on the earlier level shift,
    so the onset is dated from the slope change instead.  Among
    near-tied slope-change candidates, the earliest one whose
    smoothed level has already left its before-window median is
    preferred: a candidate still sitting on the old level (a noisy
    reading just before the true departure) is skipped in favour of
    the first reading that has actually departed.
    """
    j0 = 0
    while j0 < h and ct[h] - ct[j0] > 30.0:
        j0 += 1
    scored = []
    for j in range(max(6, j0), h + 1):
        bi = list(range(max(0, j - 8), j + 1))
        ai = list(range(j, min(len(ct), j + 9)))
        if len(bi) < 5 or len(ai) < 5:
            continue
        bb = slope([ct[i] for i in bi], [s[i] for i in bi])
        ba = slope([ct[i] for i in ai], [s[i] for i in ai])
        if ba <= 0.005:
            continue
        scored.append((ba - bb, j, median([s[i] for i in bi])))
    if not scored:
        return None
    best = max(x[0] for x in scored)
    near = [x for x in scored if x[0] >= 0.75 * best]
    departed = [x for x in near if s[x[1]] > x[2] + 0.25 * thr]
    pick = departed[0] if departed else near[0]
    return ct[pick[1]]


# -------------------------------------------------------------- classify ----

def classify(times, values):
    n = len(times)
    if n == 0:
        return "insufficient_data", None

    floor = find_floor(times, values)
    at = [times[i] for i in range(n) if not floor[i]]
    av = [values[i] for i in range(n) if not floor[i]]

    # Rules A / B on active readings (glitches still count as readings).
    if len(at) < 15:
        return "insufficient_data", None
    if at[-1] - at[0] < 14.0:
        return "insufficient_data", None

    y = [math.log(x) for x in av]
    glitch = find_glitches(y)
    ct = [at[i] for i in range(len(at)) if not glitch[i]]
    cy = [y[i] for i in range(len(y)) if not glitch[i]]
    if len(ct) < 15:
        return "insufficient_data", None

    s = rolling_median(cy, 5)
    sigma = max(0.02, robust_sigma([cy[i] - s[i] for i in range(len(cy))]))
    thr = max(0.13, 1.2 * sigma)

    # --- scan for a sustained upward shift with window medians --------
    m = len(ct)
    W = 10
    candidates = []
    if m >= 2 * W + 2:
        pre = WindowMedian(s[0:W])
        post = WindowMedian(s[W:2 * W])
        for k in range(W, m - W + 1):
            if k > W:
                pre.replace(s[k - W - 1], s[k - 1])
                if k + W - 1 < m:
                    post.replace(s[k - 1], s[k + W - 1])
            diff = post.value() - pre.value()
            if diff >= thr:
                candidates.append((diff, k))
    candidates.sort(key=lambda c: (-c[0], c[1]))

    # --- refine each candidate, confirm it, classify its shape --------
    for _diff, k in candidates[:3]:
        fit = best_two_level(ct, s, k)
        if fit is None:
            continue
        h, _pre_mean, _post_mean = fit
        if h < 6 or m - h < 7:
            continue
        if ct[h - 1] - ct[0] < 10.0 or ct[-1] - ct[h] < 14.0:
            continue
        # Baseline = original level (first readings), so a slow rise is
        # measured against where it started, not where it was just
        # before the split.
        base = median(s[:max(6, min(15, h))])
        spost, tpost = s[h:], ct[h:]
        span = tpost[-1] - tpost[0]
        npost = len(spost)
        peak = max(spost)
        end_level = median(spost[max(0, npost - max(3, npost // 4)):])
        d_peak = peak - base
        d_end = end_level - base
        if d_peak < thr:
            continue

        def level_between(f0, f1):
            a = tpost[0] + f0 * span
            b = tpost[0] + f1 * span
            seg = [spost[i] for i in range(npost) if a <= tpost[i] <= b]
            return median(seg) if seg else end_level

        lvl_mid = level_between(0.50, 0.70)

        # Spike: ends near the baseline after a clear peak.
        if d_end <= 0.60 * d_peak and (peak - end_level) >= 0.18:
            lvl = base + 0.40 * d_peak
            on = first_departure(ct, s, base, lvl, max(0, h - 10), h + 5)
            return "spike_recovery", on if on is not None else ct[h]

        # Rise: still climbing in the late post period.
        rising = end_level - lvl_mid >= 0.08
        sl = tail_slope(tpost, spost)
        if sl > 0 and sl * 0.4 * span >= 0.12 and end_level > lvl_mid + 0.02:
            rising = True
        if rising:
            # Onset = the slope change where the rise begins.  A pure
            # level crossing from the original baseline would fire on
            # an earlier recurring operating level, so the onset is
            # dated from where the local slope turns upward and the
            # level has actually left its before-window median.
            on = rise_onset(ct, s, h, thr)
            if on is None:
                lvl = base + max(0.10 * d_end, 0.6 * thr)
                on = first_departure(ct, s, base, lvl, 0, h + 1)
            return "sustained_rise", on if on is not None else ct[h]

        # Step: onset = first sustained crossing of the half-way level.
        lvl = base + 0.5 * (end_level - base)
        on = first_departure(ct, s, base, lvl, max(0, h - 15), h + 5)
        return "step_stable", on if on is not None else ct[h]

    # --- no confirmed change: rule C (short elevated tail) ------------
    base_all = median(s[:-6]) if m > 8 else median(s)
    for k in range(5, 1, -1):
        if m - k < 6:
            continue
        tail = s[m - k:]
        base = median(s[:m - k])
        if abs(base - base_all) > 0.3:
            base = base_all
        if not all(x >= base + thr for x in tail):
            continue
        if s[m - k - 1] > base + 0.5 * thr:
            continue  # departure is not only at the very end
        if tail[-1] - base < 0.5 * (tail[0] - base):
            continue  # decays inside the tail: a restart transient
        tail_level = median(tail)
        ret = False
        for i in range(0, m - k - 5):
            win = s[i:i + 6]
            if median(win) >= base + thr and \
                    abs(median(win) - tail_level) <= 0.15:
                ret = True  # return to an earlier high regime
                break
        if ret:
            continue
        # Time condition on the full active timestamps (glitches kept).
        t_first = ct[m - k]
        prev_act = None
        for x in at:
            if x < t_first:
                prev_act = x
            else:
                break
        if prev_act is None:
            continue
        if at[-1] - 0.5 * (prev_act + t_first) < 7.0:
            return "insufficient_data", None
    return "no_change", None


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        return 0
    for name in names:
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        try:
            with open(os.path.join(in_dir, name), "r", encoding="utf-8") as f:
                data = json.loads(f.read())
            t = [float(x) for x in data["timestamps"]]
            v = [float(x) for x in data["values"]]
            label, onset = classify(t, v)
            if onset is not None:
                onset = round(min(max(onset, t[0]), t[-1]), 4)
            out = {"label": label, "onset_time": onset}
        except Exception:
            try:
                with open(os.path.join(in_dir, name), "r", encoding="utf-8") as f:
                    data = json.loads(f.read())
                n = len(data["timestamps"])
                out = {"label": "insufficient_data" if n < 15 else "no_change",
                       "onset_time": None}
            except Exception:
                out = {"label": "no_change", "onset_time": None}
        with open(os.path.join(out_dir, stem + ".out"), "w", encoding="utf-8") as f:
            f.write(json.dumps(out) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
