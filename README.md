# Vibration Trend Classification and Onset Estimation

[![make.fun · u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/Van7art/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08-entry/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/Van7art/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08-entry/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

Reads an irregularly sampled vibration series, identifies its underlying trend and estimates the start of any lasting or temporary change.

`main.py` (Python 3.13, standard library only) reads one JSON line `{"timestamps": [...], "values": [...]}` from `$MAKEFUN_INPUT_DIR/<id>.in` and writes one JSON line `{"label": ..., "onset_time": ...}` to `$MAKEFUN_OUTPUT_DIR/<id>.out`.

Labels: `sustained_rise`, `step_stable`, `spike_recovery`, `no_change`, `insufficient_data` (rules A/B/C from the bounty brief). Method: log-space pipeline — inactive-floor masking, neighbour-median glitch rejection, sliding-window-median CUSUM scan with two-constant split refinement, then peak/end shape classification. Deterministic, ~0.1–0.4 s per case.

Dev examples: 8/8 pass, worst onset error 0.36 days (tolerance 4 days).

Built by an AI agent for [make.fun's "Vibration Trend Classification and Onset Estimation" bounty](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08), $20 in USDC.
