# Probe 2 (Resolution): Confidence-Calibrated Resolution Escalation vs Single-Pass

## 1. Single-Pass Resolution Ladder

| Long-Edge (px) | Correct / Total | Acc | Mean Cold Wall-Clock (ms) | Mean Vis. Tokens |
|---:|---:|---:|---:|---:|
| 280 | 51 / 96 | 0.531 | 452.21 | 1900.0 |
| 392 | 51 / 96 | 0.531 | 846.18 | 3556.0 |
| 560 | 49 / 96 | 0.510 | 1577.51 | 7020.0 |

## 2. Adaptive Entropy-Gated Escalation (`280px -> 560px`)

| Route | Thr | Trig | Avg Wall (ms) | Avg Vis. Tok | Gate Acc | Rand Mean±Std | W->R / R->W | vs Single-Pass Ref |
|---|---:|---:|---:|---:|---:|---|---:|---|
| `280px->560px` | 0.70 | 36/96 | 1045.1 | 4527 | 0.521 | 0.523±0.016 | 2 / 3 | 392px: -0.010 (p=1.000, Δt=+199ms); 560px: +0.010 (p=1.000, Δt=-532ms) |
| `280px->560px` | 0.78 | 26/96 | 877.7 | 3793 | 0.521 | 0.527±0.015 | 1 / 2 | 392px: -0.010 (p=1.000, Δt=+32ms); 560px: +0.010 (p=1.000, Δt=-700ms) |
| `280px->560px` | 0.85 | 22/96 | 812.5 | 3500 | 0.531 | 0.523±0.016 | 1 / 1 | 392px: +0.000 (p=1.000, Δt=-34ms); 560px: +0.021 (p=0.693, Δt=-765ms) |
| `280px->560px` | 0.90 | 14/96 | 679.9 | 2920 | 0.521 | 0.529±0.011 | 0 / 1 | 392px: -0.010 (p=1.000, Δt=-166ms); 560px: +0.010 (p=1.000, Δt=-898ms) |
