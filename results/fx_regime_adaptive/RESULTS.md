# fx-regime-adaptive-range — Out-of-Sample Evaluation Results

> **Size forecast only (NY session bid range, gross of cost) — not a trading signal.**

- Generated UTC: `2026-12-17T18:14:13+00:00`
- OOS period: `2023-07-03 .. 2026-08-03` (`7` expanding 6-month folds, `800` OOS days × `6` standard pairs)
- Pairs: `EURUSD, GBPUSD, AUDUSD, USDJPY, USDCHF, USDCAD`
- Bonferroni bar: `alpha = 0.008333` (`0.05 / 6`), 5-day moving-block bootstrap

## Pooled Cross-Pair Scoreboard vs Static HAR-X

| Model | Pooled MSE | ΔMSE | ΔMSE % | 99.17% Block-Bootstrap CI | Verdict |
|---|---:|---:|---:|---|---|
| `static_harx` | 0.155282 | +0.000000 | +0.00% | `—` | **REFERENCE** |
| `hmm_harx` | 0.155304 | +0.000021 | +0.01% | `[-0.000958, +0.001004]` | **DROP** |
| `kalman_harx` | 0.154349 | -0.000934 | -0.60% | `[-0.004368, +0.001862]` | **DROP** |
| `catboost` | 0.165719 | +0.010437 | +6.72% | `[+0.003611, +0.017897]` | **DROP** |
| `tabm` | 0.173151 | +0.017869 | +11.51% | `[+0.009442, +0.026016]` | **DROP** |
| `tabpfn` | 0.156356 | +0.001074 | +0.69% | `[-0.003440, +0.005830]` | **DROP** |
| `itransformer` | 0.157221 | +0.001939 | +1.25% | `[-0.003372, +0.006900]` | **DROP** |

## Per-Pair ΔMSE % vs Static HAR-X (Descriptive)

| Pair | Static HAR-X MSE | `hmm_harx` | `kalman_harx` | `catboost` | `tabm` | `tabpfn` | `itransformer` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `EURUSD` | 0.149372 | +1.37% | -0.27% | +10.84% | +12.15% | +4.05% | +1.06% |
| `GBPUSD` | 0.137155 | -0.84% | +0.52% | +3.16% | +10.38% | -1.78% | +0.36% |
| `AUDUSD` | 0.155327 | +0.27% | +0.75% | +1.91% | +6.24% | -1.33% | -1.06% |
| `USDJPY` | 0.202627 | -0.12% | -1.87% | +8.64% | +15.59% | +1.46% | +6.79% |
| `USDCHF` | 0.136534 | -0.34% | -2.31% | +8.04% | +16.66% | +1.43% | -0.20% |
| `USDCAD` | 0.150680 | -0.32% | -0.08% | +7.07% | +7.17% | -0.00% | -1.51% |

## Operational PSI Feature Drift (Latest 30 Trading Days)

- Overall level: **ERROR** · max PSI = `3.1611` (`USDJPY` / `log_ny_range_ma20`)
