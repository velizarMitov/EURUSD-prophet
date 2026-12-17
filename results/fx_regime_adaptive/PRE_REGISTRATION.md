# fx-regime-adaptive-range — Pre-registration

> **Size forecast only (NY session bid range, gross of cost) — not a trading signal.**

- Created UTC: `2026-12-17T17:59:46+00:00`
- Config SHA-256: `4326a3c642d069c6670bef0a465e7015fd3cc39b3ea6725b41f39ac557cafb5c`
- Pairs (standard quotes): `EURUSD, GBPUSD, AUDUSD, USDJPY, USDCHF, USDCAD`
- Reference baseline: static expanding-window `HAR-X` (13 scale-free pre-session features)
- Primary family size: `6`, Bonferroni alpha: `0.008333` (one-sided 5-day day-block bootstrap on pooled cross-pair MSE diff < 0)

## Registered pooled hypotheses

| # | Challenger | Reference | Cell |
|---|---|---|---|
| 1 | `hmm_harx` | `static_harx` | `H_adapt.1_hmm_harx_vs_harx` |
| 2 | `kalman_harx` | `static_harx` | `H_adapt.2_kalman_harx_vs_harx` |
| 3 | `catboost` | `static_harx` | `H_adapt.3_catboost_vs_harx` |
| 4 | `tabm` | `static_harx` | `H_adapt.4_tabm_vs_harx` |
| 5 | `tabpfn` | `static_harx` | `H_adapt.5_tabpfn_vs_harx` |
| 6 | `itransformer` | `static_harx` | `H_adapt.6_itransformer_vs_harx` |

## Pinned input digests

- `AUDUSD:AUDUSD_h1.csv`: `9375625c4c38a50ef96477e14d3759c22a4f7b19892cf490113b971add465fe0`
- `EURUSD:EURUSD_h1.csv`: `d2a89d5539c99b8352facff643cf7145ac85fa831fe6d8f4cb4e173aeda37376`
- `GBPUSD:GBPUSD_h1.csv`: `c8522da7070787c932dae809a79d6839e78b9b5522ac58be002e490c87a62f05`
- `USDCAD:CADUSD_h1.csv`: `6fe886c6e3c63c6199fafa9b91c76d9b7077d36878c154d0de664da5ac52ab75`
- `USDCHF:CHFUSD_h1.csv`: `b139e6bc95b85cea6e5336c35dd8a347eab6ca15cce17e65bfd665bc35952e36`
- `USDJPY:JPYUSD_h1.csv`: `35096abfc27a34cc053187e9414a8beb386503205f31bd303e31ad15a9ce9170`
- `fomc_dates.csv`: `7912c9edd8f7f16263f9156ad474ad57671cf0e6759cd704fe58c32c2ec16c4d`
