# fx-directional-alpha-lab — Out-of-Sample Evaluation Results

> **Simulated historical research only (net of empirical hour-of-day spread + slippage for intraday cells; gross of swap/carry for monthly macro cells) — not a trading recommendation.**

- Generated UTC: `2026-12-17T18:55:22+00:00`
- Cost model (Family A): `results/fx_ny_orb/live/EURUSD_h1.csv`, London/NY median round-trip cost = `0.84 bps` (75th-pct spread + `0.4 bps` slippage), rollover blocked `[0, 22, 23]` Berlin

## Family A — `selective_h1_and_bars` (Bonferroni `alpha = 0.012500`)

| Cell | Experiment | Trades / Obs | Value | Bonferroni CI | Verdict |
|---|---|---:|---:|---|---|
| `H_dir_net.1` | Selective H1 Direction + Volatility Gate (1H hold, net of spread) | 1929 | `-0.7610` | `[-1.3570, -0.2290]` | **DROP** |
| `H_dir_net.2` | Causal FracDiff vs Standard Log-Returns (H1 OOS log-loss diff) | 33706 | `+0.0003` | `[-0.0001, +0.0007]` | **DROP** |
| `H_dir_net.3` | Information-Driven Range Bars (thr=19.2 pips, net of spread) | 5198 | `-0.0300` | `[-0.5560, +0.4760]` | **DROP** |
| `H_dir_net.4` | Selective H1 + FracDiff 4H London/NY Hold (net of spread) | 643 | `-0.7330` | `[-3.2640, +1.8290]` | **DROP** |

## Family B — `macro_causal_and_tone` (Bonferroni `alpha = 0.016667`)

| Cell | Experiment | Events / Obs | Value (bps) | Bonferroni CI | Verdict |
|---|---|---:|---:|---|---|
| `H_macro.1` | Cross-Fitted Double ML on ALFRED First-Print G10 Macro Surprises (1M) | 578 | `+13.871` | `[-22.244, +63.796]` | **DROP** |
| `H_macro.2` | US CPI Post-Announcement Drift (14:45 -> 21:00 Berlin, net of spread) | 141 | `+1.062` | `[-6.940, +9.174]` | **DROP** |
| `H_macro.3` | Official FOMC Hawkish-Dovish Tone Delta -> 1M EUR/USD Direction | 113 | `-6.418` | `[-57.472, +43.419]` | **DROP** |

### Double ML Partialling-Out Causal Effects (bps per 1-SD ALFRED first-print surprise)

| Treatment (Foreign − US) | θ (bps / 1 SD) | 98.33% Month-Block CI | Excludes 0? |
|---|---:|---|---|
| `cpi_diff_surprise` | `-6.94` | `[-59.08, +22.28]` | `no` |
| `unemp_diff_surprise` | `+4.37` | `[-28.79, +67.37]` | `no` |
| `rate3m_diff_surprise` | `+27.93` | `[-39.56, +70.76]` | `no` |
| `yield10y_diff_surprise` | `-23.75` | `[-44.74, +7.16]` | `no` |
