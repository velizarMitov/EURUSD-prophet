# fx-directional-alpha-lab — Pre-registration

> **Simulated historical research only (net of empirical hour-of-day spread + slippage for intraday cells; gross of swap/carry for monthly macro cells) — not a trading recommendation.**

- Created UTC: `2026-12-17T18:54:16+00:00`
- Config SHA-256: `7a0db48b3570a65155598c75f85044889715d25ac606651235e48592c168b79e`

## Family A — `selective_h1_and_bars` (`family_size = 4`, Bonferroni `alpha = 0.012500`)

| Cell | Hypothesis | Primary metric | KEEP rule |
|---|---|---|---|
| `H_dir_net.1` | Selective H1 Direction + Volatility Gate (net of empirical spread + slippage) | Mean net return (bps/trade) | 98.75% block-CI lower > 0 |
| `H_dir_net.2` | Causal FracDiff features vs standard log-returns (same H1 folds) | Mean log-loss diff (FracDiff − Base) | 98.75% block-CI upper < 0 |
| `H_dir_net.3` | Information-Driven M15 Range Bars direction (net of spread + slippage) | Mean net return (bps/trade) | 98.75% block-CI lower > 0 |
| `H_dir_net.4` | Selective H1 + FracDiff 4H London/NY Hold (net of spread + slippage) | Mean net return (bps/trade) | 98.75% block-CI lower > 0 |

## Family B — `macro_causal_and_tone` (`family_size = 3`, Bonferroni `alpha = 0.016667`)

| Cell | Hypothesis | Primary metric | KEEP rule |
|---|---|---|---|
| `H_macro.1` | Cross-fitted Double ML on ALFRED first-print G10 macro surprises | OOS directional return (bps/trade, causal score) | 98.33% month-block CI lower > 0 |
| `H_macro.2` | US CPI Post-Announcement Drift (`14:45 → 21:00` Berlin, net of spread) | Mean net return (bps/event) | 98.33% event-block CI lower > 0 |
| `H_macro.3` | Official FOMC Hawkish–Dovish Tone Delta → 1M EUR/USD direction | Mean directional return (bps/meeting) | 98.33% event-block CI lower > 0 |

## Pinned input digests

- `eurusd_h1`: `e217d8f085106d0011a535b126fe2a25bfe168923dda696959092e30245b495f`
- `eurusd_m15`: `6d235bdb92b4d2b3881eb61c65bc576e299cf21c5af1ae2c9ddf22568c6c683d`
- `fomc_dates`: `7912c9edd8f7f16263f9156ad474ad57671cf0e6759cd704fe58c32c2ec16c4d`
- `fomc_tone_cache`: `76df87bc95396da4b32c4e67d5da785280fdb828c0b507aa75018208fbfb2aa5`
- `macro_panel`: `c7fccc7cc0356c916ed817477db65db8ea0bb32123c43c7c8f97cc0ab14c6d56`
- `spread_h1`: `2efa18be161c82539dad10aa0db4dcdef482830d9bf1941a3f389f3ec8536fc6`
