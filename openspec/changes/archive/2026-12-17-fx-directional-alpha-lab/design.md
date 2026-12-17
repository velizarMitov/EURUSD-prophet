# Design: fx-directional-alpha-lab

## Architecture & Isolation

All directional-alpha research lives strictly in `src/fx_directional_lab/` and writes only to `results/fx_directional_lab/` and gitignored `research_models/fx_directional_lab/`. Production serving (`api.py`) never runs models or fetches external URLs; `src/fx_regime_adaptive/view.py` reads pre-computed JSON summaries from `results/fx_directional_lab/summary.json` read-only and returns `{available: false}` if absent.

## Key Technical Decisions

### D1 — Realistic Net-of-Spread Cost Model (Family A)
- Extract the empirical 75th-percentile spread per Berlin hour-of-day from `results/fx_ny_orb/live/EURUSD_h1.csv` (4,119 live MT5 H1 bars) and convert MT5 points (`1 point = 1e-5`) into basis points (`bps`), plus `0.4 bps` round-trip slippage.
- Exclude broker rollover hours (`22:00`, `23:00`, `00:00` Berlin) from all intraday trade entries because bid spreads widen 4–6× during NY 17:00 rollover.

### D2 — Causal Fixed-Width Fractional Differentiation (`FracDiff`)
- Weights: $w_0 = 1$, $w_k = -w_{k-1} \frac{d - k + 1}{k}$, truncated at $|w_k| < 10^{-4}$ (max window 120 bars).
- Minimum stationarity order $d^* \in \{0.1, 0.2, \dots, 0.9\}$ is selected via Augmented Dickey-Fuller (`statsmodels` or pure-scipy OLS ADF $t$-stat < -2.86, $p < 0.05$) strictly on each fold's training slice — never on evaluation rows.

### D3 — Causal Information-Driven Range Bars from M15 (`EURUSD_m15.csv`)
- Iterate chronologically across 350,000 EUR/USD M15 bars (`2012–2026`). Close a Range Bar whenever `running_high - running_low >= bar_threshold` (where `bar_threshold` is calibrated on the initial training block to the median 2-hour range, ~`0.0020` = 20 pips, ~10× the London/NY spread).
- Predict the sign of the next Range Bar using strictly causal features from completed prior Range Bars (momentum, bar duration / speed, tick-volume intensity, FracDiff z-score, London/NY session flag) and score **net of spread + slippage**.

### D4 — Cross-Fitted Double Machine Learning (Double ML, Family B)
- On `results/macro_panel/panel_monthly.csv` + ALFRED `__firstprint.csv` vintages (strictly respecting `publication_date <= month_end`), define causal macro surprises $T_{i,t} = \Delta x^{\text{firstprint}}_{i,t} - \widehat{\Delta x}_{i,t|t-1}$ (rolling causal AR(1) expectation) for CPI YoY diff, Unemployment diff, and 3M/10Y yield spread change.
- Run chronological K-fold cross-fitting (`TimeSeriesSplit` / expanding blocks): residualise $Y_{i,t} - \hat{m}(W_{i,t})$ and $T_{i,t} - \hat{e}(W_{i,t})$ using Ridge nuisance models on confounders $W$ (VIX, US equity 1M return, 12M FX momentum, carry level), then estimate $\hat{\theta} = \frac{\sum \tilde{T}\tilde{Y}}{\sum \tilde{T}^2}$ with month-clustered block-bootstrap CI and evaluate the out-of-sample directional accuracy of the causal score.

### D5 — US CPI Intraday Post-Announcement Drift & FOMC Hawkish–Dovish Tone Index
- **US CPI Drift (`H_macro.2`):** Align `CPIAUCSL__firstprint.csv` `publication_date` (`2012–2026`) with `results/eurusd_m15.csv`. Define causal CPI surprise = `actual_mom_pct - rolling_12m_median_mom_pct`. Enter **15 minutes after** the 14:30 Berlin (08:30 NY) release (at the 14:45 bar close, avoiding the initial spike and wide release spread) in the macro-consistent direction (`CPI surprise > 0 → USD stronger → EURUSD short`; `< 0 → long`) and hold to `21:00` Berlin, scored net of spread + slippage.
- **FOMC Tone (`H_macro.3`):** Download & cache official FOMC press-release HTML statements from `federalreserve.gov/newsevents/pressreleases/monetaryYYYYMMDDa.htm` for dates in `results/fomc_dates.csv` (`2008–2026`) into `results/fx_directional_lab/fomc_tone_cache.csv`. Score each statement with a deterministic central-bank Hawkish/Dovish lexicon (inflation/tightening/restrictive/rate hike vs accommodative/downside/easing/cut/patient), compute $\Delta\text{Tone}_t = \text{Tone}_t - \text{Tone}_{t-1}$, and test causal walk-forward prediction of 1M post-FOMC EUR/USD direction (higher Hawkish delta → USD stronger → EURUSD down).

### D6 — Separate Pre-Registered Families & `/fx-lab` UI
- Family A (`family_size = 4`, $\alpha = 0.0125$) and Family B (`family_size = 3`, $\alpha = 0.016667$) each have their own committed `PRE_REGISTRATION.{json,md}` digest gate and separate rows in `results/fx_directional_lab/fx_directional_lab_hypothesis_log.csv`.
- `static/fx_lab.html` gets clean client-side tabs (`NY Range Lab` | `Посока & Ценова Алфа` | `Макро Double ML & FOMC`) served from the existing `/fx-lab` and `/api/fx-lab` endpoints without changing any other page or route.
