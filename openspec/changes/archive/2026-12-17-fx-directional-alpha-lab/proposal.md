# Proposal: fx-directional-alpha-lab

## Why

Pure time-bar OHLC direction models on daily and hourly EUR/USD bars have repeatedly failed out-of-sample or could not clear transaction costs when trading every bar. The two remaining unexplored avenues from Stefan Jansen's *Machine Learning for Trading (3rd ed.)* and our own proven volatility models are:

1. **Selective H1 Direction + Volatility Gate, Fractional Differentiation (`FracDiff`), and Information-Driven Range Bars (Net of Spread)** — testing whether filtering the repository's previously validated H1 directional signal by confidence and volatility-to-cost ratio, preserving price memory via fixed-width Fractional Differentiation, or sampling on volatility/range clocks clears realistic hour-of-day MT5 spreads plus slippage.
2. **External Macro & Central Bank Alpha (Double Machine Learning + FOMC Hawkish–Dovish Tone Index)** — testing information outside OHLC bars using ALFRED first-print macro surprises (`CPI`, `Unemployment`, `3M/10Y Yields`), cross-fitted Double ML (Chernozhukov / Jansen Ch. 15), post-announcement intraday CPI drift on 14 years of M15 data, and official FOMC statement tone deltas (`federalreserve.gov`, Jansen Ch. 24).

## What Changes

- Add an isolated research package `src/fx_directional_lab/` with zero writes under `models/`, zero modifications to SHA-256-protected files, and zero broker order-execution calls.
- Implement **Family A (`selective_h1_and_bars`)**:
  - Empirical hour-of-day EUR/USD spread table from `results/fx_ny_orb/live/EURUSD_h1.csv` + `0.4 bps` slippage, excluding Berlin rollover hours (`22:00–00:00`).
  - Causal fixed-width **Fractional Differentiation** (`FracDiff`, $d^*$ selected on train-only via ADF $p < 0.05$).
  - Causal **Information-Driven Range Bars** built from 350,000 EUR/USD M15 bars (`2012–2026`).
  - Expanding walk-forward evaluation of 4 pre-registered net-of-cost hypotheses (`H_dir_net.1` Selective H1 + Vol Gate, `H_dir_net.2` FracDiff vs Log-Returns, `H_dir_net.3` Range-Bar Direction, `H_dir_net.4` 4H London/NY Hold) at Bonferroni $\alpha = 0.05 / 4 = 0.0125$.
- Implement **Family B (`macro_causal_and_tone`)**:
  - Cross-fitted **Double Machine Learning (Double ML)** partialling-out estimator on ALFRED first-print G10 macro surprises (`results/macro_panel/`).
  - Intraday **US CPI Post-Announcement Drift** (`entry = publication + 15m`, hold to NY close, net of spread) on 14 years of `results/eurusd_m15.csv`.
  - Official **FOMC Statement Hawkish–Dovish Tone Index & Tone Delta** fetcher/cache (`federalreserve.gov` + `results/fomc_dates.csv`) with deterministic lexicon scoring.
  - Expanding walk-forward evaluation of 3 pre-registered hypotheses (`H_macro.1` Double ML G10 Macro Surprises, `H_macro.2` US CPI Post-Announcement Drift Net of Spread, `H_macro.3` FOMC Hawkish–Dovish Tone Delta → 1M EUR/USD) at Bonferroni $\alpha = 0.05 / 3 = 0.0167$.
- Surface both families read-only inside the existing dedicated `/fx-lab` panel (`src/fx_regime_adaptive/view.py` + `static/fx_lab.html`) as two additional bilingual tabs without touching `/`, `/ny-range`, `/gold`, or `/advanced`.

## Capabilities

### New Capabilities
- `fx-directional-alpha-lab/selective-h1-and-bars`: Net-of-spread selective H1 direction + volatility gate, causal Fractional Differentiation (`FracDiff`), and M15-derived Information-Driven Range Bars.
- `fx-directional-alpha-lab/macro-causal-and-tone`: Cross-fitted Double ML on ALFRED first-print G10 macro surprises, US CPI intraday post-announcement drift, and FOMC statement Hawkish–Dovish tone delta.
- `fx-directional-alpha-lab/evaluation-and-ui`: Committed pre-registration gate, Bonferroni block-bootstrap registries for both families, static isolation guards, and read-only bilingual `/fx-lab` tabs.

## Impact

- New code isolated under `src/fx_directional_lab/` and `tests/test_fx_directional_lab_*.py`.
- Results and pre-registration artifacts under `results/fx_directional_lab/`.
- Additive read-only tab integration in `src/fx_regime_adaptive/view.py` and `static/fx_lab.html`.
- Zero changes to `models/`, `config.json`, `_train_pipeline.py`, `src/features.py`, `src/inference.py`, or any existing hypothesis registry.
