# Tasks

## 1. Package Scaffold, Spread Model & Pre-Registration Gate

- [x] 1.1 Create `src/fx_directional_lab/__init__.py`, `config.json`, `costs.py` (empirical hour-of-day EUR/USD 75th-percentile spread from `results/fx_ny_orb/live/EURUSD_h1.csv` + slippage + Berlin rollover block `22:00–00:00`), and `prereg.py` (config + input digest pinning & git commit gate); verify with `tests/test_fx_directional_lab_guards.py`.

## 2. Family A — Selective H1 + Volatility Gate, FracDiff & Information-Driven Range Bars

- [x] 2.1 Implement `src/fx_directional_lab/fracdiff.py` (causal fixed-width Fractional Differentiation + train-only ADF $d^*$ selection) and `src/fx_directional_lab/range_bars.py` (causal M15 → Range Bar builder & feature extractor); verify causality and threshold logic in `tests/test_fx_directional_lab_bars.py`.
- [x] 2.2 Implement `src/fx_directional_lab/selective_h1.py` evaluating all 4 Family A hypotheses (`H_dir_net.1` Selective H1 + Vol Gate, `H_dir_net.2` FracDiff vs Log-Returns, `H_dir_net.3` Range-Bar Direction, `H_dir_net.4` 4H London/NY Hold) net of empirical spread + slippage with 5-day moving-block bootstrap at Bonferroni `alpha = 0.05 / 4`; verify on synthetic data in `tests/test_fx_directional_lab_selective.py`.

## 3. Family B — Double ML Macro Surprises, US CPI Drift & FOMC Tone

- [x] 3.1 Implement `src/fx_directional_lab/double_ml.py` (ALFRED first-print surprise construction + chronological cross-fitted Double ML partialling-out estimator on G10 FX) and `src/fx_directional_lab/cpi_drift.py` (causal US CPI surprise → 14:45..21:00 Berlin post-announcement drift net of spread); verify publication-date causality and synthetic treatment recovery in `tests/test_fx_directional_lab_macro.py`.
- [x] 3.2 Implement `src/fx_directional_lab/fomc_tone.py` (official FOMC statement fetcher/local cache + deterministic Hawkish–Dovish lexicon scorer + Tone Delta → 1M EUR/USD evaluator); verify determinism and offline cache reading in `tests/test_fx_directional_lab_macro.py`.

## 4. Unified Evaluator, Pre-Registration Commit, Full Run & `/fx-lab` Tabs

- [x] 4.1 Implement `src/fx_directional_lab/evaluate.py` orchestrating Family A + Family B with strict pre-registration gating, writing `results/fx_directional_lab/{summary.json,RESULTS.md,fx_directional_lab_hypothesis_log.csv}`, and integrate read-only tabs into `src/fx_regime_adaptive/view.py` and `static/fx_lab.html`; verify with `tests/test_fx_directional_lab_eval.py`.
- [x] 4.2 Fetch & cache FOMC statements (`fomc_tone_cache.csv`), write & commit `results/fx_directional_lab/PRE_REGISTRATION.{json,md}`, execute the full Family A + Family B evaluation, and verify all tests (including provenance and app shell) pass with zero edits to SHA-256-protected files.
