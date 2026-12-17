# Design

## Context

See `proposal.md` for motivation and capabilities. Two existing families establish the baseline this change challenges:

- `src/fx_nyvol/` proved that pre-session FX range features beat HAR on `EURUSD` and `GBPUSD` (3,475 days, mid prices).
- `src/fx_nyvol_majors.py` extended the exact same 13 scale-free pre-session features to `AUDUSD`, `USDJPY`, `USDCHF`, and `USDCAD` (from the committed 25,000-bar H1 caches in `results/external_kronos/rankic/raw/`, `2022-07-27 .. 2026-08-03`, 800 OOS days), where static linear `HAR-X` cleared on all four pairs (−14.1% to −23.4% MSE vs HAR) and beat LightGBM on every pair.

All SHA-256-protected files (`models/`, `config.json`, `_train_pipeline.py`, `src/features.py`, `src/inference.py`, `src/paper_trading.py`, `src/tracking.py`, `static/index.html`) must remain byte-identical.

## Goals / Non-Goals

**Goals:**
- Isolate extra third-party libraries (`hmmlearn`, `shap`, `catboost`, `tabpfn`) inside `.venv-fx-lab` (`requirements-fx-lab.txt`), following the exact `.venv-tsfm` boundary so existing models and `.venv` remain completely untouched.
- Build an isolated package `src/fx_regime_adaptive/` covering all six FX majors in standard market quotes (`EURUSD`, `GBPUSD`, `AUDUSD`, `USDJPY`, `USDCHF`, `USDCAD`, inverting reciprocal `JPYUSD`/`CHFUSD`/`CADUSD` caches with `high = 1/low`, `low = 1/high`).
- Benchmark five challengers directly against static expanding-window `HAR-X` under one pre-registered, Bonferroni-corrected walk-forward protocol:
  1. **HMM + HAR-X** (causal forward-only 2-state `hmmlearn` GaussianHMM regime probability `p_high_vol` added to HAR-X)
  2. **Kalman-adaptive HAR-X** (online state-space regression weights adapting as sessions settle)
  3. **CatBoost** (symmetric oblivious trees suited for small tabular samples)
  4. **TabPFN / TabM** (TabPFN in-context foundation model when available + PyTorch `TabM` $k$-head rank-1 adapter ensemble)
  5. **iTransformer** (PyTorch cross-pair attention over all 6 FX pairs jointly)
- Serve all outputs in a **dedicated bilingual panel `/fx-lab`** (`GET /api/fx-lab`, `static/fx_lab.html`, `src/fx_regime_adaptive/view.py`) plus a compact `fx_lab_drift` check in `src/system_health.py`.

**Non-Goals:**
- No directional prediction, no order execution, no broker trading calls, no changes to `models/` or any existing hypothesis registry.
- Never install `hmmlearn`, `shap`, `catboost`, or `tabpfn` into the main `.venv` or `requirements.txt`.
- No live MT5 scheduled task deployment inside this research change — any challenger that clears static `HAR-X` enters a separate forward pre-registration afterwards.

## Decisions

### D1 — Forward-Only 2-State Gaussian HMM (`hmmlearn` in `.venv-fx-lab` + pure-numpy fallback)
- **Choice:** Fit a 2-state diagonal Gaussian HMM (`hmmlearn.hmm.GaussianHMM` when installed in `.venv-fx-lab`, with an exact pure-numpy EM fallback for main-env unit tests) strictly on each fold's training slice (`dates < fold_start - 1d`).
- **Strict causality:** NEVER call `predict_proba()` (which runs forward-backward smoothing and leaks future observations!). Instead, extract the fitted `(startprob_, transmat_, means_, covars_)` parameters and run an explicit **forward-only filter** $\alpha_t(s) = P(S_t = s \mid o_{1:t})$ step-by-step, with canonical ordering `mean_0 < mean_1` so `p_high_vol = alpha_t(1)`.

### D2 — Causal Recursive Kalman State-Space HAR-X
- **Choice:** Linear Gaussian state-space regression ($\theta_t = \theta_{t-1} + w_t$, $y_t = x_t^\top \theta_t + \varepsilon_t$, $p = 14$), initialised at each fold's ridge-stabilised OLS $\hat{\theta}_0$, Joseph-form covariance updates, and process-noise `q` chosen strictly on each fold's internal validation tail.

### D3 — Small-Sample Tabular Challengers (`CatBoost`, `TabPFN`, and PyTorch `TabM`)
- **Choice:** Implement `src/fx_regime_adaptive/tabular_challengers.py`:
  - **CatBoost:** `CatBoostRegressor(loss_function='RMSE', depth=4, l2_leaf_reg=5.0, learning_rate=0.03, iterations=1200, random_seed=42)` with chronological early stopping on the fold's 15% inner validation slice.
  - **TabPFN:** `TabPFNRegressor` run inside `.venv-fx-lab` when checkpoint access succeeds; if offline/gated checkpoint refusal occurs, records `status: "unavailable (reason)"` cleanly without blocking the other challengers.
  - **TabM:** Pure PyTorch $k = 8$ BatchEnsemble rank-1 adapter MLP (`32 -> 16`, LayerNorm, SiLU, dropout `0.2`), 100% offline, deterministic seeds, automatic CUDA with CPU fallback.

### D4 — Cross-Pair iTransformer (PyTorch)
- **Choice:** 6 currency-pair variate tokens `(6, F_token)` carrying day-`d` pre-session features + strictly lagged 5-day realised NY ranges (`y_{d-5..d-1}`), 2 pre-LayerNorm Transformer encoder layers (`d_model=32, nhead=4, dim_feedforward=64, dropout=0.2`), predicting all 6 pairs jointly.

### D5 — Pre-Registration, Pooled Family Size & Bonferroni Control
- **Choice:** Expanding 6-month folds (`first_eval = 2023-07-01`, 1-day embargo, ~800 OOS days × 6 standard pairs).
- **Primary pooled family (6 registered hypotheses, Bonferroni $\alpha = 0.05 / 6 \approx 0.008333$, 99.167% 5-day day-block bootstrap CI on cross-pair pooled MSE difference vs static `HAR-X`):**
  1. `H_adapt.1`: `hmm_harx` vs static `harx`
  2. `H_adapt.2`: `kalman_harx` vs static `harx`
  3. `H_adapt.3`: `catboost` vs static `harx`
  4. `H_adapt.4`: `tabm` vs static `harx`
  5. `H_adapt.5`: `tabpfn` vs static `harx` (recorded `UNAVAILABLE` with alpha still counted if checkpoint is gated)
  6. `H_adapt.6`: `itransformer` vs static `harx`
- Per-pair breakdowns are reported descriptively in `summary.json` and `RESULTS.md`.

### D6 — Read-Only PSI Drift Monitor & SHAP Attribution
- **Drift (`drift.py`):** 10-bin reference-quantile PSI (`< 0.10` ok, `0.10..0.25` warn, `>= 0.25` error) computed over the latest 30 trading days vs historical reference, surfaced in `/fx-lab` and as `fx_lab_drift` in `src/system_health.py`.
- **Attribution (`attribution.py`):** Exact linear/Kalman decomposition ($\hat{y} - \bar{y} = \sum_j \beta_j (x_j - \bar{x}_j)$, sum error `< 1e-9`) plus `shap.TreeExplainer` for CatBoost when run in `.venv-fx-lab`.

### D7 — `.venv-fx-lab` + `worker.py` / `view.py` Boundary
- **Choice:** `scripts/fx_regime_adaptive/setup_venv.ps1` creates `.venv-fx-lab` from `requirements-fx-lab.txt`. `src/fx_regime_adaptive/worker.py` runs evaluation and writes JSON/CSV artifacts to `results/fx_regime_adaptive/`. `api.py` NEVER imports `worker.py`, `hmmlearn`, `shap`, `catboost`, or `tabpfn` — it imports ONLY `src/fx_regime_adaptive/view.py`.

### D8 — Dedicated Panel `/fx-lab` via `ShellLayer`
- **Choice:** Register `/fx-lab` in `src/app_shell.py` (`PAGE_PATHS` and `NAV` as `FX Лаборатория` / `FX Lab`) and add `GET /api/fx-lab` + `GET /fx-lab` in `api.py`. `static/fx_lab.html` uses the shared `var(--ps-...)` CSS tokens and reacts to `ps:lang`, keeping all existing pages untouched.

## Risks / Trade-offs

- **[TabPFN gated checkpoint on HuggingFace]** → Mitigate by wrapping TabPFN import/fit in a clean availability check that logs the exact reason and lets CatBoost, TabM, HMM, Kalman, and iTransformer complete uninterrupted.
- **[HMM look-ahead via `hmmlearn.predict_proba`]** → Mitigate by NEVER calling `predict_proba` on full series; extract parameters and run an explicit forward-only $\alpha_t$ filter verified by a future-perturbation unit test.
- **[Dependency isolation]** → Mitigate by keeping `.venv-fx-lab` strictly separate from `.venv` and testing `api.py` + `view.py` inside the main Python environment where `hmmlearn`/`shap`/`catboost`/`tabpfn` are NOT installed.
