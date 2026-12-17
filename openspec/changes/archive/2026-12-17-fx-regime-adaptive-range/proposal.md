# Proposal

## Why

Our recent NY-session range studies (`fx_nyvol` on EURUSD/GBPUSD and `fx_nyvol_majors` on AUDUSD/USDJPY/USDCHF/USDCAD) proved that pre-session FX range structure carries real, out-of-sample predictive skill (−12% to −23% MSE vs HAR across all 6 majors), and that on ~800–1,000-day windows static linear `HAR-X` decisively outperforms LightGBM because gradient-boosted trees overfit small tabular samples. However, static `HAR-X` keeps fixed regression weights across volatility regimes, ignores latent regime shifts, cannot attend across currencies jointly, and exposes no live feature-drift monitoring or SHAP attribution in a dedicated workspace panel.

Adapting the highest-leverage FX techniques from Stefan Jansen's *Machine Learning for Trading (3rd ed.)* — point-in-time `hmmlearn` regimes + Kalman-adaptive HAR-X (Ch. 9), `CatBoost` / `TabPFN` / `TabM` small-sample tabular models (Ch. 12 & 14), cross-pair `iTransformer` (Ch. 13), and `shap` + PSI operational monitoring (Ch. 11, 25–26) — inside an **isolated virtual environment (`.venv-fx-lab`)** and exposing all results in its **own dedicated web panel (`/fx-lab`)** lets us benchmark every improvement honestly against static `HAR-X` without ever interfering with existing models or dependencies.

## What Changes

- **Isolated Python environment `.venv-fx-lab` (`requirements-fx-lab.txt` + `scripts/fx_regime_adaptive/setup_venv.ps1`):**
  - Installs `hmmlearn`, `shap`, `catboost`, and `tabpfn` (alongside `numpy`, `scipy`, `pandas`, `scikit-learn`, `lightgbm`, `torch`) **exclusively** inside `.venv-fx-lab` — never into `.venv` or `requirements.txt` (following the exact `.venv-tsfm` isolation pattern).
  - Heavy ML runs execute inside `.venv-fx-lab` via `src/fx_regime_adaptive/worker.py`; `api.py` imports **only** the lightweight read-only `src/fx_regime_adaptive/view.py`.
- **Dedicated separate web panel `/fx-lab` (`GET /api/fx-lab` + `static/fx_lab.html`):**
  - Bilingual (BG/EN) standalone panel registered in `src/app_shell.py` (`PAGE_PATHS` and `NAV` as `FX Лаборатория` / `FX Lab`), keeping `/`, `/ny-range`, `/gold`, and `/advanced` completely untouched and uncluttered.
  - Displays all 6 standard FX majors (`EURUSD`, `GBPUSD`, `AUDUSD`, `USDJPY`, `USDCHF`, `USDCAD`), current HMM volatility regime, challenger benchmark table vs static `HAR-X`, SHAP per-feature drivers, and PSI drift status.
- **New isolated FX research family `fx_regime_adaptive`** under `src/fx_regime_adaptive/`:
  - **Stage 1 — Point-in-time HMM (`hmmlearn` / forward-only filter) + Kalman-adaptive HAR-X:**
    - 2-state Gaussian HMM fitted per expanding fold on past training data only; inference uses **forward filtering $\alpha_t$ exclusively** (never Viterbi or backward smoothing) to emit strictly causal `p_high_vol`.
    - Recursive Kalman state-space filter adapting HAR-X coefficients online as each NY session settles.
  - **Stage 2 — Small-sample tabular challengers (`CatBoost`, `TabPFN`, and `TabM`):**
    - `CatBoost` (symmetric oblivious trees, naturally resistant to small-sample overfitting), `TabPFN` (pre-trained in-context tabular foundation model when weights are accessible in `.venv-fx-lab`), and PyTorch `TabM` ($k$-head rank-1 adapter ensemble, 100% offline).
  - **Stage 3 — Cross-pair `iTransformer` (PyTorch):**
    - Inverted Transformer tokenising each of the 6 major FX pairs as one variate token and applying multi-head self-attention across all 6 pairs simultaneously.
  - **Stage 4 — Operational Drift (`PSI`) & `SHAP` Attribution:**
    - Read-only Population Stability Index (PSI) feature-drift and rolling-error monitor surfaced in `/fx-lab` and as a single `fx_lab_drift` check in `src/system_health.py` (`/health`).
    - Exact additive feature attribution (`shap.LinearExplainer` / exact linear decomposition for HAR-X & Kalman, `shap.TreeExplainer` for CatBoost/LightGBM) surfaced in `/fx-lab`.
- **Strict statistical governance:**
  - Pre-registration (`results/fx_regime_adaptive/PRE_REGISTRATION.{md,json}`) committed before scoring.
  - Expanding 6-month walk-forward splits with 1-day embargo (`2023-07 .. 2026-08`, gross of cost on bid prices, size only), Bonferroni-corrected 5-day moving-block bootstrap CIs (`alpha = 0.05 / family_size`), and isolated registry `results/fx_regime_adaptive/fx_regime_adaptive_hypothesis_log.csv`.

## Capabilities

### New Capabilities
- `fx-regime-adaptive-range/regime-and-kalman`: strictly causal 2-state Gaussian HMM forward filter and Kalman-adaptive HAR-X regression across the 6 standard FX majors.
- `fx-regime-adaptive-range/modern-challengers`: isolated `.venv-fx-lab` challengers (`CatBoost`, `TabPFN`, PyTorch `TabM`, and cross-pair `iTransformer`) for multi-currency NY session range forecasting.
- `fx-regime-adaptive-range/evaluation`: pre-registration gate, expanding walk-forward protocol with 1-day embargo, Bonferroni-corrected block-bootstrap scoring vs static HAR-X, and isolated hypothesis registry.
- `fx-regime-adaptive-range/drift-and-attribution`: dedicated `/fx-lab` panel, read-only PSI feature/prediction drift monitoring in `/fx-lab` and `/health`, and SHAP additive feature attribution.

### Modified Capabilities
- None. All existing `fx-ny-volatility`, `fx-ny-orb-hot`, `app-shell`, and `gold-*` specs remain unchanged; `api.py` and `src/app_shell.py` receive additive routes/nav entries only.

## Impact

- **New isolated environment:** `requirements-fx-lab.txt`, `scripts/fx_regime_adaptive/setup_venv.ps1`, and gitignored `.venv-fx-lab/` (never touches `.venv` or `requirements.txt`).
- **New code:** `src/fx_regime_adaptive/` (`__init__.py`, `config.json`, `data.py`, `hmm_regime.py`, `kalman_harx.py`, `tabular_challengers.py`, `itransformer_model.py`, `prereg.py`, `evaluate.py`, `worker.py`, `drift.py`, `attribution.py`, `view.py`), `static/fx_lab.html`, and `tests/test_fx_regime_adaptive_*.py`.
- **Additive app wiring (unpinned files only):** `api.py` (`GET /api/fx-lab`, `GET /fx-lab`), `src/app_shell.py` (add `/fx-lab` to `PAGE_PATHS` and `NAV`), `src/system_health.py` (add `fx_lab_drift` check).
- **New results & artifacts:** `results/fx_regime_adaptive/` and gitignored `research_models/fx_regime_adaptive/`.
- **Protected invariants:** Zero edits to `models/`, `config.json`, `_train_pipeline.py`, `src/features.py`, `src/inference.py`, `src/paper_trading.py`, `src/tracking.py`, `static/index.html`, or any existing hypothesis log.
