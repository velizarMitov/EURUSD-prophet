# Tasks

## 1. Isolated Lab Environment, Shared Data & Pre-Registration Gate

- [x] 1.1 Create `requirements-fx-lab.txt` and `scripts/fx_regime_adaptive/setup_venv.ps1` to provision `.venv-fx-lab` with `hmmlearn`, `shap`, `catboost`, `tabpfn`, `numpy`, `scipy`, `pandas`, `scikit-learn`, `lightgbm`, and `torch`, and verify `.venv-fx-lab\Scripts\python.exe` imports them without touching the main Python environment.
- [x] 1.2 Create `src/fx_regime_adaptive/__init__.py`, `config.json`, and `data.py` loading the aligned six-major H1 dataset in standard market quotes (`EURUSD`, `GBPUSD`, `AUDUSD`, `USDJPY`, `USDCHF`, `USDCAD`, inverting reciprocal `JPYUSD`/`CHFUSD`/`CADUSD` caches with `high = 1/low`, `low = 1/high`) with strict `<= 14:00` Berlin pre-session features, 15:00–21:00 NY log-range targets, and 6-month expanding folds with 1-day embargo; verify with `tests/test_fx_regime_adaptive_data.py`.
- [x] 1.3 Implement `src/fx_regime_adaptive/prereg.py` (config + input cache SHA-256 pinning, `PRE_REGISTRATION.{json,md}` writer, git commit gate) and static isolation guards in `tests/test_fx_regime_adaptive_guards.py` asserting zero broker order-execution references, zero `models/` literal paths, and zero lab-package imports in `view.py`; verify via `pytest -q`.

## 2. Stage 1 — Forward-Only 2-State HMM & Kalman-Adaptive HAR-X

- [x] 2.1 Implement `src/fx_regime_adaptive/hmm_regime.py` using `hmmlearn.hmm.GaussianHMM` when available (with pure-numpy EM fallback) and an explicit forward-only filter (`alpha_t`, canonical `mu_0 < mu_1` ordering, never backward smoothing); verify with `tests/test_fx_regime_adaptive_hmm.py` including a future-perturbation invariance test.
- [x] 2.2 Implement causal recursive Kalman state-space HAR-X (`src/fx_regime_adaptive/kalman_harx.py`) with Joseph-form covariance updates and training-tail process-noise selection; verify causality, bit-identical determinism, and synthetic weight-drift recovery in `tests/test_fx_regime_adaptive_kalman.py`.

## 3. Stage 2 — Small-Sample Tabular Challengers (CatBoost, TabPFN, TabM)

- [x] 3.1 Implement `src/fx_regime_adaptive/tabular_challengers.py` providing `CatBoost`, `TabPFN` (with graceful offline/gated fallback), and PyTorch `TabM` (`k = 8` rank-1 BatchEnsemble adapter MLP with all-or-nothing head aggregation and deterministic seeds); verify with `tests/test_fx_regime_adaptive_tabular.py`.

## 4. Stage 3 — Cross-Pair iTransformer (PyTorch)

- [x] 4.1 Implement `src/fx_regime_adaptive/itransformer_model.py` (6 currency-pair variate tokens, pre-LayerNorm multi-head self-attention across pairs, strictly lagged 5-day target history + day-`d` pre-session features, CUDA with CPU fallback); verify tensor shapes, cross-pair causality, and deterministic execution in `tests/test_fx_regime_adaptive_itransformer.py`.

## 5. Stage 4 — PSI Drift, SHAP Attribution & Dedicated `/fx-lab` Web Panel

- [x] 5.1 Implement `src/fx_regime_adaptive/drift.py` (10-bin reference-quantile PSI, `0.10` warn / `0.25` error, graceful short-history handling) and `src/fx_regime_adaptive/attribution.py` (exact linear/Kalman additive decomposition + `shap.TreeExplainer` for CatBoost); verify with `tests/test_fx_regime_adaptive_drift_attr.py`.
- [x] 5.2 Implement read-only `src/fx_regime_adaptive/view.py`, standalone bilingual page `static/fx_lab.html`, additive routes `GET /api/fx-lab` + `GET /fx-lab` in `api.py`, navigation entry in `src/app_shell.py`, and `fx_lab_drift` check in `src/system_health.py`; verify with `tests/test_fx_regime_adaptive_view.py`, `tests/test_app_shell.py`, and `tests/test_system_health.py`.

## 6. Pre-Registration, Isolated Evaluation Run & Full Verification

- [x] 6.1 Implement `src/fx_regime_adaptive/evaluate.py` and `worker.py` benchmarking all six challengers (`hmm_harx`, `kalman_harx`, `catboost`, `tabm`, `tabpfn`, `itransformer`) against static `HAR-X` on pooled 5-day day-block bootstrap at Bonferroni `alpha = 0.05 / 6`, writing `results/fx_regime_adaptive/{summary.json,RESULTS.md,fx_regime_adaptive_hypothesis_log.csv}` and pre-computed live snapshots (`latest_snapshot.json`) for `/fx-lab`; verify dry-run and gate refusal in `tests/test_fx_regime_adaptive_eval.py`.
- [x] 6.2 Write and commit `results/fx_regime_adaptive/PRE_REGISTRATION.{md,json}`, run the full evaluation inside `.venv-fx-lab` (`worker.py`) to populate `results/fx_regime_adaptive/` and `/fx-lab`, and verify all unit, API, shell, and provenance tests pass in the main environment with zero changes to SHA-256-protected files.
