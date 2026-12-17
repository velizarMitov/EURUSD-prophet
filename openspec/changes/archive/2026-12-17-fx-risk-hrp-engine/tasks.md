# Tasks

## 1. Core Risk & HRP Engine (`src/fx_risk_engine/`)

- [x] 1.1 Create `src/fx_risk_engine/__init__.py`, `hrp.py` (Lopez de Prado correlation-distance clustering, quasi-diagonalization, recursive bisection, diversification ratio, effective bets), and `tail_risk.py` (95%/99% empirical & Student-t VaR/CVaR, volatility-targeted sizing multiplier, RTS hidden USD concentration); verify with `tests/test_fx_risk_engine_core.py`.
- [x] 1.2 Create `src/fx_risk_engine/engine.py` (loads aligned 6 standard FX majors + Gold `XAUUSD`, reads `/fx-lab` snapshot & RTS recommendations read-only, evaluates 4 operational circuit breakers, writes `results/fx_risk_engine/{summary.json,REPORT.md}`); verify safety guards and circuit breakers in `tests/test_fx_risk_engine_circuit.py`.

## 2. Read-Only `/fx-lab` Tab Integration, Execution & Verification

- [x] 2.1 Wire read-only `risk_engine` block into `src/fx_regime_adaptive/view.py` and add the 4th bilingual tab (`Риск & HRP портфейл` / `Risk & HRP Portfolio`) to `static/fx_lab.html`; execute `python -m src.fx_risk_engine.engine` to generate live analytics and verify all tests (unit, API, shell, provenance) pass.
