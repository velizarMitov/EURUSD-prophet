# Proposal: fx-risk-hrp-engine

## Why

Empirical testing across the repository proved that directional prediction on spot FX OHLC bars rarely clears transaction costs, while volatility and session-range forecasting (`Calendar Volatility + ACI`, `NY Range HAR-X`, `Gold H1 LSTM`, `HMM regimes`) and external institutional reports (`RTS signals`) are the repository's genuine assets. However, these volatility forecasts are currently only displayed rather than translated into portfolio-level risk sizing, correlation-aware weighting, or circuit-breaker guardrails — leaving correlated USD bets across the six FX majors and Gold unmeasured.

## What Changes

- Add an isolated, strictly analytical (no order execution) risk package `src/fx_risk_engine/` implementing Chapters 17, 19, and 20 of Stefan Jansen's *Machine Learning for Trading (3rd ed.)*:
  - **Hierarchical Risk Parity (HRP):** Tree clustering, quasi-diagonalization, and recursive bisection across the 7 standard instruments (`EURUSD`, `GBPUSD`, `AUDUSD`, `USDJPY`, `USDCHF`, `USDCAD`, `XAUUSD`), reporting weights, correlation matrix, diversification ratio, and hidden USD concentration of the latest RTS signal basket.
  - **Volatility-Targeted VaR / CVaR (Expected Shortfall):** 95% and 99% empirical + Student-t 1-day VaR and CVaR per instrument (in % and pips/USD) plus a volatility-targeted risk multiplier capped to `[0.25x, 1.50x]` informed by the proven volatility/regime estimates.
  - **Operational Circuit Breakers:** Deterministic `GREEN / AMBER / RED` risk-state flags combining PSI feature drift, cross-pair HMM `high_vol` breadth, 99% VaR tail breaches, and RTS USD concentration.
- Expose pre-computed read-only risk analytics in `GET /api/fx-lab` (via `src/fx_regime_adaptive/view.py`) and render a fourth bilingual tab (`Риск & HRP портфейл` / `Risk & HRP Portfolio`) in `static/fx_lab.html`.
- Preserve 100% isolation: zero writes under `models/`, zero edits to SHA-256-pinned files, and zero broker order-execution calls.

## Capabilities

### New Capabilities
- `fx-risk-hrp-engine/hrp-and-tail-risk`: Hierarchical Risk Parity allocation across 6 FX majors + Gold, Student-t/empirical 95%/99% VaR & CVaR, volatility-targeted sizing multipliers, and RTS USD concentration analysis.
- `fx-risk-hrp-engine/circuit-breakers-and-ui`: Operational circuit-breaker risk flags (drift, regime breadth, tail breach, concentration), static safety guards, and a read-only bilingual Risk & HRP tab inside `/fx-lab`.

## Impact

- New isolated package `src/fx_risk_engine/` and tests `tests/test_fx_risk_engine*.py`.
- Output snapshots in `results/fx_risk_engine/{summary.json,REPORT.md}`.
- Additive read-only integration in `src/fx_regime_adaptive/view.py` and `static/fx_lab.html`.
- Zero changes to `models/`, `config.json`, or any existing hypothesis log.
