# Design: fx-risk-hrp-engine

## Architecture & Safety Boundaries

`src/fx_risk_engine/` is a pure analytical risk calculator (zero broker/MT5 order calls, zero writes under `models/`). It loads aligned daily returns for the 6 standard-quote FX majors (`src/fx_regime_adaptive/data.py`) plus Gold (`results/gold/gold_d1.csv`), reads the latest `/fx-lab` snapshot (`results/fx_regime_adaptive/latest_snapshot.json`) and latest RTS report (`results/rts_signals/recommendations.csv`) read-only, and writes `results/fx_risk_engine/{summary.json,REPORT.md}`.

## Key Technical Decisions

### D1 — Lopez de Prado Hierarchical Risk Parity (HRP)
1. Compute the correlation matrix $R$ and covariance matrix $\Sigma$ on the trailing `window_days = 126` (6-month) aligned daily log-returns across all 7 instruments.
2. Convert correlation to metric distance $d_{ij} = \sqrt{\frac{1}{2}(1 - R_{ij})}$ and run single-linkage hierarchical clustering (`scipy.cluster.hierarchy.linkage`).
3. Quasi-diagonalize the covariance matrix by leaf order and apply recursive bisection with inverse-variance cluster weighting ($w_i \ge 0$, $\sum w_i = 1$).
4. Report Effective Number of Bets $N_{\text{eff}} = 1 / \sum w_i^2$, Diversification Ratio $DR = \frac{w^\top \sigma}{\sqrt{w^\top \Sigma w}}$, and HRP vs Equal-Weight portfolio volatility reduction.

### D2 — VaR, CVaR (Expected Shortfall) & Volatility-Targeted Sizing
- For each instrument, compute 1-day 95% and 99% Historical VaR/CVaR and Student-t parametric VaR/CVaR ($\nu$ fitted via `scipy.stats.t.fit`, clamped to `[3.5, 30.0]`), ensuring `CVaR >= VaR >= 0` mathematically.
- Volatility-targeted risk multiplier: `raw = target_ann_vol / current_ann_vol` where `target_ann_vol = 0.08` (8% annualized), clamped to `[0.25, 1.50]`, with an additional `0.75x` damper when the pair's causal HMM regime is `high_vol`.

### D3 — RTS Hidden USD Concentration & Operational Circuit Breakers
- Map each standard symbol's direction (`BUY`/`SELL`) to net USD sign (`EURUSD`, `GBPUSD`, `AUDUSD`, `XAUUSD`: BUY = `-1 USD`, SELL = `+1 USD`; `USDJPY`, `USDCHF`, `USDCAD`: BUY = `+1 USD`, SELL = `-1 USD`) so the user sees immediately if 4 simultaneous RTS trades are really 1 concentrated USD bet.
- Four circuit-breaker checks (`GREEN` / `AMBER` / `RED`):
  1. `psi_drift`: mirrors `/fx-lab` PSI status (`>= 0.25` -> `RED`, `>= 0.10` -> `AMBER`).
  2. `hmm_regime_breadth`: share of 6 FX majors in `high_vol` (`>= 5/6` -> `RED`, `>= 3/6` -> `AMBER`).
  3. `tail_var_breach`: whether any of the 7 assets breached its 99% VaR over the latest 5 trading days (`>= 2` assets -> `RED`, `1` -> `AMBER`).
  4. `rts_usd_concentration`: absolute net USD alignment of the latest RTS basket (`>= 0.80` with `>= 3` signals -> `AMBER`).

### D4 — Read-Only `/fx-lab` Integration
- `src/fx_regime_adaptive/view.py` loads `results/fx_risk_engine/summary.json` read-only into `risk_engine`.
- `static/fx_lab.html` adds a 4th client-side tab (`Риск & HRP портфейл` / `Risk & HRP Portfolio`) showing circuit-breaker banner, HRP weights & correlation heatmap/table, 95%/99% VaR/CVaR + vol-target multipliers, and RTS USD concentration.
