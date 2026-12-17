# fx-risk-hrp-engine — Portfolio Risk, HRP & Circuit Breakers

> **Analytical risk-sizing & portfolio-diversification monitor only — no broker execution, no trade signals, not financial advice.**

- Generated UTC: `2026-12-17T20:49:17+00:00`
- Aligned daily history: `2022-07-28 .. 2026-08-03` (`1051` days; HRP trailing window `126` days)
- Circuit-Breaker Status: **RED** · Recommended portfolio risk multiplier: **0.50x**
- HRP Portfolio Annual Vol: `1.8%` vs Equal-Weight `4.33%` (`-58.40%`) · Diversification Ratio `3.195` · Effective Bets `4.14` / `7`

## Instrument Risk, HRP Weights & Tail Risk (1-Day Student-t)

| Instrument | HRP Weight | 20d Vol (ann) | HMM Regime | Vol-Target Mult | 95% VaR / CVaR | 99% VaR / CVaR | Stop Buffer Hint |
|---|---:|---:|---|---:|---|---|---:|
| `EURUSD` | 12.6% | 4.3% | `high_vol` | 1.39x | 76 / 119 pips | 140 / 204 pips | 56 pips |
| `GBPUSD` | 8.7% | 6.5% | `low_vol` | 1.22x | 109 / 158 pips | 184 / 247 pips | 66 pips |
| `AUDUSD` | 7.8% | 6.7% | `low_vol` | 1.20x | 69 / 99 pips | 115 / 150 pips | 51 pips |
| `USDJPY` | 15.8% | 10.2% | `high_vol` | 0.59x | 148 / 229 pips | 270 / 384 pips | 129 pips |
| `USDCHF` | 13.0% | 7.0% | `high_vol` | 0.85x | 65 / 92 pips | 108 / 141 pips | 57 pips |
| `USDCAD` | 41.3% | 3.7% | `low_vol` | 1.50x | 67 / 108 pips | 127 / 186 pips | 66 pips |
| `XAUUSD` | 0.9% | 21.0% | `n/a` | 0.38x | 68 / 106 USD | 125 / 178 USD | 68 USD |

## Operational Circuit Breakers

- **RED** `psi_drift` — PSI drift error: 3.161 (USDJPY/log_ny_range_ma20)
- **AMBER** `hmm_regime_breadth` — 3/6 FX majors in high_vol regime
- **AMBER** `tail_var_breach` — 99% VaR breached in last 5d: USDJPY
- **AMBER** `rts_usd_concentration` — RTS basket LONG_USD alignment 100% (6 signals)

## RTS Basket Hidden USD Concentration

- Latest report `2026-11-27`: `6` signals · bias **LONG_USD** (`6` Long-USD vs `0` Short-USD, alignment `100%`)
