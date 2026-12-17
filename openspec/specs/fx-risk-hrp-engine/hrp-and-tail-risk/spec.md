# hrp-and-tail-risk Specification

## Purpose

Computes Hierarchical Risk Parity (HRP) portfolio weights, 95% and 99% VaR/CVaR tail risk metrics, volatility-targeted sizing multipliers, and RTS USD concentration across the six standard-quote FX majors and Gold.

## Requirements

### Requirement: Hierarchical Risk Parity allocation across six FX majors and Gold
The system MUST compute non-negative Hierarchical Risk Parity weights summing to 1.0 over aligned daily log-returns of EURUSD, GBPUSD, AUDUSD, USDJPY, USDCHF, USDCAD, and XAUUSD using correlation-distance clustering, quasi-diagonalization, and recursive bisection.

#### Scenario: HRP weights are valid probabilities and lower variance than naive equal weight
- **WHEN** HRP allocation is computed on a valid multi-asset return matrix
- **THEN** all weights MUST be finite, non-negative, sum to 1.0 within 1e-9, and report both diversification ratio and effective number of independent bets

### Requirement: VaR, CVaR (Expected Shortfall) and volatility-targeted risk multipliers
The system MUST compute 95% and 99% one-day VaR and CVaR per instrument and emit a bounded volatility-targeted risk multiplier in [0.25, 1.50] without placing any broker order.

#### Scenario: CVaR dominates VaR at both confidence levels
- **WHEN** 95% and 99% tail risk metrics are estimated for an instrument
- **THEN** CVaR MUST be greater than or equal to VaR at both levels, and 99% VaR MUST be greater than or equal to 95% VaR

### Requirement: Hidden USD concentration analysis for RTS signal baskets
The system MUST map each latest RTS signal on standard quotes to its net USD directional exposure and report the basket's net USD alignment ratio.

#### Scenario: Aligned USD bets are flagged with high USD concentration
- **WHEN** a basket contains SELL EURUSD, SELL GBPUSD, and BUY USDJPY simultaneously
- **THEN** the analyzer MUST recognize all three as long-USD exposure and report net USD alignment equal to 1.0
