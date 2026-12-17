# selective-h1-and-bars Specification

## Purpose

Defines net-of-spread intraday directional experiments on EUR/USD combining selective H1 direction and volatility gating, causal Fractional Differentiation (FracDiff), and M15-derived Information-Driven Range Bars.

## Requirements

### Requirement: Empirical hour-of-day spread and slippage deduction
The system MUST score every intraday directional trade net of the empirical 75th-percentile hour-of-day EUR/USD spread plus configured slippage, and MUST block trade entries during Berlin broker rollover hours (22:00–00:00).

#### Scenario: Rollover hours are excluded from entries
- **WHEN** an intraday signal occurs on a bar labelled 22:00, 23:00, or 00:00 Berlin
- **THEN** the selective strategy MUST emit no trade entry and record zero position exposure for that bar

### Requirement: Causal Fractional Differentiation feature operator
The system MUST implement a fixed-width Fractional Differentiation operator whose stationarity order d* is selected strictly on each walk-forward fold's training slice without inspecting evaluation bars.

#### Scenario: Future perturbation invariance of FracDiff series
- **WHEN** any price observation after index t is modified
- **THEN** the FracDiff value at index t MUST remain bit-identical

### Requirement: Causal Information-Driven Range Bars from M15 data
The system MUST construct EUR/USD Range Bars chronologically from M15 OHLC bars using a training-calibrated range threshold and evaluate next-bar directional forecasts strictly net of spread and slippage.

#### Scenario: Range bar closes only when running range meets threshold
- **WHEN** consecutive M15 bars are streamed into the Range Bar builder
- **THEN** a bar MUST close on the first M15 bar where running high minus running low reaches or exceeds the threshold, carrying no future bar information
