# regime-and-kalman Specification

## Purpose

Defines strictly causal volatility regime detection and online state-space coefficient adaptation for multi-currency New York session range forecasting across six major FX pairs.

## Requirements

### Requirement: Strictly causal volatility regime filtering
The system MUST fit a two-state volatility regime model per walk-forward fold using only historical training rows strictly prior to the evaluation window, and MUST compute each day's high-volatility regime probability solely via forward filtering over observations available at or before 14:00 Berlin.

#### Scenario: Future perturbation invariance of regime probabilities
- **WHEN** any observation after day t is modified in the input series
- **THEN** the filtered high-volatility regime probability for day t MUST remain unchanged to floating-point tolerance

#### Scenario: High-volatility state ordering is canonical
- **WHEN** the two-state regime model is fitted on any training fold
- **THEN** state 1 MUST correspond to the state with the higher mean volatility so regime probabilities are comparable across folds and pairs

### Requirement: Online Kalman state-space HAR-X adaptation
The system MUST adapt HAR-X regression weights sequentially day by day using a causal state-space update that consumes a day's realised NY session range only after that session has settled and emits the next day's range forecast prior to observing that session.

#### Scenario: Causal one-step-ahead forecast before settlement update
- **WHEN** a forecast is produced for evaluation day d
- **THEN** the state vector used for prediction MUST incorporate realised targets only from days strictly earlier than d

#### Scenario: Deterministic reproducibility across runs
- **WHEN** the Kalman state-space filter is executed twice on identical feature matrices and configuration
- **THEN** both runs MUST produce bit-identical predictions and final state vectors

### Requirement: Multi-currency coverage across six major FX pairs
The system SHALL compute aligned pre-session range features and New York session range targets across standard market quotes EURUSD, GBPUSD, AUDUSD, USDJPY, USDCHF, and USDCAD using bars labelled at or before 14:00 Berlin for inputs and 15:00 to 21:00 Berlin for targets.

#### Scenario: Inverted cache files are converted to standard market quotes
- **WHEN** historical H1 caches stored in reciprocal USD-quote convention (`JPYUSD`, `CHFUSD`, `CADUSD`) are loaded
- **THEN** the loader MUST invert OHLC prices (`open = 1/open`, `high = 1/low`, `low = 1/high`, `close = 1/close`) and expose canonical market symbols `USDJPY`, `USDCHF`, and `USDCAD`

#### Scenario: Incomplete pre-session bar excludes the day
- **WHEN** any required pre-session hour bar (00:00 to 14:00 Berlin) is missing for a day
- **THEN** that day MUST be excluded from feature assembly rather than forward-filled from future bars
