# drift-and-attribution Specification

## Purpose

Provides a dedicated bilingual `/fx-lab` panel, read-only operational feature-drift and prediction-drift monitoring, and SHAP additive feature attribution for New York session FX range forecasts.

## Requirements

### Requirement: Dedicated bilingual FX Lab web panel
The system MUST serve a standalone bilingual (BG/EN) web panel at `/fx-lab` backed by a read-only JSON endpoint at `/api/fx-lab`, integrated into the shared application shell navigation without altering existing dashboard pages.

#### Scenario: Panel renders read-only with shared app shell
- **WHEN** a user requests `GET /fx-lab`
- **THEN** the response MUST return HTTP 200 with the injected shared navigation shell and MUST NOT execute any model training or write any file

### Requirement: Read-only feature and prediction drift monitoring
The system MUST compute Population Stability Index (PSI) across recent pre-session range inputs relative to the reference training distribution and surface green, warning, or error status in `/fx-lab` and `/health` without mutating any data or running any model.

#### Scenario: Elevated PSI triggers a warning or error check
- **WHEN** the maximum feature PSI exceeds the configured warning threshold (0.10) or alert threshold (0.25)
- **THEN** both `/api/fx-lab` and `/api/health` MUST report a warn or error status naming the drifting feature and its PSI value

#### Scenario: Insufficient live history degrades gracefully
- **WHEN** fewer than the minimum required recent observations are available for drift estimation
- **THEN** the drift check MUST return an ok or unavailable status without raising an error

### Requirement: Exact additive feature attribution (SHAP / linear decomposition)
The system MUST compute per-feature additive contributions for the latest NY session range forecast (exact linear/Kalman decomposition and TreeSHAP/SHAP attribution for tree challengers) and display top positive and negative drivers inside `/fx-lab`.

#### Scenario: Attribution sums match model prediction delta
- **WHEN** additive feature contributions are computed for a linear or Kalman HAR-X forecast
- **THEN** the sum of all per-feature contributions plus the baseline mean MUST equal the model prediction within floating-point tolerance
