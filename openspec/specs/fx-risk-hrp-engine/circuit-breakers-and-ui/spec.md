# circuit-breakers-and-ui Specification

## Purpose

Surfaces deterministic operational circuit-breaker alerts and read-only HRP and VaR/CVaR analytics inside the bilingual /fx-lab panel while preserving strict isolation from production models and broker execution.

## Requirements

### Requirement: Deterministic operational circuit breakers
The system MUST evaluate read-only circuit-breaker rules across PSI feature drift, cross-pair HMM high-volatility breadth, recent 99% VaR tail breaches, and RTS USD concentration, producing an overall GREEN, AMBER, or RED status and recommended risk-budget multiplier.

#### Scenario: High PSI drift or broad high-volatility regime triggers circuit breaker
- **WHEN** PSI drift is at error level or at least five of six FX majors are in high_vol regime
- **THEN** the overall circuit-breaker status MUST escalate to RED and cap the recommended portfolio risk multiplier below 1.0

### Requirement: Read-only /fx-lab Risk & HRP tab and structural isolation
The system MUST expose the risk engine snapshot read-only in GET /api/fx-lab and render it in a dedicated tab in /fx-lab without modifying production models or referencing broker order-execution functions.

#### Scenario: /api/fx-lab exposes risk_engine block read-only
- **WHEN** GET /api/fx-lab is requested
- **THEN** the JSON payload MUST include a risk_engine block loaded read-only from disk and degrade gracefully if no risk snapshot exists
