# evaluation-and-ui Specification

## Purpose

Enforces pre-registration, separate Bonferroni-controlled moving-block bootstrap scoring for both directional families, structural isolation from production models, and read-only tab integration inside the bilingual /fx-lab panel.

## Requirements

### Requirement: Committed pre-registration gate for both families
The system MUST refuse to write official verdicts to the directional hypothesis registry unless PRE_REGISTRATION.json and PRE_REGISTRATION.md exist, match the current configuration digest, and are committed cleanly in git.

#### Scenario: Altered config refuses official scoring
- **WHEN** official scoring is invoked after modifying configuration parameters without re-committing pre-registration
- **THEN** the evaluator MUST raise a ConfigChanged refusal and write zero rows to the hypothesis log

### Requirement: Structural isolation and read-only /fx-lab tabs
The system MUST NEVER write under models/ or reference broker order-execution functions, and MUST surface both directional families inside /fx-lab via read-only JSON loading in view.py.

#### Scenario: /api/fx-lab exposes directional lab summary read-only
- **WHEN** GET /api/fx-lab is requested
- **THEN** the response MUST include a directional_lab block loaded read-only from disk and degrade gracefully when results have not yet been generated
