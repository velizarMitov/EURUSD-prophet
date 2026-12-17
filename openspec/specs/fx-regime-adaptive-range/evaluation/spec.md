# evaluation Specification

## Purpose

Enforces pre-registration, embargoed expanding walk-forward evaluation, Bonferroni-corrected block-bootstrap scoring, and complete isolation from production artifacts for the fx_regime_adaptive family.

## Requirements

### Requirement: Pre-registration gate before scoring
The system MUST refuse to write verdicts to the hypothesis registry unless the pre-registration record exists, matches the current configuration digest, and is committed without uncommitted edits in git.

#### Scenario: Uncommitted or altered configuration refuses scoring
- **WHEN** scoring is invoked while the configuration differs from the committed pre-registration digest
- **THEN** scoring MUST fail with a configuration-changed refusal and write zero rows to the registry

### Requirement: Expanding walk-forward evaluation with embargo and Bonferroni control
The system MUST evaluate every challenger against static expanding-window HAR-X on identical out-of-sample folds with a minimum one-day embargo, scoring mean squared error differences via five-day moving-block bootstrap at the family Bonferroni alpha.

#### Scenario: Verdict rule requires upper confidence bound strictly below zero
- **WHEN** a challenger's one-sided moving-block bootstrap upper bound on (MSE_challenger - MSE_harx) is strictly negative at the family Bonferroni alpha
- **THEN** the registry MUST record verdict KEEP; otherwise it MUST record verdict DROP

#### Scenario: Gross-of-cost size-only disclosure
- **WHEN** the evaluation report and registry are generated
- **THEN** outputs MUST state explicitly that results are gross of cost on bid prices for move size only and are not a trading edge

### Requirement: Structural isolation from production models and existing registries
The system MUST NEVER write under the production models directory, modify shared production configuration, alter any existing family's hypothesis log, or reference any broker order-execution function.

#### Scenario: Static guard verifies isolation
- **WHEN** automated safety tests scan all source modules in the package
- **THEN** zero references to broker order-execution functions and zero literal writes to the production models directory MUST exist
