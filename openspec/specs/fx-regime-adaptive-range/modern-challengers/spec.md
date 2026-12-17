# modern-challengers Specification

## Purpose

Defines small-sample tabular challengers (CatBoost, TabPFN, and PyTorch TabM) and cross-pair inverted attention models running in an isolated worker environment for New York session FX range forecasting.

## Requirements

### Requirement: Isolated worker environment for optional ML libraries
The system MUST isolate additional third-party ML libraries (`hmmlearn`, `shap`, `catboost`, `tabpfn`) in a dedicated virtual environment (`.venv-fx-lab`) so that neither the main application environment nor any existing production model imports or depends on them.

#### Scenario: Web application runs without the lab environment
- **WHEN** the web server serves `/fx-lab` or `/api/fx-lab` from the main Python environment without `.venv-fx-lab` packages installed
- **THEN** the read-only view MUST render cleanly from committed result files without raising an import error

### Requirement: Small-sample tabular challengers (CatBoost, TabPFN, and TabM)
The system MUST evaluate small-sample tabular challengers per walk-forward fold on the thirteen scale-free pre-session features using fold-fit-only standardisation and chronological early stopping, emitting deterministic out-of-sample predictions per pair.

#### Scenario: All-or-nothing ensemble prediction for multi-head neural challenger
- **WHEN** the multi-head tabular neural ensemble is scored on an evaluation fold
- **THEN** every configured head MUST contribute to the mean prediction and a partial ensemble MUST be refused

#### Scenario: Graceful handling when pre-trained TabPFN weights are unavailable offline
- **WHEN** TabPFN cannot load pre-trained weights due to offline or gated-checkpoint constraints
- **THEN** the runner MUST record TabPFN's status explicitly as unavailable and still evaluate CatBoost, TabM, and all other challengers without aborting

### Requirement: Cross-pair inverted attention challenger
The system MUST train a joint multi-currency sequence model that represents each of the six FX pairs as a separate token and applies cross-pair attention to predict all six New York session ranges simultaneously without leaking future targets across pairs.

#### Scenario: Strict temporal alignment across all six pairs
- **WHEN** an evaluation fold constructs look-back windows for the joint multi-currency model
- **THEN** every input window for target day d MUST contain only pre-session features from day d and realised targets from days strictly before d across all six pairs

#### Scenario: CPU fallback when GPU acceleration is unavailable
- **WHEN** no CUDA accelerator is available at runtime and CPU execution is enabled in configuration
- **THEN** neural challengers MUST execute cleanly on CPU and record the execution device in run metadata
