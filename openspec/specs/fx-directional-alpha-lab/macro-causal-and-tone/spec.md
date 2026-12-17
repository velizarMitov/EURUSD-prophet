# macro-causal-and-tone Specification

## Purpose

Defines external-information FX directional studies using cross-fitted Double Machine Learning on ALFRED first-print G10 macro surprises, intraday US CPI post-announcement drift, and official FOMC Hawkish-Dovish statement tone deltas.

## Requirements

### Requirement: Cross-fitted Double Machine Learning on first-print macro surprises
The system MUST estimate the causal effect of ALFRED first-print macro surprises on subsequent G10 FX returns via chronological cross-fitted partialling-out without using revised future vintages.

#### Scenario: Publication date guard prevents vintage look-ahead
- **WHEN** monthly macro surprises are joined to FX returns for month end t
- **THEN** only first-print values with publication_date on or before month end t MUST be eligible as inputs

### Requirement: Intraday US CPI post-announcement drift net of spread
The system MUST evaluate post-announcement EUR/USD drift entering 15 minutes after the 14:30 Berlin US CPI release using strictly causal surprise definitions and holding to 21:00 Berlin net of spread and slippage.

#### Scenario: Entry waits 15 minutes after release timestamp
- **WHEN** a US CPI publication day is matched against M15 bars
- **THEN** trade entry MUST occur at the 14:45 Berlin bar close rather than before or during the 14:30 release bar

### Requirement: Deterministic FOMC Hawkish-Dovish statement tone scorer
The system MUST score cached official FOMC policy statements with a deterministic Hawkish-Dovish lexicon, compute meeting-to-meeting tone deltas, and evaluate out-of-sample post-FOMC EUR/USD direction without network calls during read-only serving.

#### Scenario: Tone scorer is deterministic and handles missing network cleanly
- **WHEN** FOMC statement text is scored twice
- **THEN** both runs MUST return identical Hawkish-Dovish scores and deltas, and read-only view serving MUST never perform HTTP requests
