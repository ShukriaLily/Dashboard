# Pavement Track — Inspection-Driven IRI Deterioration Risk

## Objective
Develop a model that predicts the next measured International Roughness Index (IRI) and/or the probability that IRI will increase by at least 10 inches per mile.

This is an annual inspection/measurement-based maintenance-planning task. It is not real-time sensor monitoring, and IRI must not be described as DelDOT's internal pavement-condition rating.

## Participant files
- `hpms_pavement_history_2021_2024.csv`: Distinct historical HPMS pavement measurements available to participants.
- `pavement_training_labels.csv`: Outcomes for non-final historical observation pairs.
- `pavement_test_observations.csv`: Observation IDs requiring predictions.
- `delaware_paving_archive.csv`: Optional treatment-history supplement, if configured.
- `delaware_functional_class_sections.csv`: Optional roadway-context supplement, if configured.
- `pavement_data_dictionary.xlsx`: Field descriptions.

## Expected work
Teams should handle missing values and coded fields, create longitudinal deterioration features, select features, evaluate models, explain risk scores, and build a maintenance-prioritization dashboard. Optional supplemental-data joins may receive bonus consideration but are not required.

## Primary targets
1. Regression: `next_iri`.
2. Classification: `iri_increase_ge_10`.

The 10-inch/mile threshold is an organizer-defined material-change target, not a federal regulatory threshold.

## IRI ride-quality classes
- Good: IRI < 95
- Fair: IRI 95-170
- Poor: IRI > 170

These are IRI ride-quality classes, not the complete federal overall pavement-condition calculation.

## Dataset counts from this build
- Participant pavement observations: 135,234
- Training label rows: 7,836
- Hidden test observations: 45,126

## Known limitation
The Delaware HPMS records for 2021–2024 contain a small number of International Roughness Index values above 500 inches per mile, including a few extreme observations. These records have been retained because some occur across adjacent roadway segments or recur in multiple annual files, but they have not been independently field-verified.

The values may represent severe pavement roughness, short-segment effects, temporary construction conditions, measurement issues, or source-data anomalies. Participants should treat extreme IRI values as data-quality signals that require investigation. Any filtering, capping, transformation, or exclusion must be documented and justified, and teams should evaluate whether their model is overly influenced by these records.

The organizers have preserved the original source values rather than imposing an unverified correction.

## Guardrail
Predictions support inspection and maintenance planning. Human review is required. Models must report uncertainty and limitations.

### Known Data Limitation — Extreme IRI Values


