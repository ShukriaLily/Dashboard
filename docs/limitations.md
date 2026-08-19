# Model Limitations

This document identifies known limitations, conditions of unreliability, and situations where predictions should receive additional human review.

## No Safety Determination

Predictions do not declare assets safe or unsafe. The models produce no safety determination, no prediction of structural collapse, and no automated maintenance schedule. All outputs are decision-support aids for inspection prioritization only, per CHALLENGE_RULES.md rules 1, 2, and 11.

## Narrative Limitations

Narratives are generated from numeric model outputs using Amazon Bedrock foundation models. Generated text can be factually incorrect or incomplete. Narratives inherit the limitations of the underlying models. Each narrative requires review by a qualified person before it informs an inspection decision.

## Foundation Model Scope

The Bedrock foundation models named in the Permitted Model Set generate explanatory narrative text only. Those models contribute nothing to any numeric prediction. Every numeric prediction and every accuracy value reported derives from the gradient-boosting models and the survival models trained on the challenge data.

Substituting any Permitted Model Set member for the Primary Model or the Fallback Model changes narrative wording, invocation cost, and invocation latency while leaving every value in every submission output and every metrics report unchanged.

## Direction Inversion

IRI is inverted relative to NBI condition ratings: a higher IRI value indicates worse pavement condition, while a higher NBI rating indicates better bridge condition. Every component that computes a condition direction applies the asset-class-specific direction and records the applied asset class in its output metadata.

## Per-Asset Human-Review Conditions

The following conditions warrant additional human review before acting on a prediction:

### Bridge

| Condition | Threshold | Config Key | Config File |
|-----------|-----------|------------|-------------|
| Prediction interval width | > 2 rating points | `review_thresholds.interval_width_rating_points` | `configs/prioritization.yaml` |
| Deterioration probability | within 0.4 to 0.6 inclusive | — | — |
| Narrative source | `fallback` | — | — |

### Pavement

| Condition | Threshold | Config Key | Config File |
|-----------|-----------|------------|-------------|
| Prediction interval width | > 40 IRI units | `review_thresholds.interval_width_iri` | `configs/prioritization.yaml` |
| Deterioration probability | within 0.4 to 0.6 inclusive | — | — |
| Narrative source | `fallback` | — | — |
| Extreme IRI flag | `iri_extreme_flag = true` | — | — |
| Date fallback flag | `iri_date_is_fallback = true` | — | — |

## Pavement Data-Quality Limitations

### Missing-Value Fractions

The pavement source data carries substantial missing values in key columns:

| Column | Missing Fraction |
|--------|-----------------|
| `iri_value_type` | 99.99% |
| `faulting` | 94.5% |
| `year_last_improvement` | 92.8% |
| `year_last_construction` | 92.77% |
| `sample_id` | 88.47% |
| `nhs` | 78.83% |
| `section_length` | 62.57% |
| `aadt` | 26.93% |

Only 7,836 of 135,234 pavement observations carry prediction labels.

### Pavement Distress Missing Values (Labeled Rows)

Among the 7,836 labeled pavement observations used for model training:

| Distress Measure | Missing Fraction |
|-----------------|-----------------|
| Cracking | 78% |
| Rutting | 78% |
| Faulting | 93% |

Presence indicators (`*_present`) distinguish a recorded zero from a missing measurement, ensuring the model treats absence as informative rather than as zero distress.

## Disaggregated Metrics

Evaluation metrics are disaggregated by county, by functional class, and by asset subtype (culverts vs. bridges for the bridge track; `surface_type` groups for the pavement track). The repository states whether prediction quality differs across those groups rather than asserting uniform quality. Where a disaggregation group holds fewer than 30 evaluation observations, the observation count is reported and the group metric is labeled as low-confidence.

For pavement, county disaggregation is unavailable because the HPMS pavement source contains no county field. Pavement metrics are disaggregated by `functional_system` and `surface_type` only, with the reason recorded as a Metric_Unavailable_Reason.

## Data-Leakage Prevention

### Temporal Ordering of Features

For any training observation at time t for asset a, features contain information only from asset a at time <= t. Rate-of-change and trend features are computed from measurements strictly preceding the observation. First observations receive explicit missing values (pavement) or default values (bridge) rather than imputed future information.

### Splitting by Asset Identifier (GroupShuffleSplit)

Both asset classes use GroupShuffleSplit grouped by the asset identifier (`challenge_bridge_id` for bridges, `challenge_segment_id` for pavement) to ensure no asset spans both the training and evaluation partitions. This prevents the model from learning asset-specific patterns and then being evaluated on the same asset — which would inflate metrics.

### No External Data Reconstruction

No later-version NBI record, later-version HPMS record, or Delaware Open Data record was used to reconstruct a withheld outcome, per CHALLENGE_RULES.md rules 7 and 8.

## Bridge-Specific Limitations

- **Small training dataset**: 1,025 labeled training observations across approximately 711 bridges limits model complexity and produces higher metric variance.
- **Unseen bridges**: 164 of 875 test observations come from bridges with no training labels; predictions rely entirely on feature-based similarity.
- **Culvert vs. non-culvert differences**: Fundamentally different structural characteristics; separate handling ensures culvert_condition is the sole rating for culverts.
- **Single-inspection bridges**: Rate-of-change features cannot be computed (defaulted to 0); predictions for these bridges are less reliable.
- **Discrete ordinal ratings**: NBI ratings are integers 0-9 but regression produces continuous values; clipping to [0, 9] may truncate the distribution at boundaries.

## Pavement-Specific Limitations

- **Cross-sectional model dominance**: 93.7% of labeled rows are first-measurement observations, meaning trend features are missing for nearly all training data. Cross-sectional features (current IRI, distress, surface type, functional system, AADT) carry the model. This is not a longitudinal model.
- **Extreme IRI values**: 2,893 rows have IRI > 400 (max 2,977). Huber loss with alpha=25.0 prevents these from dominating the objective, but predictions at the extremes carry higher uncertainty.
- **No geographic identifiers**: The pavement source contains no county, route, latitude, or longitude — limiting spatial analysis to functional-class corridor comparisons only.
- **Low deterioration prevalence**: Only 264 of 7,836 labeled rows (3.37%) show `iri_increase_ge_10 = true`, requiring scaled positive-class weighting and making single-split metrics unstable.

## Important Disclaimer

These predictions are decision-support outputs for inspection and maintenance planning. They are NOT:
- Structural safety assessments
- Engineering certifications
- Automated maintenance decisions
- Predictions of structural failure or collapse

All predictions require review by qualified engineers before informing operational decisions.
