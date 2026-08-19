# Assumptions

This document details the assumptions made about temporal ordering, data leakage prevention, splitting methodology, and data usage constraints.

## 1. Temporal Ordering Assumptions

### 1.1 Inspection Sequence Reflects Chronological Order (Bridge)

**Assumption**: The `inspection_sequence` field accurately reflects the chronological order of inspections for each bridge. Higher sequence numbers correspond to later inspection dates.

**Justification**: The data dictionary defines inspection_sequence as the ordinal position of each inspection observation. The feature engineering pipeline relies on this ordering to compute rate-of-change deltas.

**Risk if violated**: Rate-of-change features would be computed between non-consecutive time points, potentially introducing noise or misleading signals.

### 1.2 Measurement Sequence Reflects Chronological Order (Pavement)

**Assumption**: The `measurement_sequence` field accurately reflects the chronological order of measurements for each pavement segment. Higher sequence numbers correspond to later measurement dates.

**Justification**: The pavement feature engine sorts by `challenge_segment_id` ascending then `measurement_sequence` ascending before computing trend features. `months_since_previous_measurement` is used as the time delta denominator for rate features.

**Risk if violated**: IRI change rates would be computed across non-consecutive measurements, producing incorrect trend signals.

### 1.3 Training Labels Represent Prior Outcomes

**Assumption**: The `bridge_training_labels.csv` and `pavement_training_labels.csv` contain outcomes (what happened at the NEXT inspection/measurement) for earlier observation pairs. The test observations files contain the LATEST observations for which we predict future outcomes.

**Justification**: The challenge structure defines this temporal split. For bridges with 3 inspections (sequences 1, 2, 3):
- Pairs (1->2) and (2->3) may be training labels (we know what happened)
- The final observation (sequence 3) is a test observation (we predict what happens next)

### 1.4 Stationarity of Deterioration Patterns

**Assumption**: Historical deterioration patterns (rates of change, factor interactions) are predictive of future deterioration within the prediction horizon.

**Justification**: Bridge and pavement deterioration are gradual physical processes driven by material fatigue, environmental exposure, and loading — factors that change slowly over inspection/measurement cycles.

**Limitation**: This assumption fails for sudden events (floods, vehicle strikes, seismic activity, resurfacing).

## 2. Cross-Sectional Model Dominance (Decision D2)

### 2.1 The Pavement Model is Cross-Sectional, Not Longitudinal

**Honest statement**: Cross-sectional features carry the pavement model because 93.7% of labeled rows are first-measurement observations (`measurement_sequence = 1`). Trend features (`iri_change_prev`, `iri_change_per_month`, `iri_change_per_month_mean`) are computed per Requirement 2.5 and left as NaN for LightGBM's learned default branch, but they are effectively absent for nearly all training data.

**Measured facts**:
- `measurement_sequence` distribution: 1: 127,398 / 2: 7,342 / 3: 494
- Labeled rows at sequence 1: 7,342 of 7,836 (93.7%)
- `months_since_previous_measurement` null for labeled rows: 93.7%

**Consequence**: The model learns to predict `next_iri` primarily from:
- `current_iri` (the strongest signal)
- Distress indicators (`cracking_percent`, `rutting`, `faulting` presence flags)
- Surface type and functional system
- AADT and traffic composition
- `n_prior_measurements` (which is 0 for 93.7% of training)

We do not claim a longitudinal model. The trend features exist for the minority of rows that have history, and LightGBM routes missing values down a learned default branch — which is the honest treatment. Imputing a trend for 93.7% of rows would inject a constant that the model reads as signal.

### 2.2 Design Implication

The `n_prior_measurements` feature is added as an explicit regime feature so the model can learn the "no history" regime separately. The feature manifest reports trend-feature availability (`non_null_fraction` near 0.06 for `iri_change_prev`), making the sparsity visible to any reviewer.

## 3. Dashboard Diagnostics DROP Rows (Decision D13, OQ-3)

### 3.1 Reading of the DROP Decision

**Assumption**: The `dashboard_decision` column in `pavement_dashboard_diagnostics.csv` governs the display and raw-pass-through boundary, not derivation. DROP columns may be read as derivation sources; they may not appear as displayed fields or be fed raw to a model where a derived equivalent exists.

**Justification**: The diagnostics file marks `iri`, `aadt`, `measurement_sequence`, `months_since_previous_measurement`, and `iri_date_is_fallback` as DROP. Yet:
- Requirement 2.1 derives `current_iri` from `iri`
- Requirement 2.5 needs `measurement_sequence` and `months_since_previous_measurement`
- Requirements 2.8 and 5.1 need `aadt`
- Requirement 1.6 explicitly requires retaining `iri_date_is_fallback`

Requirement 1.6 overriding a DROP row is itself evidence that the requirements treat DROP as a display rule.

**Recorded derivation_source_columns allowlist**: `iri`, `aadt`, `aadt_single_unit`, `aadt_combination`, `measurement_sequence`, `months_since_previous_measurement`, `year_last_construction`, `year_last_improvement`.

### 3.2 Conflict Acknowledgment

Requirement 1.3's literal wording ("exclude every DROP column from modeling inputs") conflicts with Requirements 2.5, 2.8, and 5.1. The design proceeds on the display-boundary reading and records it here for transparency. If the intended reading is the literal one, then AADT-derived traffic exposure (R5.1), the AADT context features (R2.8), and the ordering keys for trend features (R2.5) all become unsatisfiable.

## 4. Data Leakage Prevention

### 4.1 No Future Information in Features

**Rule**: For any training observation at time t for asset a, features may only contain information from asset a at time <= t.

**Implementation**:
- Bridge: Rate-of-change features are computed from inspections strictly preceding the observation. First observations get default values (0 delta, 24-month gap).
- Pavement: Trend features are computed from measurements strictly preceding the observation within the segment (sorted by `measurement_sequence`). First observations carry explicit NaN, not imputed values.

### 4.2 GroupShuffleSplit by Asset Identifier

**Rule**: No asset appears in both the training and evaluation partitions.

**Implementation**: Both asset classes use `GroupShuffleSplit(random_state=42)` grouped by the asset identifier:
- Bridge: grouped by `challenge_bridge_id`
- Pavement: grouped by `challenge_segment_id`

This ensures no asset spans both partitions. If segment SEG-001 has observations at measurement sequences 1 and 2, both go to the same partition. The model cannot learn from one observation of an asset and be evaluated on another observation of the same asset — which would inflate generalization metrics.

**Split shape**: A single 70/30 split for both asset classes. Where a segment has more than one measurement, later-sequence observations go to the evaluation partition within the assigned group.

### 4.3 No Test Label Usage

**Rule**: The test outcomes (875 bridge, 45,126 pavement) are withheld and unknown. They cannot influence any training decision.

**Implementation**: Test observations are scored only after model training is complete. No iterative tuning against test performance is performed.

### 4.4 No External Data Reconstruction

**Rule**: Later versions of NBI, HPMS, Delaware Open Data, or equivalent source records may not be used to reconstruct withheld evaluation outcomes (Challenge Rule #7).

**Implementation**: No external data sources were accessed. All features derive solely from the provided CSV files and data dictionaries.

### 4.5 Geographic Cluster Features (Bridge)

**Assumption**: Using cluster-level statistics (mean rating, deterioration rate) from training data does not constitute leakage, because they aggregate across multiple bridges and represent "neighborhood" context rather than bridge-specific future information.

**Justification**: Cluster statistics are computed on the training set only. For validation, cluster features are derived from training-set bridges in the same cluster. For test predictions, cluster features use all available (non-test-label) data.

## 5. GroupKFold Split Rationale

### 5.1 Why GroupKFold / GroupShuffleSplit (Not Random Split)

**Problem with random split**: An asset might have observations at multiple sequences. If one sequence is in training and a later one is in validation, the model has seen this specific asset's trajectory — the validation estimate is optimistically biased.

**GroupKFold/GroupShuffleSplit solution**: All observations for a given asset identifier go to the same set (either all training or all validation). This simulates the real prediction scenario where some assets are truly unseen.

### 5.2 Why 70/30

**70/30 tradeoff**:
- Sufficient training rows provide signal for gradient-boosted trees
- Sufficient validation rows provide a meaningful sample for metric estimation
- Reproducibility is ensured via `random_seed: 42`

### 5.3 Relationship to Test Set

The internal 70/30 split serves a different purpose than the challenge's train/test split:

| Split | Purpose | Method |
|-------|---------|--------|
| Train vs. Test (challenge) | Predicting unknown outcomes | Defined by challenge organizers |
| Train vs. Validation (ours) | Internal tuning and evaluation | GroupShuffleSplit by asset_id |

The test sets are NEVER used during training or hyperparameter selection.

## 6. Modeling Assumptions

### 6.1 Ordinal Nature of Bridge Ratings

**Assumption**: NBI ratings (0-9) are ordinal and can be treated as approximately continuous for regression purposes, with post-hoc clipping to [0, 9].

**Justification**: While ratings are integers, the underlying physical condition they measure is continuous. Regression allows finer-grained prediction (e.g., 5.7 indicates "closer to Fair/Good boundary than 5.3"). Clipping ensures validity.

### 6.2 IRI as Continuous Unbounded-Above

**Assumption**: IRI is continuous and unbounded above (measured range 24.0 to 2,977.0). Predictions are clipped at 0 from below but not from above.

**Justification**: IRI measures roughness physically; values above 400 represent severely deteriorated pavement. Capping predictions would be wrong by construction for exactly the segments that matter most (126 labeled rows have `next_iri > 400`).

### 6.3 Huber Loss for Extreme IRI Values (Decision D4)

**Assumption**: Huber loss with alpha=25.0 IRI units provides an appropriate tradeoff between robustness to extremes and sensitivity to ordinary deterioration.

**Justification**: `alpha=25.0` sits above the interquartile range of `iri_change` (-1 to 0) and below the extreme tail, so ordinary year-to-year drift stays in the quadratic region while extreme values (resurfacing events, max IRI 2,977) don't dominate the objective.

### 6.4 Ensemble Diversity (Bridge)

**Assumption**: LightGBM and XGBoost produce sufficiently diverse predictions to benefit from ensembling.

**Justification**: Different tree construction algorithms (leaf-wise vs. level-wise), different regularization implementations, and stochastic subsampling produce models that err in different ways. Inverse-RMSE weighting ensures the better model dominates.

### 6.5 Default Values for First Observations (Bridge)

**Assumption**: Setting `months_since_previous_inspection = 24.0` and rate-of-change deltas = 0 for first observations is a neutral default that doesn't bias predictions.

**Justification**: 24 months is the standard biennial inspection cycle. A delta of 0 indicates "no observed change" which is the most conservative assumption.

## 7. No-Withheld-Data-Usage Rule

Per Challenge Rule #7 and Rule #8:

- We did NOT retrieve later versions of NBI data
- We did NOT access HPMS records beyond what was provided
- We did NOT use Delaware Open Data to look up bridge or pavement outcomes
- We did NOT use any external source that could reveal test observation outcomes
- All features and predictions derive solely from the provided CSV files

This is documented here for transparency and compliance verification.
