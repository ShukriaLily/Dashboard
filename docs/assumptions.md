# Assumptions

This document details the assumptions made about temporal ordering, data leakage prevention, splitting methodology, and data usage constraints.

## 1. Temporal Ordering Assumptions

### 1.1 Inspection Sequence Reflects Chronological Order

**Assumption**: The `inspection_sequence` field accurately reflects the chronological order of inspections for each bridge. Higher sequence numbers correspond to later inspection dates.

**Justification**: The data dictionary defines inspection_sequence as the ordinal position of each inspection observation. The feature engineering pipeline relies on this ordering to compute rate-of-change deltas.

**Risk if violated**: Rate-of-change features would be computed between non-consecutive time points, potentially introducing noise or misleading signals.

### 1.2 Training Labels Represent Prior Outcomes

**Assumption**: The `bridge_training_labels.csv` contains outcomes (what happened at the NEXT inspection) for earlier observation pairs. The `bridge_test_observations.csv` contains the LATEST observations for which we predict future outcomes.

**Justification**: The challenge structure defines this temporal split. For bridges with 3 inspections (sequences 1, 2, 3):
- Pairs (1→2) and (2→3) may be training labels (we know what happened)
- The final observation (sequence 3) is a test observation (we predict what happens next)

### 1.3 Stationarity of Deterioration Patterns

**Assumption**: Historical deterioration patterns (rates of change, factor interactions) are predictive of future deterioration within the prediction horizon.

**Justification**: Bridge deterioration is a gradual physical process driven by material fatigue, environmental exposure, and loading — factors that change slowly over biennial cycles.

**Limitation**: This assumption fails for sudden events (floods, vehicle strikes, seismic activity).

## 2. Data Leakage Prevention

### 2.1 No Future Information in Features

**Rule**: For any training observation at time t for bridge b, features may only contain information from bridge b at time <= t.

**Implementation**:
- Rate-of-change features are computed from inspections strictly preceding the observation
- No "future" inspections from the same bridge are used as features
- The first observation per bridge gets default values (0 delta, 24-month gap)

### 2.2 No Cross-Contamination in Validation

**Rule**: No bridge appears in both the training and validation sets within our internal split.

**Implementation**: GroupKFold with `challenge_bridge_id` as the group column ensures complete bridge separation. If bridge BR-001893 is in validation, NONE of its observations appear in training.

### 2.3 No Test Label Usage

**Rule**: The 875 test outcomes are withheld and unknown. They cannot influence any training decision.

**Implementation**: Test observations are scored only after model training is complete. No iterative tuning against test performance is performed.

### 2.4 No External Data Reconstruction

**Rule**: Later versions of NBI, HPMS, Delaware Open Data, or equivalent source records may not be used to reconstruct withheld evaluation outcomes (Challenge Rule #7).

**Implementation**: No external data sources were accessed. All features derive solely from the four provided CSV files and the data dictionary.

### 2.5 Geographic Cluster Features

**Assumption**: Using cluster-level statistics (mean rating, deterioration rate) from training data does not constitute leakage, because they aggregate across multiple bridges and represent "neighborhood" context rather than bridge-specific future information.

**Justification**: Cluster statistics are computed on the training set only. For validation, cluster features are derived from training-set bridges in the same cluster. For test predictions, cluster features use all available (non-test-label) data.

## 3. GroupKFold Split Rationale

### 3.1 Why GroupKFold (Not Random Split)

**Problem with random split**: A bridge like BR-001893 might have observations at sequences 1, 2, and 3. If sequence 2 is in training and sequence 3 is in validation, the model has seen this specific bridge's trajectory — the validation estimate is optimistically biased.

**GroupKFold solution**: All observations for a given `challenge_bridge_id` go to the same set (either all training or all validation). This simulates the real prediction scenario where some bridges are truly unseen.

### 3.2 Why 70/30 (Not 80/20 or K-Fold)

**70/30 tradeoff**:
- ~718 training rows provide enough signal for gradient-boosted trees
- ~307 validation rows provide a meaningful sample for metric estimation
- More aggressive splits (90/10) would reduce validation reliability with only ~100 rows
- Less aggressive splits (50/50) would starve the training set on an already-small dataset

**Not using full K-Fold**: With only 1,025 samples and computationally expensive steps (quantile regression, isotonic calibration, SHAP computation), a single 70/30 split is pragmatic. Reproducibility is ensured via `random_seed: 42`.

### 3.3 Relationship to Test Set

The internal 70/30 split serves a different purpose than the challenge's train/test split:

| Split | Purpose | Method |
|-------|---------|--------|
| Train (1,025) vs. Test (875) | Challenge-defined; predicting unknown outcomes | Temporal within each bridge |
| Train (718) vs. Validation (307) | Our internal tuning and evaluation | GroupKFold by bridge_id |

The test set (875) is NEVER used during training or hyperparameter selection.

## 4. Modeling Assumptions

### 4.1 Ordinal Nature of Ratings

**Assumption**: NBI ratings (0-9) are ordinal and can be treated as approximately continuous for regression purposes, with post-hoc clipping to [0, 9].

**Justification**: While ratings are integers, the underlying physical condition they measure is continuous. Regression allows finer-grained prediction (e.g., 5.7 indicates "closer to Fair/Good boundary than 5.3"). Clipping ensures validity.

### 4.2 Ensemble Diversity

**Assumption**: LightGBM and XGBoost produce sufficiently diverse predictions to benefit from ensembling.

**Justification**: Different tree construction algorithms (leaf-wise vs. level-wise), different regularization implementations, and stochastic subsampling produce models that err in different ways. Inverse-RMSE weighting ensures the better model dominates.

### 4.3 Isotonic Calibration Validity

**Assumption**: Isotonic regression on 307 validation samples produces a usable calibration mapping.

**Justification**: Isotonic regression is non-parametric and works well even with few calibration points. However, calibration may be unreliable in extreme probability regions (near 0 or 1) where few validation examples exist.

### 4.4 Default Values for First Observations

**Assumption**: Setting `months_since_previous_inspection = 24.0` and rate-of-change deltas = 0 for first observations is a neutral default that doesn't bias predictions.

**Justification**: 24 months is the standard biennial inspection cycle. A delta of 0 indicates "no observed change" which is the most conservative assumption. The model can learn to weight these features less for first observations if they're uninformative.

### 4.5 Scour Risk Encoding

**Assumption**: Higher scour_critical codes indicate more vulnerability, and this can be encoded as a monotonic risk factor.

**Justification**: NBI Item 113 codes follow an ordering where lower values indicate higher scour vulnerability. The encoding reverses this to "higher value = more risk" for interpretability.

## 5. No-Withheld-Data-Usage Rule

Per Challenge Rule #7 and Rule #8:

- We did NOT retrieve later versions of NBI data
- We did NOT access HPMS records beyond what was provided
- We did NOT use Delaware Open Data to look up bridge outcomes
- We did NOT use any external source that could reveal test observation outcomes
- All features and predictions derive solely from the four provided CSV files

This is documented here for transparency and compliance verification.
