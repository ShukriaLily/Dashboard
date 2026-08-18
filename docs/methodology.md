# Methodology

This document details the technical decisions made throughout the pipeline, from data preparation through final ensemble predictions.

## 1. Data Cleaning

### 1.1 Data Sources

The pipeline ingests four CSV files from the bridge track:

| File | Rows | Purpose |
|------|------|---------|
| `bridge_inspection_history.csv` | 1,915 | All available inspection observations (2020-2025) |
| `bridge_inventory.csv` | ~890 | Static bridge attributes (age, material, structure type) |
| `bridge_training_labels.csv` | 1,025 | Known next-inspection outcomes for training |
| `bridge_test_observations.csv` | 875 | Observations requiring prediction |

### 1.2 Join Strategy

Inspection history is joined with inventory data on `challenge_bridge_id`. Unmatched records are logged and excluded. The join match rate is documented in the quality report.

### 1.3 Imputation Strategy: Median

**Choice**: Median imputation for all numeric columns (deck_condition, superstructure_condition, substructure_condition, culvert_condition, aadt, operating_rating, inventory_rating).

**Rationale**:
- Median is robust to outliers, which are common in condition ratings and traffic volumes
- NBI ratings are discrete ordinal values; median preserves the distribution center without being pulled by extreme values
- Simple and reproducible; avoids introducing model-based imputation complexity on a small dataset
- The alternative (forward-fill) would require temporal ordering and could introduce leakage for first observations

### 1.4 Culvert Handling

Culvert-type structures have `culvert_condition` populated but deck, superstructure, and substructure ratings are not applicable. The pipeline:

1. Identifies culverts where `culvert_condition` is non-null and deck/super/sub are all NaN
2. Adds an `is_culvert` flag column
3. Keeps deck/super/sub as NaN for culverts (not imputed) — these columns are excluded from features for culvert structures
4. Uses only `culvert_condition` as the applicable rating for culverts

This "separate" strategy avoids conflating structurally different asset types.

### 1.5 Categorical Decoding

Numeric codes in `structure_type_main`, `maintenance_responsibility`, `owner`, and `scour_critical` are decoded to human-readable labels using the data dictionary. This enables interpretable SHAP explanations and dashboard displays.

### 1.6 Rating Validation

Condition ratings outside the valid NBI 0-9 range are flagged with a boolean column (`invalid_rating_flag`). The original values are preserved for transparency. The quality report documents how many observations have invalid ratings and which columns are affected.

## 2. Feature Engineering

### 2.1 Rate-of-Change Features

For bridges with multiple inspections (sorted by `inspection_sequence`), we compute:
- `deck_condition_delta`: Change between consecutive inspections
- `superstructure_condition_delta`: Same for superstructure
- `substructure_condition_delta`: Same for substructure
- `lowest_applicable_rating_delta`: Change in the minimum applicable rating

**Rationale**: Deterioration is a process. The rate of change captures whether a bridge is actively declining, stable, or improving — more predictive than current condition alone.

The first observation per bridge receives a delta of 0 (no prior reference).

### 2.2 Age Features

- `bridge_age = snapshot_year - year_built`: Captures structural age effects
- `months_since_first_inspection`: Time under observation, from the dataset

**Rationale**: Older bridges generally deteriorate faster. Age interacts with material type and traffic load.

### 2.3 Structural Capacity Features

- `operating_rating`: Maximum permissible live load
- `inventory_rating`: Standard traffic load capacity
- `load_ratio = operating_rating / inventory_rating`: Capacity utilization indicator (capped to avoid division by zero)
- `structural_evaluation`: NBI structural evaluation encoding

**Rationale**: Load capacity relative to demand indicates stress on the structure.

### 2.4 Inspection Features

- `inspection_sequence`: Ordinal position in the bridge's inspection timeline
- `months_since_previous_inspection`: Time gap between consecutive inspections
- Default of 24.0 months for first observations (standard biennial cycle)

**Rationale**: Longer gaps between inspections may correlate with more deterioration; sequence position captures inspection maturity.

### 2.5 Interaction Features

- `condition_x_age`: Current condition * bridge age — captures accelerated deterioration in older bridges
- `condition_x_traffic`: Current condition * log(AADT+1) — high traffic amplifies wear
- `age_x_structure_type`: Age interacted with structure type encoding
- `scour_x_age`: Scour vulnerability * age — water exposure compounds with time

**Rationale**: Deterioration mechanisms are non-additive. A fair-condition bridge with high traffic ages differently than one with low traffic.

### 2.6 Multi-Component Deterioration Indicator

The average rate-of-change across all applicable component ratings for each bridge. This captures whether a bridge is experiencing coordinated deterioration across multiple systems simultaneously.

### 2.7 Geographic Cluster Features

Bridges are grouped by county + functional class into geographic clusters. For each cluster:
- `cluster_mean_rating`: Average condition across the cluster
- `cluster_deterioration_rate`: Proportion declining in the cluster
- `cluster_poor_proportion`: Fraction in "Poor" condition class
- `n_nearby_deteriorating`: Count of deteriorating bridges in the same cluster

**Rationale**: Infrastructure deterioration is often correlated geographically (shared environmental conditions, construction era, traffic patterns). A bridge in a cluster of declining bridges is itself more likely to decline.

## 3. Model Selection

### 3.1 Why Gradient-Boosted Trees

**LightGBM and XGBoost** were selected as primary models for several reasons:

1. **Tabular data performance**: Gradient-boosted trees consistently outperform other approaches on structured tabular data
2. **Handles mixed types**: Naturally handles numeric and categorical features without extensive preprocessing
3. **Missing value handling**: Built-in handling of missing values (important given culvert NaN patterns)
4. **Interpretability**: Compatible with SHAP TreeExplainer for exact Shapley values
5. **Computational efficiency**: Fast training on the small dataset (1,025 rows)
6. **Regularization**: Built-in L1/L2 regularization prevents overfitting on small datasets

### 3.2 Why an Ensemble

Using both LightGBM and XGBoost provides:
- **Reduced variance**: Different tree construction algorithms produce diverse predictions
- **Robustness**: If one model overfits to specific patterns, the other may not
- **Better calibration**: Averaging improves probability calibration

### 3.3 Survival Analysis (Optional Component)

A Random Survival Forest estimates time-to-condition-class-change (e.g., time until a Fair bridge becomes Poor). This adds:
- A temporal dimension beyond point predictions
- A hazard score incorporated into the ensemble risk calculation
- Additional interpretability for maintenance planners ("when" not just "what")

## 4. Train/Validation Split

### 4.1 Strategy: 70/30 GroupKFold by Bridge ID

**Split**: ~718 training rows / ~307 validation rows from the 1,025 labeled observations.

**Method**: `GroupKFold` with `challenge_bridge_id` as the group column.

**Justification**:
- **No bridge leakage**: A bridge's inspection history in training could reveal patterns about its validation observations. GroupKFold ensures complete bridge separation.
- **70/30 ratio**: With only 1,025 samples, 70/30 balances having enough training data against a meaningful validation set for reliable metric estimates.
- **Not temporal split**: The challenge already defines temporal ordering (earlier observations = training, latest = test). Our internal split is for hyperparameter tuning, not temporal validation.
- **Simulates unseen bridges**: The 164 test-only bridges have no training labels. Our validation split mimics this by holding out entire bridges.

### 4.2 Why Not K-Fold Cross-Validation

While K-fold would provide more stable estimates, the small dataset and computational cost of training quantile models, calibrating classifiers, and computing SHAP values make a single 70/30 split pragmatic. The split is reproducible via `random_seed: 42`.

## 5. Hyperparameter Choices

### 5.1 LightGBM (Regression and Classification)

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| `n_estimators` | 1000 | High ceiling with early stopping |
| `learning_rate` | 0.05 | Conservative for small dataset |
| `max_depth` | 6 | Moderate complexity; prevents deep overfitting |
| `num_leaves` | 63 | 2^6 - 1; consistent with max_depth |
| `min_child_samples` | 20 | ~2% of training data; prevents overfitting on rare patterns |
| `subsample` | 0.8 | Stochastic gradient boosting for variance reduction |
| `colsample_bytree` | 0.8 | Feature subsampling for diversity |
| `reg_alpha` | 0.1 | Light L1 regularization |
| `reg_lambda` | 1.0 | Moderate L2 regularization |
| `early_stopping_rounds` | 50 | Stops when validation stops improving |

### 5.2 XGBoost

Parameters mirror LightGBM with XGBoost-equivalent names. `min_child_weight=20` corresponds to `min_child_samples=20`.

### 5.3 Quantile Regression

Quantile models use `max_depth=5` and `num_leaves=31` (slightly simpler) because quantile loss is noisier and benefits from additional regularization.

### 5.4 Classification-Specific

- `scale_pos_weight`: Auto-computed as `n_negative / n_positive` to handle class imbalance
- `calibration_method`: Isotonic regression (non-parametric, better for small datasets)
- `threshold`: 0.5 default; can be optimized via precision-recall analysis

## 6. Ensemble Weighting

### 6.1 Regression Ensemble

Weights are computed from **inverse validation RMSE**:

```
weight_i = (1 / rmse_i) / sum(1 / rmse_j for j in models)
```

This gives higher weight to the model that performs better on held-out data. If one model achieves RMSE=1.0 and another RMSE=1.5, the first gets ~60% weight and the second ~40%.

### 6.2 Classification Ensemble

The classification ensemble averages calibrated probabilities from both LightGBM and XGBoost classifiers. Equal weighting is used after calibration since both are isotonic-calibrated and the averaging itself provides calibration improvement.

### 6.3 Post-Processing

- **Clipping**: All regression predictions are clipped to [0, 9] after ensemble averaging
- **Probability bounds**: Classification probabilities are naturally in [0, 1] after calibration
- **Prediction intervals**: Union of LightGBM quantile predictions (10th and 90th percentile)

## 7. Prediction Intervals

Prediction intervals are generated via **LightGBM quantile regression**:

- Lower bound: 10th percentile model prediction
- Upper bound: 90th percentile model prediction
- Nominal coverage: 80%

**Why quantile regression over conformal prediction**: With only ~307 validation samples, conformal prediction intervals may be too wide. Quantile regression provides tighter intervals that are still informative for decision-making.

High-uncertainty predictions (interval width > 2 rating points) are flagged in the dashboard.

## 8. Explainability

SHAP TreeExplainer provides:
- **Global importance**: Mean |SHAP value| across all predictions — identifies which features matter most overall
- **Local explanations**: Per-prediction SHAP values — explains why this specific bridge got this prediction
- **Top-5 features per prediction**: Sorted by |SHAP| descending for dashboard display

SHAP is preferred over permutation importance because it provides signed, additive explanations (positive or negative contribution) rather than unsigned importance.

## 9. Risk Scoring

The composite risk score combines multiple signals:

```
risk_score = (
    0.25 * normalize(9 - predicted_rating) +
    0.30 * deterioration_probability +
    0.15 * condition_severity +
    0.10 * normalize(log(aadt + 1)) +
    0.10 * survival_hazard +
    0.10 * geographic_cluster_factor
)
```

**Priority tiers**:
- Critical: risk > 0.80
- High: risk > 0.60
- Medium: risk > 0.35
- Low: risk <= 0.35

AADT serves as tiebreaker for bridges with equal risk scores (higher traffic = higher priority).
