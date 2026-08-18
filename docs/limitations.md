# Model Limitations

This document identifies known limitations, conditions of unreliability, and situations where predictions should receive additional human review.

## 1. Small Training Dataset

**Constraint**: Only 1,025 labeled training observations across ~711 bridges.

**Impact**:
- Limited model complexity — deep architectures or large feature sets risk overfitting
- Validation metrics have high variance due to small validation set (~307 samples)
- Rare deterioration patterns (e.g., rapid multi-point declines) are poorly represented
- Confidence intervals may be miscalibrated for underrepresented bridge types

**Mitigation**: Conservative hyperparameters, regularization, early stopping, and ensemble averaging to reduce variance.

## 2. Unseen Bridges (164 Test-Only)

**Constraint**: 164 of the 875 test observations come from bridges with no training labels.

**Impact**:
- The model must generalize to bridges it has never seen outcomes for
- No bridge-specific historical deterioration pattern is available for these structures
- Predictions rely entirely on feature-based similarity to bridges in the training set
- These predictions likely have higher uncertainty than bridges with training history

**Mitigation**: Geographic cluster features provide "neighborhood" context. Prediction intervals are wider for these bridges. Dashboard flags high-uncertainty predictions.

## 3. Culvert vs. Non-Culvert Differences

**Constraint**: Culverts have fundamentally different structural characteristics from bridges (no deck, superstructure, or substructure).

**Impact**:
- Feature engineering differs: rate-of-change features for deck/super/sub are not applicable to culverts
- Training data includes both types, but the model may not fully capture culvert-specific deterioration patterns
- Culvert proportion in training vs. test may differ, affecting generalization

**Mitigation**: `is_culvert` flag allows the model to learn different patterns. Separate handling ensures culvert_condition is the sole rating for culverts. Deck/super/sub features are excluded for culvert structures.

## 4. Single-Inspection Bridges

**Constraint**: Some bridges have only one historical inspection observation.

**Impact**:
- Rate-of-change features cannot be computed (defaulted to 0)
- No longitudinal trend information is available
- The model cannot learn this bridge's trajectory — only its current state and structural attributes
- Predictions for these bridges are less reliable

**Mitigation**: Default values (0 for deltas, 24 months for inspection gap) provide neutral assumptions. Geographic cluster features offer partial compensation through neighborhood trends.

## 5. Extreme Age Structures

**Constraint**: Some bridges are very old (100+ years) or very new (< 5 years).

**Impact**:
- Very old bridges may have non-linear deterioration patterns not captured by the training data
- Very new bridges may have insufficient inspection history for trend detection
- The training set may not represent the full age distribution of the test set
- Age-interaction features may extrapolate beyond observed ranges

**Mitigation**: Age features are used in interaction terms but not as sole predictors. The model's tree-based structure naturally handles non-linear relationships within the observed range.

## 6. Temporal Limitations

**Constraint**: The model is trained on a specific temporal window (2020-2025).

**Impact**:
- Does not account for future climate change effects on deterioration rates
- Cannot predict sudden events (vehicle strikes, floods, earthquakes, scour events)
- Assumes historical deterioration patterns continue into the future
- Seasonal effects within inspection cycles are not modeled

**Mitigation**: The system is designed for periodic retraining as new inspection data becomes available. Predictions should be updated after major events.

## 7. Discrete Ordinal Ratings

**Constraint**: NBI ratings are integers 0-9, but regression models produce continuous values.

**Impact**:
- Predicted values like 5.7 must be interpreted (closer to 6 than 5)
- Clipping to [0, 9] artificially truncates the prediction distribution at boundaries
- Prediction intervals near 0 or 9 may be asymmetric

**Mitigation**: Predictions are presented as continuous values (more informative than rounded integers). The dashboard shows both the continuous prediction and the implied condition class. Clipping count is logged for transparency.

## 8. Class Imbalance

**Constraint**: Deterioration events may be relatively rare in the training data.

**Impact**:
- The classifier may be biased toward predicting "no deterioration"
- Precision-recall tradeoff affects which bridges are flagged as at-risk
- Calibrated probabilities may still be poorly estimated for the rare class

**Mitigation**: `scale_pos_weight` addresses training imbalance. Isotonic calibration adjusts probability estimates on the validation set. PR-AUC is used alongside ROC-AUC for evaluation.

## 9. Geographic Generalization

**Constraint**: Training data covers a subset of Delaware counties and bridge types.

**Impact**:
- Bridges in underrepresented geographic areas may receive less reliable predictions
- Geographic cluster features are meaningless for bridges in clusters with no training examples
- Urban vs. rural deterioration differences may not be fully captured

**Mitigation**: Cluster features degrade gracefully (default to zero for unknown clusters). The prioritization framework considers multiple risk factors beyond geography.

## 10. Conditions Requiring Additional Human Review

Predictions should receive additional scrutiny when:

1. **Prediction interval width > 2 rating points** — high model uncertainty
2. **Bridge is in the 164 unseen-only set** — no historical labels available
3. **Bridge has only 1 inspection** — no trend information
4. **Bridge age > 80 years** — extrapolation beyond typical training patterns
5. **Scour critical rating is poor** — sudden failure risk not captured by gradual models
6. **Culvert with unusual condition pattern** — different deterioration mechanics
7. **Recent major event** (flood, vehicle strike) — model cannot predict discontinuities
8. **Prediction differs substantially from engineer's expectation** — may indicate data quality issues

## Important Disclaimer

These predictions are decision-support outputs for inspection and maintenance planning. They are NOT:
- Structural safety assessments
- Engineering certifications
- Automated maintenance decisions
- Predictions of structural failure or collapse

All predictions require review by qualified bridge engineers before informing operational decisions.
