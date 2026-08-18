# Requirements Document

## Introduction

This feature delivers a predictive bridge maintenance solution for a data science challenge. The system ingests historical NBI-style bridge inspection data from Delaware, predicts future component condition ratings and deterioration risk, explains contributing factors, and presents results in an inspection-prioritization dashboard for human planners.

The solution addresses two prediction targets: regression on the next lowest applicable component rating (`next_lowest_applicable_rating`, discrete 0–9 scale) and classification on whether the bridge will deteriorate at its next inspection (`deteriorated_next_inspection`). Predictions are decision-support outputs for inspection and maintenance planning — they must not be used to declare a bridge safe or unsafe or to predict structural collapse.

## Glossary

- **Pipeline**: The end-to-end data processing and modeling system that ingests raw bridge data, produces predictions, and serves results to the dashboard.
- **Data_Cleaner**: The component responsible for handling missing values, coded fields, and data quality issues in raw bridge inspection and inventory records.
- **Feature_Engine**: The component that constructs longitudinal inspection-trend features and engineered variables from cleaned bridge observations.
- **Regression_Model**: The machine learning model that predicts the continuous/discrete `next_lowest_applicable_rating` for a bridge at its next inspection.
- **Classification_Model**: The machine learning model that predicts the probability that a bridge's lowest applicable rating will decline at the next inspection (`deteriorated_next_inspection`).
- **Explainer**: The component that computes feature importance and per-prediction explanations (e.g., SHAP values) for model outputs.
- **Dashboard**: The interactive web-based interface that displays predictions, risk scores, uncertainty, contributing factors, and inspection prioritization to human planners.
- **NBI Rating**: National Bridge Inventory condition rating on a 0–9 scale (9=excellent, 0=failed).
- **Condition Class**: Categorical classification — Good (rating >= 7), Fair (rating 5–6), Poor (rating <= 4).
- **Lowest Applicable Rating**: The minimum of deck, superstructure, substructure, or culvert condition ratings, whichever components apply to the structure.
- **Observation**: A single bridge inspection record identified by `inspection_observation_id`, representing one bridge's condition at a point in time.
- **Bridge**: A structure identified by `challenge_bridge_id`, tracked longitudinally across multiple inspection cycles.
- **AADT**: Annual Average Daily Traffic count for the bridge.
- **Scour Critical**: NBI Item 113 rating indicating vulnerability to scour (foundation undermining by water).
- **Operating Rating**: The maximum permissible live load (in tons) the bridge can carry.
- **Inventory Rating**: The load level at which the bridge can carry standard traffic without restriction.

## Requirements

### Requirement 1: Data Ingestion and Cleaning

**User Story:** As a data scientist, I want the pipeline to ingest and clean raw bridge inspection and inventory data, so that downstream modeling receives consistent, well-documented inputs.

#### Acceptance Criteria

1. WHEN raw CSV files are provided, THE Data_Cleaner SHALL parse `bridge_inspection_history.csv`, `bridge_training_labels.csv`, `bridge_test_observations.csv`, and `bridge_inventory.csv` into structured dataframes.
2. WHEN the inventory and inspection datasets are loaded, THE Data_Cleaner SHALL join them on `bridge_inventory.challenge_bridge_id = bridge_inspection_history.challenge_bridge_id` and document any unmatched records.
3. WHEN missing values are detected in numeric columns (deck_condition, superstructure_condition, substructure_condition, culvert_condition, aadt, operating_rating, inventory_rating), THE Data_Cleaner SHALL apply a documented imputation strategy and log the count of imputed values per column.
4. WHEN a bridge is a culvert (culvert_condition is populated but deck/super/sub are not), THE Data_Cleaner SHALL correctly identify it as a culvert-type structure and handle the non-applicable component ratings appropriately.
5. WHEN coded categorical fields (structure_type_main, maintenance_responsibility, owner, bridge_functional_class, bridge_material_type, bridge_structure_type, scour_critical) contain values, THE Data_Cleaner SHALL map them to interpretable labels using the data dictionary definitions.
6. WHEN condition ratings contain values outside the valid 0–9 range, THE Data_Cleaner SHALL flag those observations for review and document the chosen treatment.
7. THE Data_Cleaner SHALL produce a data-quality report summarizing missingness rates, invalid value counts, join match rates, and imputation decisions for each column.

### Requirement 2: Feature Engineering

**User Story:** As a data scientist, I want longitudinal inspection-trend features constructed from the time-series of bridge inspections, so that models can capture how bridge condition changes over time.

#### Acceptance Criteria

1. WHEN a bridge has multiple inspections across years, THE Feature_Engine SHALL compute rate-of-change features for deck_condition, superstructure_condition, substructure_condition, and lowest_applicable_rating between consecutive inspections.
2. WHEN a bridge has inspection history, THE Feature_Engine SHALL compute the bridge age (`snapshot_year - year_built`) and time since the first recorded inspection as numeric features.
3. THE Feature_Engine SHALL encode the `inspection_sequence` position and `months_since_previous_inspection` as numeric features for each observation.
4. WHEN structural evaluation and load rating data (operating_rating, inventory_rating, structural_evaluation) is available, THE Feature_Engine SHALL incorporate these as features representing structural capacity.
5. THE Feature_Engine SHALL produce interaction features combining current condition class with bridge age, traffic volume, and structural type to capture accelerated deterioration patterns.
6. WHEN `months_since_previous_inspection` is missing (first observation for a bridge), THE Feature_Engine SHALL assign a documented default value.
7. THE Feature_Engine SHALL compute a multi-component deterioration indicator combining trends from all applicable component ratings (deck, superstructure, substructure, or culvert).
8. WHEN scour_critical data is available, THE Feature_Engine SHALL encode it as a risk factor feature for bridges over waterways.

### Requirement 3: Model Training — Rating Regression

**User Story:** As a data scientist, I want to train a regression model that predicts the next lowest applicable component rating, so that planners can anticipate future bridge condition.

#### Acceptance Criteria

1. THE Regression_Model SHALL be trained on the `bridge_training_labels.csv` outcomes joined with engineered features from the inspection history and inventory datasets.
2. THE Regression_Model SHALL be evaluated using Root Mean Squared Error (RMSE) and Mean Absolute Error (MAE) on a held-out validation set.
3. THE Regression_Model SHALL produce a `next_lowest_applicable_rating` prediction for each observation in `bridge_test_observations.csv`.
4. THE Regression_Model SHALL output a prediction interval or uncertainty estimate alongside each point prediction.
5. WHEN predictions fall outside the valid 0–9 rating range, THE Regression_Model SHALL clip them to [0, 9] and log the count of clipped predictions.
6. THE Regression_Model SHALL be validated against data-leakage risks by ensuring no future-inspection features from the same bridge leak into training inputs.
7. THE Regression_Model SHALL account for the discrete ordinal nature of NBI ratings (integer values 0–9) in its loss function or post-processing.

### Requirement 4: Model Training — Deterioration Classification

**User Story:** As a data scientist, I want to train a classification model that predicts the probability of a bridge deteriorating at its next inspection, so that planners can identify at-risk structures for earlier inspection.

#### Acceptance Criteria

1. THE Classification_Model SHALL be trained on the binary `deteriorated_next_inspection` target from `bridge_training_labels.csv` joined with engineered features.
2. THE Classification_Model SHALL be evaluated using Area Under the ROC Curve (AUC-ROC), Precision-Recall AUC, and F1-score on a held-out validation set.
3. THE Classification_Model SHALL output a calibrated probability score between 0 and 1 for each test observation, representing the likelihood of rating decline at the next inspection.
4. WHEN the class distribution is imbalanced, THE Classification_Model SHALL employ an appropriate strategy (class weighting, resampling, or threshold tuning) and document the chosen approach.
5. THE Classification_Model SHALL report the positive-class prevalence in training data and the chosen decision threshold with its justification.

### Requirement 5: Model Explainability

**User Story:** As a bridge maintenance planner, I want to understand what factors drive each prediction, so that I can trust and act on the model's recommendations.

#### Acceptance Criteria

1. THE Explainer SHALL compute global feature importance rankings for both the Regression_Model and Classification_Model.
2. WHEN a prediction is generated for a specific observation, THE Explainer SHALL produce local feature-contribution explanations (e.g., SHAP values) showing which features pushed the prediction higher or lower.
3. THE Explainer SHALL identify the top 5 contributing features for each prediction and make them available to the Dashboard.
4. THE Explainer SHALL document any features that exhibit unexpected importance patterns and flag them for potential data-leakage review.

### Requirement 6: Inspection Prioritization

**User Story:** As a bridge maintenance planner, I want bridges ranked by deterioration risk and urgency, so that I can allocate limited inspection and maintenance resources to the most critical structures first.

#### Acceptance Criteria

1. THE Pipeline SHALL compute a composite risk score for each bridge that incorporates predicted next rating, probability of deterioration, current condition class, traffic volume, and structural capacity indicators.
2. THE Pipeline SHALL rank all test bridges by composite risk score in descending order (highest risk first).
3. WHEN two bridges have similar risk scores, THE Pipeline SHALL use AADT as a tiebreaker, prioritizing higher-traffic structures.
4. THE Pipeline SHALL assign each bridge to a priority tier: Critical, High, Medium, or Low based on documented risk-score thresholds.
5. THE Pipeline SHALL produce a prioritized inspection list exportable as CSV with columns: bridge_id, predicted_next_rating, deterioration_probability, risk_score, priority_tier, top_contributing_factors.

### Requirement 7: Decision-Support Dashboard

**User Story:** As a bridge maintenance planner, I want an interactive dashboard that displays predicted bridge condition, risk levels, uncertainty, and contributing factors, so that I can explore results and make informed inspection and maintenance decisions.

#### Acceptance Criteria

1. THE Dashboard SHALL display a summary view showing the distribution of bridges across priority tiers (Critical, High, Medium, Low) with bridge counts and average predicted rating per tier.
2. THE Dashboard SHALL provide a bridge-detail view that shows predicted next rating, deterioration probability, confidence interval, condition class transition risk, and top contributing features for a selected bridge.
3. THE Dashboard SHALL allow filtering bridges by county, functional class, condition class, priority tier, and traffic volume range.
4. THE Dashboard SHALL display a clear disclaimer stating that predictions are decision-support outputs for inspection planning and require human review — they do not declare bridges safe or unsafe.
5. THE Dashboard SHALL visualize the historical inspection rating trend for a selected bridge alongside the predicted next value and uncertainty band.
6. WHEN a prediction has high uncertainty (confidence interval width exceeding 2 rating points), THE Dashboard SHALL visually flag that bridge as requiring additional review.
7. THE Dashboard SHALL include a model-limitations section documenting known constraints, data quality issues, and conditions under which predictions are less reliable.
8. THE Dashboard SHALL include a narrative walkthrough page or summary that tells the "story" of the analysis — problem context, approach taken, key findings, and actionable insights — suitable for a non-technical audience or live demo.

### Requirement 8: Documentation and Reproducibility

**User Story:** As a challenge evaluator, I want comprehensive documentation of the solution's assumptions, data treatment, and limitations, so that I can validate the methodology and reproduce results.

#### Acceptance Criteria

1. THE Pipeline SHALL produce documentation covering: data cleaning decisions, imputation strategies, feature engineering rationale, model selection reasoning, and hyperparameter choices.
2. THE Pipeline SHALL document all assumptions about temporal ordering, data leakage prevention, and train/test splitting methodology.
3. THE Pipeline SHALL list all external libraries, tools, and AI assistance used in developing the solution.
4. THE Pipeline SHALL document model limitations, including conditions where predictions are unreliable (e.g., bridges with only one historical inspection, culverts vs non-culverts, extreme age structures).
5. THE Pipeline SHALL provide instructions to reproduce predictions from raw data through final outputs using a documented execution sequence.
6. THE Pipeline SHALL NOT use later versions of NBI, HPMS, Delaware Open Data, or equivalent source records to reconstruct withheld evaluation outcomes.
7. THE Pipeline SHALL document the cloud computing platform used (AWS services, configurations, costs) and what was learned from using it.

### Requirement 9: Creativity Features — Scenario Simulation & Advanced Analysis

**User Story:** As a bridge maintenance planner, I want what-if scenario analysis and geographic deterioration insights, so that I can make proactive decisions about inspection scheduling and budget allocation beyond simple per-bridge predictions.

#### Acceptance Criteria

1. THE Pipeline SHALL include a Scenario Simulator that projects a bridge's rating trajectory if inspection or maintenance is deferred by N inspection cycles (e.g., 1–5 cycles of ~24 months each).
2. THE Scenario Simulator SHALL demonstrate monotonicity: deferring maintenance by more cycles SHALL produce equal or worse predicted ratings compared to fewer cycles of deferral.
3. THE Pipeline SHALL include a Geographic Cluster Analysis that groups bridges by county and functional class, computes cluster-level deterioration statistics, and flags geographic areas where multiple bridges are deteriorating simultaneously.
4. THE Pipeline SHALL include a Survival Analysis model that estimates time-to-condition-class-change (e.g., time until a Fair bridge becomes Poor), providing an additional risk signal beyond point predictions.
5. THE Scenario Simulator SHALL be accessible through the Dashboard as an interactive what-if tool (e.g., slider for "defer inspection by N cycles" showing projected rating trajectory).
6. THE Pipeline SHALL compute a network-level impact estimate showing how deferring maintenance on a group of bridges affects the overall bridge inventory condition distribution.

### Requirement 10: Delaware Adoption & Statewide Impact

**User Story:** As a challenge evaluator, I want to understand how this prototype could realistically be adopted by Delaware DOT and scaled into a statewide asset-health platform, so that I can assess the practical value of the solution.

#### Acceptance Criteria

1. THE Pipeline SHALL produce a `docs/delaware_adoption.md` document describing how the system integrates with DelDOT's existing biennial bridge inspection workflow.
2. THE document SHALL describe a phased adoption pathway from prototype to statewide platform (e.g., Phase 1: bridge prediction → Phase 2: add pavement → Phase 3: integrate with existing asset management systems → Phase 4: real-time data feeds).
3. THE document SHALL estimate the value proposition: how proactive inspection scheduling and early deterioration detection could reduce costs compared to reactive maintenance.
4. THE document SHALL identify stakeholders (bridge engineers, maintenance planners, budget analysts) and describe how each would use the system.
5. THE document SHALL acknowledge barriers to adoption (data quality, institutional change, validation requirements) and propose mitigations.
