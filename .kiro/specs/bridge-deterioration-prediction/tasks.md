# Implementation Plan: Bridge Deterioration Prediction

## Overview

This plan implements a predictive bridge inspection maintenance system for Delaware NBI bridge data. It covers the full ML pipeline from data ingestion and cleaning, through feature engineering and multi-model training (regression, classification, survival analysis), to ensemble prediction, explainability, prioritization, scenario simulation, and an interactive Streamlit dashboard. The solution targets all 8 rubric categories including creativity (scenario simulator + geographic clusters), Delaware impact (adoption roadmap), and cloud platform documentation.

## Task Dependency Graph

```json
{
  "waves": [
    { "tasks": [1] },
    { "tasks": [2] },
    { "tasks": [3, 13] },
    { "tasks": [4, 5, 6] },
    { "tasks": [7] },
    { "tasks": [8, 9] },
    { "tasks": [10] },
    { "tasks": [11] },
    { "tasks": [12] }
  ]
}
```

- [x] 1. Project Setup & Repository Structure
  - [x] 1.1 Create directory structure: src/, src/models/, src/dashboard/, src/dashboard/pages/, src/dashboard/components/, tests/, tests/unit/, tests/property/, tests/integration/, notebooks/, configs/, docs/, outputs/, outputs/predictions/, outputs/reports/, outputs/artifacts/
  - [x] 1.2 Create pyproject.toml with all dependencies (lightgbm, xgboost, scikit-survival, shap, streamlit, pandas, numpy, scipy, scikit-learn, joblib, pyarrow, pyyaml, matplotlib, seaborn, plotly, hypothesis, pytest, pytest-cov, ruff, mypy, boto3)
  - [x] 1.3 Create Makefile with all commands (setup, data, features, train, predict, evaluate, dashboard, test, lint, docker-build, docker-run, deploy, all, clean)
  - [x] 1.4 Create Dockerfile for reproducible execution (python:3.10-slim, libgomp1, pip install -e .[dev])
  - [x] 1.5 Create .github/workflows/ci.yml for linting, type-checking, and testing
  - [x] 1.6 Create .env.example with AWS credential placeholders (AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, AWS_DEFAULT_REGION, S3_BUCKET)
  - [x] 1.7 Create configs/ YAML files (cleaning.yaml, features.yaml, model_regression.yaml, model_classification.yaml, prioritization.yaml)
  - [x] 1.8 Create .gitignore (ignore large data files, outputs, .env, __pycache__, .venv, *.joblib, *.parquet)
  - [x] 1.9 Initialize src/__init__.py and src/models/__init__.py with package docstrings

- [x] 2. Data Ingestion & Cleaning Pipeline
  - [x] 2.1 Implement DataCleaner.load_raw_data() — parse all 4 CSVs (bridge_inspection_history.csv, bridge_inventory.csv, bridge_training_labels.csv, bridge_test_observations.csv) with proper dtypes
  - [x] 2.2 Implement DataCleaner.join_inventory() — join inspection history with inventory on challenge_bridge_id; log unmatched records and join match rate
  - [x] 2.3 Implement DataCleaner.impute_missing() — median imputation for numeric columns (deck_condition, superstructure_condition, substructure_condition, culvert_condition, aadt, operating_rating, inventory_rating); log imputation counts per column
  - [x] 2.4 Implement DataCleaner.handle_culverts() — identify culvert-type structures (culvert_condition populated, deck/super/sub are NaN); set non-applicable component ratings appropriately; flag as is_culvert column
  - [x] 2.5 Implement DataCleaner.decode_categoricals() — map structure_type_main, maintenance_responsibility, owner, bridge_functional_class, bridge_material_type, bridge_structure_type, scour_critical codes to labels per data dictionary
  - [x] 2.6 Implement DataCleaner.validate_ratings() — flag/handle condition ratings outside valid 0-9 range; log count of invalid values
  - [x] 2.7 Implement DataCleaner.generate_quality_report() — missingness rates per column, join match rate, invalid rating counts, culvert proportion, total observations, total unique bridges
  - [x] 2.8 Implement DataCleaner.clean() — orchestrate full pipeline; save cleaned Parquet to outputs/artifacts/
  - [x] 2.9 Add CLI entry point: python -m src.data_cleaner --inspections bridge_track/bridge_inspection_history.csv --inventory bridge_track/bridge_inventory.csv --labels bridge_track/bridge_training_labels.csv --test bridge_track/bridge_test_observations.csv
  - [x] 2.10 Write unit tests for each method with known edge cases (empty DataFrame, all-NaN column, culvert-only bridge, invalid rating values)

- [x] 3. Feature Engineering
  - [x] 3.1 Implement FeatureEngine.compute_rate_of_change() — deck, superstructure, substructure, lowest_applicable_rating deltas per bridge sorted by inspection_sequence; first observation gets NaN/0 default
  - [x] 3.2 Implement FeatureEngine.compute_age_features() — bridge_age = snapshot_year - year_built; months_since_first_inspection as provided in data
  - [x] 3.3 Implement FeatureEngine.compute_structural_features() — operating_rating, inventory_rating, structural_evaluation encoding, load_ratio = operating_rating / inventory_rating (handle division by zero)
  - [x] 3.4 Implement FeatureEngine.compute_inspection_features() — inspection_sequence, months_since_previous_inspection, inspection_frequency_months encoding; default months_since_previous=24.0 for first observation
  - [x] 3.5 Implement FeatureEngine.compute_interaction_features() — condition_x_age, condition_x_traffic, age_x_structure_type, scour_x_age interaction terms
  - [x] 3.6 Implement FeatureEngine.compute_multi_component_indicator() — combined deterioration trend: average rate-of-change across all applicable component ratings for each bridge
  - [x] 3.7 Implement FeatureEngine.compute_scour_risk() — encode scour_critical as numeric risk factor (higher value = more vulnerable); only for bridges over waterways
  - [x] 3.8 Implement GeographicFeatureEngine.identify_clusters() — group bridges by county + functional_class into geographic clusters
  - [x] 3.9 Implement GeographicFeatureEngine.compute_cluster_stats() — cluster_mean_rating, cluster_deterioration_rate, cluster_poor_proportion per cluster
  - [x] 3.10 Implement GeographicFeatureEngine.flag_deterioration_clusters() — n_nearby_deteriorating count (bridges in same cluster that deteriorated)
  - [x] 3.11 Implement FeatureEngine.engineer() — orchestrate all feature computation; save engineered features to outputs/artifacts/features.parquet
  - [x] 3.12 Write unit tests for rate-of-change with known 3-inspection bridge (verify N-1 deltas computed correctly)
  - [x] 3.13 Write unit tests for edge cases (single inspection bridge, culvert-only bridge with no deck/super/sub, missing year_built, aadt=0)

- [x] 4. Rating Regression Model Training
  - [x] 4.1 Implement 70/30 train/validation split using GroupKFold by challenge_bridge_id — no bridge appears in both train and validation sets; ~718 train rows, ~307 validation rows
  - [x] 4.2 Implement RatingRegressionModel with LightGBM — train with early stopping on validation RMSE; ordinal-aware objective
  - [x] 4.3 Implement XGBoost regressor variant with same interface and early stopping
  - [x] 4.4 Implement quantile regression (10th, 90th percentile) for prediction intervals using LightGBM quantile objective
  - [x] 4.5 Evaluate: compute RMSE, MAE, R² on the 30% validation set; report per-condition-class performance
  - [x] 4.6 Implement prediction clipping to [0, 9] range with logging of clipped count
  - [x] 4.7 Verify no data leakage — ensure for any training observation at time t for bridge b, no features from bridge b at time > t are used
  - [x] 4.8 Save trained models as .joblib artifacts to outputs/artifacts/
  - [x] 4.9 Log hyperparameters, metrics, and feature importances to outputs/reports/training_report.json
  - [x] 4.10 Create notebook notebooks/03_modeling.ipynb showing training process, validation results, and feature importances

- [x] 5. Deterioration Classification Model Training
  - [x] 5.1 Implement DeteriorationClassifier with LightGBM — handle class imbalance with scale_pos_weight computed from training prevalence
  - [x] 5.2 Implement XGBoost classifier variant with same imbalance handling
  - [x] 5.3 Implement probability calibration (isotonic regression on the 30% validation set)
  - [x] 5.4 Evaluate: AUC-ROC, PR-AUC, F1-score on validation set; report confusion matrix
  - [x] 5.5 Document positive class prevalence in training data and justify decision threshold (default 0.5, or optimized via PR curve)
  - [x] 5.6 Save trained classifiers as .joblib to outputs/artifacts/
  - [x] 5.7 Verify calibrated probabilities are in [0, 1] for all validation and test observations
  - [x] 5.8 Add classification results to modeling notebook (ROC curve, PR curve, calibration plot)

- [x] 6. [optional] Survival Analysis Model
  - [x] 6.1 Define survival targets — time (in months) until condition class worsens (Good→Fair or Fair→Poor); event = 1 if worsened, 0 if censored (still in same class at last observation)
  - [x] 6.2 Implement SurvivalModel using scikit-survival RandomSurvivalForest
  - [x] 6.3 Train on bridges with sufficient history (>= 2 inspections); use same 70/30 GroupKFold split
  - [x] 6.4 Compute concordance index on validation set; target > 0.5 (better than random)
  - [x] 6.5 Implement predict_hazard() and predict_time_to_class_change() for all 875 test observations
  - [x] 6.6 Integrate survival_hazard_score as an additional feature for the ensemble risk score

- [x] 7. Ensemble & Test Predictions
  - [x] 7.1 Implement EnsembleRegressor — weighted average of LightGBM + XGBoost predictions (+ survival hazard if available)
  - [x] 7.2 Auto-compute weights from inverse validation RMSE (better model gets higher weight)
  - [x] 7.3 Implement classification ensemble — average calibrated probabilities from both classifiers
  - [x] 7.4 Generate predictions for all 875 test observations; handle the 164 unseen bridges (no prior labels) by relying on feature-based generalization
  - [x] 7.5 Compute ensemble prediction intervals (union of component quantile intervals)
  - [x] 7.6 Save predictions as outputs/predictions/bridge_predictions.csv with columns: inspection_observation_id, predicted_next_rating, deterioration_probability, prediction_interval_lower, prediction_interval_upper
  - [x] 7.7 Validate: all ratings in [0,9], all probabilities in [0,1], all 875 observation IDs present, no NaN predictions

- [x] 8. Model Explainability (SHAP)
  - [x] 8.1 Implement ModelExplainer using SHAP TreeExplainer for both LightGBM regression and classification models
  - [x] 8.2 Compute global feature importance (mean |SHAP|) for regression and classification models; save rankings
  - [x] 8.3 Implement batch SHAP explanation for all 875 test predictions
  - [x] 8.4 Implement get_top_features(observation, k=5) — top 5 contributors per prediction sorted by |SHAP| descending
  - [x] 8.5 Implement partial dependence plots for top 5 globally important features
  - [x] 8.6 Flag features with unexpected importance (e.g., inspection_observation_id, sequence-only features) for leakage review
  - [x] 8.7 Save SHAP values to outputs/artifacts/shap_values.parquet and importance rankings to outputs/reports/feature_importance.json
  - [x] 8.8 Create visualizations in notebooks/04_results_analysis.ipynb (SHAP summary plot, waterfall for example bridges, PDP plots)

- [x] 9. Prioritization & Scenario Simulator
  - [x] 9.1 Implement RiskScorer.compute_risk_score() using formula: 0.25*normalize(9-predicted_rating) + 0.30*deterioration_prob + 0.15*condition_severity + 0.10*normalize(log(aadt+1)) + 0.10*survival_hazard + 0.10*cluster_factor
  - [x] 9.2 Implement RiskScorer.assign_priority_tier() — Critical (>0.80), High (>0.60), Medium (>0.35), Low (<=0.35)
  - [x] 9.3 Implement RiskScorer.rank_bridges() — sort by risk descending; AADT as tiebreaker for equal scores
  - [x] 9.4 Implement RiskScorer.identify_priority_clusters() — group geographically-adjacent high-risk bridges by county for area-level recommendations
  - [x] 9.5 Implement ScenarioSimulator.simulate_deferred_inspection() — project rating trajectory for 1-5 inspection cycles (~24 months each) of deferral; enforce monotonicity (more deferral → equal or worse rating)
  - [x] 9.6 Implement ScenarioSimulator.compute_network_impact() — given a set of deferred bridges and N cycles, compute: total affected, bridges reaching Poor, average rating decrease, estimated cost multiplier
  - [x] 9.7 Export prioritized list as outputs/predictions/prioritized_bridges.csv with columns: challenge_bridge_id, predicted_next_rating, deterioration_probability, risk_score, priority_tier, top_contributing_factors, cluster_id
  - [x] 9.8 Write tests: verify risk scores in [0,1], tier monotonicity, AADT tiebreaker, scenario monotonicity (more cycles → worse rating)

- [x] 10. Streamlit Dashboard
  - [x] 10.1 Create dashboard app structure: src/dashboard/app.py with multi-page layout using st.navigation
  - [x] 10.2 Implement Network Overview page — tier distribution bar chart, bridge counts per tier, average predicted rating per tier, county-level summary
  - [x] 10.3 Implement Bridge Explorer page — select bridge by ID, show predicted next rating, deterioration probability, confidence interval, SHAP waterfall chart, condition class transition risk
  - [x] 10.4 Implement Historical Trends page — line chart of rating history per component + predicted next value + uncertainty band for selected bridge
  - [x] 10.5 Implement Scenario Simulator page — slider for cycles deferred (1-5), show projected rating trajectory chart, network impact summary if multiple bridges selected
  - [x] 10.6 Implement Geographic View page — clustered deterioration groups by county, highlight priority clusters, show cluster statistics
  - [x] 10.7 Implement filtering sidebar — county, functional_class, condition_class, priority_tier, AADT range sliders
  - [x] 10.8 Add disclaimer banner on every page: "Predictions are decision-support outputs. They do not declare bridges safe or unsafe. Human review required."
  - [x] 10.9 Add high-uncertainty visual flag (prediction interval > 2 rating points → amber warning indicator next to bridge)
  - [x] 10.10 Implement Narrative & Story page — walkthrough of problem context, approach, key findings, and actionable insights for non-technical audience and live demos
  - [x] 10.11 Add model limitations section accessible from sidebar — small dataset caveats, single-inspection bridge uncertainty, culvert vs bridge differences
  - [x] 10.12 Test dashboard loads without errors with all artifacts present in outputs/
  - [x] 10.13 Add make dashboard command to Makefile: streamlit run src/dashboard/app.py

- [x] 11. [optional] AWS Deployment & Cloud Documentation
  - [x] 11.1 Upload raw data and processed artifacts to S3 bucket with versioning
  - [x] 11.2 Create SageMaker training script compatible with SM environment (entry point, hyperparameters from env)
  - [x] 11.3 Configure ECR repository and push Docker image
  - [x] 11.4 Deploy Streamlit dashboard on AWS App Runner with auto-scaling
  - [x] 11.5 Configure HTTPS and basic access control
  - [x] 11.6 Set up CloudWatch monitoring for dashboard health and latency
  - [x] 11.7 Write docs/deployment.md — step-by-step deployment instructions
  - [x] 11.8 Write docs/cloud_learnings.md — which AWS services were used, why, configuration decisions, cost breakdown, what was learned, comparison to local execution, production recommendations
  - [x] 11.9 Test end-to-end: trigger training → artifacts to S3 → dashboard reads from S3

- [x] 12. Documentation & Final Submission
  - [x] 12.1 Write README.md — project overview, problem statement, setup instructions, usage guide, architecture diagram (mermaid), quick-start commands
  - [x] 12.2 Write docs/methodology.md — data cleaning decisions, feature engineering rationale, model selection reasoning, 70/30 split justification, hyperparameter choices, ensemble weighting logic
  - [x] 12.3 Write docs/limitations.md — model limitations, small dataset (1025 labels), single-inspection bridges (164 unseen), culvert vs bridge accuracy differences, conditions of unreliability, extreme age structures
  - [x] 12.4 Write docs/delaware_adoption.md — phased adoption roadmap (5 phases), stakeholder descriptions (bridge engineers, planners, budget analysts, district managers, executives), value proposition with cost estimates, barriers to adoption with mitigations
  - [x] 12.5 Document all external libraries, AI tools, and resources used in docs/tools_and_resources.md
  - [x] 12.6 Document assumptions about temporal ordering, data leakage prevention, GroupKFold split rationale, and no-withheld-data-usage rule
  - [x] 12.7 Create reproducibility instructions in README: make all runs entire pipeline from raw data to final outputs
  - [x] 12.8 Prepare final submission CSV (outputs/predictions/bridge_predictions.csv) with all 875 observation IDs, predicted_next_rating, deterioration_probability
  - [x] 12.9 Final review — verify all 11 challenge rules are satisfied; check predictions CSV has 875 rows; confirm disclaimer present in dashboard

- [x] 13. Property-Based & Unit Tests
  - [x] 13.1 Write Property 1 test: imputation preserves row count (Hypothesis, min 200 examples)
  - [x] 13.2 Write Property 2 test: categorical decode/encode round-trip for all coded fields
  - [x] 13.3 Write Property 3 test: rating predictions bounded [0, 9] after clipping
  - [x] 13.4 Write Property 4 test: rate-of-change produces N-1 valid values for N inspections per bridge
  - [x] 13.5 Write Property 5 test: first observation gets default months_since_previous_inspection = 24.0
  - [x] 13.6 Write Property 6 test: no future leakage — for training obs at time t, no features from same bridge at time > t
  - [x] 13.7 Write Property 7 test: prediction interval contains point estimate (lower <= prediction <= upper)
  - [x] 13.8 Write Property 8 test: classification probability in [0, 1] for all observations
  - [x] 13.9 Write Property 9 test: risk score in [0, 1] for all bridges
  - [x] 13.10 Write Property 10 test: AADT tiebreaker ordering (equal risk → higher AADT ranks first)
  - [x] 13.11 Write Property 11 test: priority tier monotonicity (higher risk → same or more severe tier)
  - [x] 13.12 Write Property 12 test: top-k features returns exactly k=5 features sorted by |SHAP| descending
  - [x] 13.13 Write Property 13 test: scenario simulator monotonicity (more cycles deferred → equal or lower predicted rating)
  - [x] 13.14 Write Property 14 test: culvert handling consistency (deck/super/sub condition not used as features for culvert-type structures)
  - [x] 13.15 Write integration test: full pipeline on complete dataset completes without error and produces 875-row prediction CSV
  - [x] 13.16 Ensure make test runs all tests (unit + property + integration) and reports coverage; target >80% line coverage on src/

## Notes

- Data split: 70% train (~718 rows) / 30% validation (~307 rows) using GroupKFold by challenge_bridge_id.
- Temporal split is pre-defined by the challenge: earlier inspection pairs are training, final observations are test.
- 711 bridges overlap between training and test (same bridge, different time points); 164 bridges appear only in test (truly unseen).
- Tasks 4, 5, and 6 can run in parallel once Task 3 is complete.
- Task 6 (Survival Analysis) and Task 11 (AWS Deployment) are optional — the system functions without them.
- Task 13 (Property-Based Tests) depends on Tasks 2 and 3 being complete since it tests data cleaning and feature engineering logic.
- The ensemble (Task 7) gracefully handles the absence of survival model outputs if Task 6 is skipped.
- All property-based tests use the Hypothesis framework with deadline=None to avoid flakiness.
- Small dataset (1,025 training labels, 875 test observations) means simpler models may outperform complex ones — avoid overfitting.
- NBI ratings are discrete integers 0-9; predictions are clipped and optionally rounded for submission.
- Final submission CSV must contain predictions for all 875 test observation IDs with no missing values.
- The Narrative & Story dashboard page (Task 10.10) is critical for the Demo & Visualization rubric category (10 pts).
- docs/delaware_adoption.md (Task 12.4) directly targets the Delaware Impact rubric category (15 pts).
- docs/cloud_learnings.md (Task 11.8) directly targets the Computing Platform rubric category (10 pts).
