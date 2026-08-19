# Requirements Document

## Introduction

This feature completes the Delaware DOT Predictive Asset Maintenance submission by widening it from a bridge-only prototype into a two-asset-class decision-support system, and by adding the cloud deployment and AI narrative layers that make it demonstrable and reviewable.

The work covers four areas.

First, it adds pavement as a first-class asset class alongside bridges. The `pavement_track/` data (135,234 HPMS pavement history observations, 7,836 labeled rows, 45,126 required test predictions) is currently unused by every module under `src/`. This feature specifies pavement ingestion and cleaning, longitudinal IRI feature engineering, a next-IRI regression model, a deterioration classifier for the `iri_increase_ge_10` outcome, pavement risk scoring and priority tiering, pavement contributing-factor explanations, and pavement dashboard views.

Second, it specifies the challenge submission outputs: identifier-keyed prediction files covering every `pavement_observation_id` in `pavement_track/pavement_test_observations.csv` and every `inspection_observation_id` in `bridge_track/bridge_test_observations.csv`, with row-count and identifier-coverage verification. Nothing in the repository currently produces the pavement half of this required deliverable.

Third, it specifies the decision-support story: an executive summary landing view readable by a non-technical audience, a cross-asset network comparison identifying where bridge and pavement deterioration co-locate, chart legibility and accessibility rules, a documented demo walkthrough path, an explicit statewide asset-health platform evolution pathway, and a planner-usable CSV export.

Fourth, it specifies the AWS layer: an Amazon Bedrock integration that converts numeric model outputs into plain-English narrative explanations for both asset classes, constrained by prompt instructions, a forbidden-claim validator, and a mandatory disclaimer; and a single reproducible Infrastructure as Code deployment of the Streamlit dashboard using the `default` AWS profile in `us-east-1`. The deployment target is a workshop participant role (`arn:aws:sts::700587405264:assumed-role/WSParticipantRole/Participant`) with constrained IAM, so permission denials are recorded and documented rather than worked around with a second hosting implementation.

All generated text is decision-support commentary for inspection prioritization only, in line with CHALLENGE_RULES.md rules 1, 2, 3, 5, 6, 7, 8, and 11.

The `bridge-deterioration-prediction` and `dashboard-deldot-revamp` specs are out of scope and remain unchanged. The existing bridge models, bridge prediction outputs, and existing bridge dashboard pages are retained as-is except where this document names a change.

## Scope Consolidation

This document is the single spec for the remaining submission work. Four capabilities that could each look like they warrant their own spec are all covered here, and adding a separate spec for any of them would fork the same work.

| Capability | Covered by |
| --- | --- |
| Pavement asset class built from scratch | Requirements 1 through 8 |
| Model validation metrics including R squared and percentage measures | Requirement 26, surfaced by Requirement 27 |
| Infrastructure as Code deployment of the dashboard frontend on AWS | Requirements 20 through 23 |
| Amazon Bedrock integration components | Requirements 13 through 17, scoped by Requirement 29 |
| Deployment and testing using the `default` AWS profile | Requirement 20 for preflight and deploy, Requirement 23 for the recorded live run, Requirement 24 for automated tests |

The pre-existing specs `bridge-deterioration-prediction` and `dashboard-deldot-revamp` remain unchanged and are not superseded. The bridge models, bridge predictions, and existing bridge dashboard pages they produced are inputs to this document.

Where a later request appears to call for a new spec covering any capability in the table above, the requirements named there are the place to extend.

## Challenge Deliverables Coverage

| Required deliverable | Covered by |
| --- | --- |
| Predictive models estimating future deterioration or condition for the provided bridge and pavement data | Requirements 3 and 4 for pavement, the existing bridge models, with Requirement 26 supplying accuracy evidence |
| A maintenance-prioritization approach translating model outputs into actionable asset priorities | Requirement 5 for pavement, the existing bridge prioritization, with Requirements 19.6 through 19.8 for planner handoff |
| A decision-support dashboard communicating asset condition, predicted risk or future condition, confidence or uncertainty, and key contributing factors | Requirements 8, 10, 11, 12, 17, 27 |
| A brief explanation of how the prototype could evolve into a broader statewide asset-health platform | Requirement 19 |
| Submission of the required prediction outputs using the observation identifiers supplied in the evaluation files | Requirement 7 |
| The model and code necessary to reproduce the predictions and the dashboard | Requirement 9 |

The challenge states that predictions support human inspection and maintenance planning and are not engineering safety determinations, structural-failure certifications, or automated maintenance decisions. Requirements 15, 18, and 29 enforce this.

The challenge requires documentation of assumptions, data preparation, feature engineering, external resources, model evaluation, limitations, and the reasoning behind the maintenance-prioritization approach. Requirements 18, 19, 23, and 26 satisfy this.

## Judging Rubric Coverage

| # | Category | Plain meaning | Points |
| --- | --- | --- | --- |
| 1 | Problem Understanding | Understand the problem well enough to explain it clearly to a non-technical person | 10 |
| 2 | Creativity & Originality | Solution is interesting, innovative, or different from obvious approaches | 15 |
| 3 | Technical Depth & Execution | Built something technically challenging, it works, results are meaningful | 15 |
| 4 | Impact & Adoption in Delaware | Could genuinely help Delaware residents and state agencies, with a realistic adoption path | 15 |
| 5 | Responsible AI & Data | Used AI and data responsibly, understood limitations, privacy, and bias, avoided blindly trusting AI | 10 |
| 6 | Demo, Visualization & Story | Can clearly demonstrate the solution and explain results; charts and dashboard are easy to understand | 10 |
| 7 | Computing Platform & Learning | Used computing resources effectively and learned from them | 10 |
| 8 | Repository & Software Practices | Repository is organized, reproducible, and professional; someone else can understand and run it | 15 |
| Total | | | 100 |

| Rubric category | Points | Requirements serving it |
| --- | --- | --- |
| 1. Problem Understanding | 10 | Requirements 10, 12, 26.15, 27.9 |
| 2. Creativity & Originality | 15 | Requirements 11, 14, 17.4 through 17.6, plus the retained scenario simulator and survival analysis reachable via Requirement 12.2 |
| 3. Technical Depth & Execution | 15 | Requirements 2, 3, 4, 6, 26, 28 |
| 4. Impact & Adoption in Delaware | 15 | Requirements 5, 19 |
| 5. Responsible AI & Data | 10 | Requirements 15, 18, 29 |
| 6. Demo, Visualization & Story | 10 | Requirements 8, 10, 11, 12, 27 |
| 7. Computing Platform & Learning | 10 | Requirements 20, 21, 22, 23, 28 |
| 8. Repository & Software Practices | 15 | Requirements 9, 24 |

Categories 2, 3, 4, and 8 together carry 60 of the 100 points, and every requirement serving them other than Requirement 28 is tiered P0 or P1.

Category 7 is worth 10 points and one successful deployment satisfies it, which is why the deployment requirements specify a single hosting path rather than a fallback implementation.

## Time-Constrained Build Guidance

- P0 alone yields a complete, defensible submission covering both required asset classes with accuracy evidence.
- P1 is what makes the submission competitive on the rubric categories carrying the most points.
- P2 is droppable in full without affecting any challenge deliverable.

Recommended build order.

P0 sequence:

1. Pavement loading, column selection, and features (Requirements 1, 2).
2. The two pavement models (Requirements 3, 4).
3. Split validation (Requirement 6).
4. Pavement prioritization (Requirement 5).
5. Model validation metrics (Requirement 26).
6. Submission outputs (Requirement 7).
7. Dashboard pavement coverage (Requirement 8).
8. Reproducible pipeline and repository organization (Requirement 9).

P1 sequence:

9. Model validation view (Requirement 27).
10. Executive summary (Requirement 10).
11. Bedrock narrative components (Requirements 13 through 17).
12. Responsible AI documentation (Requirements 18, 29).
13. Cross-asset comparison (Requirement 11).
14. Demo path (Requirement 12).
15. Platform evolution (Requirement 19).
16. Deployment (Requirements 20 through 23).
17. Tests (Requirement 24).

Requirement 7 is the single requirement whose omission makes the submission incomplete rather than merely weaker, because the challenge requires identifier-keyed prediction outputs for both asset classes and nothing in the repository currently produces the pavement half.

## Build Priority

Every requirement carries exactly one tier marker in its heading.

- **[P0] — submission-critical. Requirements 1 through 9 and Requirement 26.** Pavement loading and column selection, pavement features, pavement regression, pavement classification, pavement prioritization and explanations, leakage-free splitting, challenge submission outputs, dashboard pavement coverage, reproducible pipeline, model validation metrics and reporting. Without these the submission is missing a required deliverable or lacks the evidence that its predictions are any good.
- **[P1] — high rubric value. Requirements 10 through 24, Requirement 27, and Requirement 29.** Executive summary, cross-asset comparison, demo path and chart legibility, Bedrock narratives and their safety validation, responsible-AI documentation, platform evolution and planner export, cloud deployment, least-privilege IAM, deployment configuration, teardown and documentation, automated testing, the model validation dashboard view, and the foundation-model scope disclosure with numeric precedence.
- **[P2] — polish, droppable without regret. Requirement 25 and Requirement 28.** Token metric publication to CloudWatch, batch narrative generation, monitoring alarms, cache refinements beyond a simple in-process cache, and SageMaker Automatic Model Tuning.

P2 is droppable. A missing CloudWatch alarm costs nothing with the judges; missing pavement predictions cost a required deliverable. Requirement 28 is tiered P2 because hyperparameter tuning is an accuracy optimization: every model named in Requirements 3, 4, and 26 produces valid predictions with its configured default hyperparameters and with no Tuning_Job run.

## Glossary

### Pavement terms

- **IRI**: The International Roughness Index value recorded in the `iri` column of the pavement history data. A higher IRI value indicates worse pavement condition.
- **IRI_Class**: The pavement condition class derived from IRI using the thresholds declared in `pavement_dashboard_schema.json`: `Good` below 95, `Fair` from 95 through 170 inclusive, `Poor` above 170.
- **Pavement_Segment**: A physical pavement segment identified by `challenge_segment_id`, holding one or more Pavement_Observations ordered by `measurement_sequence`.
- **Pavement_Observation**: A single row of pavement measurement data identified by `pavement_observation_id`.
- **Pavement_History**: The source file `pavement_track/hpms_pavement_history_2021_2024.csv`, holding 135,234 Pavement_Observations across 27 columns.
- **Pavement_Labels**: The source file `pavement_track/pavement_training_labels.csv`, holding 7,836 labeled rows with the columns `pavement_observation_id`, `next_iri`, `next_iri_class`, `iri_change`, `iri_increase_ge_10`, `iri_class_worsened`, and `months_to_next_measurement`.
- **Pavement_Test_Observations**: The source file `pavement_track/pavement_test_observations.csv`, holding 45,126 rows whose `required_prediction` value is `next IRI and/or probability of IRI increase >= 10`.
- **Pavement_Schema**: The file `pavement_dashboard_schema.json`, declaring the dashboard field groupings `identifiers`, `current_condition`, `asset_context`, `prediction_fields`, and `data_quality`, and the `iri_thresholds` values.
- **Pavement_Diagnostics**: The file `pavement_dashboard_diagnostics.csv`, holding one row per pavement column with a `dashboard_decision` value of `KEEP` or `DROP` and a `role` value.
- **Bridge_Diagnostics**: The files `bridge_dashboard_schema.json` and `bridge_dashboard_diagnostics.csv`, holding the equivalent schema groupings, `logreg_features` and `tree_features` lists, and 85 bridge column profiles.
- **Pavement_Loader**: The component (`src/pavement/data_loader.py`) that reads Pavement_History, Pavement_Labels, and Pavement_Test_Observations, joins Pavement_Labels to Pavement_History, applies the Pavement_Diagnostics retention decisions, and verifies the loaded row and label counts as defined in Requirement 1.
- **Pavement_Feature_Engine**: The component (`src/pavement/feature_engine.py`) that derives pavement modeling features, including longitudinal trend features per Pavement_Segment.
- **IRI_Regressor**: The pavement model that predicts `next_iri` as a continuous value.
- **IRI_Classifier**: The pavement model that predicts the probability that `iri_increase_ge_10` is true.
- **Pavement_Prioritizer**: The component that converts IRI_Regressor and IRI_Classifier outputs into a pavement risk score, a priority tier, and a ranked segment list.
- **Pavement_Explainer**: The component that computes per-prediction contributing factors for pavement predictions.

### Cross-asset and submission terms

- **Asset_Class**: The value `bridge` or `pavement`, identifying which asset class a record, model, view, or narrative concerns.
- **Split_Builder**: The component that partitions observations into training and evaluation sets for both Asset_Classes.
- **Submission_Builder**: The component (`src/submission/build.py`) that writes the identifier-keyed challenge prediction files under `outputs/submission/`.
- **Submission_Output**: A challenge prediction file keyed by the observation identifiers supplied in the evaluation files, being `outputs/submission/pavement_predictions.csv` keyed by `pavement_observation_id` and `outputs/submission/bridge_predictions.csv` keyed by `inspection_observation_id`.
- **Executive_Summary_View**: The Dashboard landing view that states the system purpose, per-tier asset counts across both Asset_Classes, and the single most actionable finding in plain language.
- **Cross_Asset_View**: The Dashboard view comparing bridge and pavement deterioration statewide and identifying co-located deterioration.
- **Demo_Path**: The ordered sequence of Dashboard views documented in `docs/demo_walkthrough.md`.
- **Scenario_Simulator**: The existing Dashboard page implemented in `src/dashboard/pages/scenario_simulator.py`.
- **Pipeline_Command**: The single documented command that reproduces the full pipeline for both Asset_Classes end to end.

### Model validation terms

- **Model_Validator**: The component (`src/models/validation_metrics.py`) that computes the validation metrics defined in Requirement 26 for both Asset_Classes and writes the Metrics_Report.
- **Metrics_Report**: The machine-readable validation metrics file written per Asset_Class by the Model_Validator, being `outputs/reports/model_validation_bridge.json` and `outputs/reports/model_validation_pavement.json`.
- **R_Squared**: The coefficient of determination of a regression model on the held-out evaluation partition, computed as 1 minus the ratio of the residual sum of squares to the total sum of squares, expressed as a decimal value and as a percentage of variance explained.
- **Adjusted_R_Squared**: The coefficient of determination adjusted for the model feature count and the evaluation row count, computed as 1 minus the quantity 1 minus R_Squared multiplied by the ratio of the evaluation row count minus 1 to the evaluation row count minus the feature count minus 1.
- **MAPE**: The mean absolute percentage error over the evaluation observations whose true value is at or above the MAPE_Floor.
- **MAPE_Floor**: The configured minimum true value at which an observation is included in the MAPE computation, declared per Asset_Class in `configs/prioritization.yaml` under the key `validation.mape_floor`.
- **Within_Tolerance_Percentage**: The percentage of evaluation predictions whose absolute error is at most the configured tolerance for the Asset_Class, being 1.0 NBI rating point for `bridge` and the value of the key `validation.iri_tolerance` in `configs/prioritization.yaml` for `pavement`.
- **Interval_Coverage**: The percentage of evaluation observations whose actual value falls inside the inclusive bounds of the prediction interval produced for that observation, reported alongside the stated nominal coverage level of that interval.
- **Majority_Class_Baseline**: The classification baseline that predicts the more frequent training-partition class for every observation.
- **Persistence_Baseline**: The baseline that predicts the next condition value equal to the current condition value, being `current_iri` for `pavement` as defined in Requirement 3.4 and the current lowest applicable rating for `bridge`.
- **Baseline_Lift_Percentage**: The percentage improvement of a model objective metric over the same metric computed for a named baseline, expressed relative to that baseline value.
- **Metric_Unavailable_Reason**: The recorded text explanation accompanying a metric that the Model_Validator reports as unavailable.
- **Model_Validation_View**: The Dashboard view defined in Requirement 27 that renders the Metrics_Report contents for both Asset_Classes.

### Tuning terms

- **Model_Tuner**: The optional component (`src/models/tuning.py`) that runs Amazon SageMaker Automatic Model Tuning for the models named in Requirement 28.
- **Tuning_Job**: A single Amazon SageMaker Automatic Model Tuning job launched by the Model_Tuner for one model, searching the configured hyperparameter ranges against one objective metric.
- **Tuning_Config**: The configuration block in `configs/tuning.yaml` holding the enable flag, the hyperparameter search ranges per model, the maximum Tuning_Job count, the maximum parallel training job count, the objective metric name per model, and the SageMaker execution role ARN.
- **Tuned_Hyperparameters**: The hyperparameter values reported by the best training job of a Tuning_Job, persisted to configuration as defined in Requirement 28.
- **Objective_Metric**: The single metric a Tuning_Job optimizes, being the configured regression evaluation metric for a regressor and PR-AUC for a classifier.

### Bedrock terms

- **Narrative_Generator**: The Python component (`src/bedrock/narrative.py`) that builds a prompt from a Prediction_Context, invokes Bedrock, validates the response, and returns a Narrative_Result.
- **Narrative_Result**: The structured return value of the Narrative_Generator containing narrative text, a status value drawn from `ok`, `rejected_unsafe`, `rejected_no_uncertainty`, `unavailable`, `budget_exhausted`, and `insufficient_input`, the model identifier used, token counts, the measured narrative word count, the prompt version identifier, and a source indicator drawn from `bedrock`, `cache`, and `fallback`.
- **Bedrock_Client**: The boto3 `bedrock-runtime` client wrapper (`src/bedrock/client.py`) that performs model invocation, applies timeouts, and applies retry with exponential backoff.
- **Primary_Model**: The Bedrock foundation model identifier resolved from the Bedrock_Config as the default inference model, drawn from the Permitted_Model_Set, defaulting to `anthropic.claude-haiku-4-5-20251001-v1:0` on cost and latency grounds.
- **Fallback_Model**: The Bedrock foundation model identifier resolved from the Bedrock_Config and used when the Primary_Model is unavailable, drawn from the Permitted_Model_Set, defaulting to `anthropic.claude-3-haiku-20240307-v1:0`.
- **Permitted_Model_Set**: The set of Bedrock foundation model identifiers verified available to the Deploy_Profile in `us-east-1` and therefore permitted as a Primary_Model or Fallback_Model value, being `anthropic.claude-haiku-4-5-20251001-v1:0`, `anthropic.claude-3-haiku-20240307-v1:0`, `anthropic.claude-opus-5`, `anthropic.claude-sonnet-5`, `anthropic.claude-opus-4-8`, `anthropic.claude-opus-4-7`, `anthropic.claude-opus-4-6-v1`, `anthropic.claude-sonnet-4-6`, `amazon.nova-premier-v1:0`, `amazon.nova-pro-v1:0`, and `amazon.nova-2-lite-v1:0`. Every member generates narrative text only, as stated in Requirement 29.
- **Numeric_Precedence**: The rule that where a generated narrative and a numeric model prediction disagree, the numeric prediction produced by the trained model is authoritative, as required by Requirement 29.
- **Inference_Profile**: The Bedrock inference profile identifier optionally named in the Bedrock_Config, used for a single further invocation attempt when Bedrock reports that the requested model identifier must be invoked through an inference profile.
- **Prediction_Context**: The input record passed to the Narrative_Generator, containing the Asset_Class, the asset identifier, the current condition value, the predicted next condition value, the deterioration probability, the prediction interval lower and upper bounds, the risk score, the priority tier, and the ranked list of top contributing factors with contribution values.
- **Feature_Label_Map**: The configured mapping from raw model feature names, such as `deck_super_gap`, `aadt_log_x_age`, and `iri_change_per_month`, to human-readable labels used in prompt and display text. Its file location is defined by a Bedrock_Config value rather than fixed in source.
- **Forbidden_Claim**: A phrase or assertion in generated text that states or implies an asset is safe or unsafe, asserts structural failure or collapse as an outcome, or directs that maintenance be scheduled or performed.
- **Output_Validator**: The component (`src/bedrock/validator.py`) that scans generated text for Forbidden_Claims and confirms the presence of required uncertainty language and the Disclaimer.
- **Disclaimer**: The fixed text block appended to every displayed narrative stating that the narrative is a model-derived decision-support aid for inspection prioritization and is not an engineering safety determination.
- **Narrative_Cache**: The two-tier cache consisting of a Streamlit `@st.cache_data` in-process layer and a JSON file layer under `outputs/narratives/`, keyed by a content hash of the Prediction_Context plus model identifier plus prompt version.
- **Fallback_Narrative**: Deterministic, template-generated explanation text produced from the Prediction_Context without invoking Bedrock.
- **Network_Briefing**: The Bedrock-generated executive briefing summarizing the current prediction run across both Asset_Classes.
- **Token_Budget**: The configured maximum cumulative output tokens permitted per dashboard session and the configured maximum output tokens permitted per single invocation.
- **Narrative_Panel**: The Dashboard UI element that renders a Narrative_Result together with the Disclaimer and a source indicator.
- **Bedrock_Config**: The configuration block in `configs/bedrock.yaml` holding model identifiers, region, token limits, timeout values, retry counts, cache settings, the Metric_Namespace, the Feature_Label_Map location, and the enable flag.

### Deployment terms

- **IaC_Stack**: The declarative infrastructure definition, authored in AWS CDK (TypeScript), that provisions the AWS resources for the dashboard deployment. Stored under `infra/`.
- **IaC_CLI**: The AWS CDK command-line tool used to synthesize, diff, and deploy the IaC_Stack.
- **Synth_Output**: The CloudFormation template produced by IaC_CLI synthesis from the IaC_Stack, written to `infra/cdk.out/`.
- **Deploy_Profile**: The named AWS credential profile `default`, resolving to account `700587405264` in region `us-east-1`.
- **Deploy_Config**: The configuration block in `configs/deploy.yaml` holding the non-Bedrock deployment values, being the Artifact_Bucket_Mode, the artifact bucket name, the optional alarm notification topic ARN, and the resource tag values.
- **Image_Repository**: The Amazon ECR repository provisioned by the IaC_Stack that stores the dashboard container image.
- **Hosting_Service**: The AWS App Runner service provisioned by the IaC_Stack that runs the dashboard container image on port 8501.
- **Local_Run_Path**: The documented procedure for running the Dashboard from the repository or from the built container image on a local machine, used when Hosting_Service creation is denied for the Deploy_Profile.
- **Artifact_Bucket**: The Amazon S3 bucket holding model artifacts, predictions, submission outputs, and reports consumed by the Dashboard at runtime.
- **Artifact_Bucket_Mode**: The Deploy_Config value selecting how the Artifact_Bucket is managed, with the permitted values `create`, meaning the IaC_Stack creates and configures the bucket, and `reference`, meaning the IaC_Stack references an existing bucket by name and sets none of its configuration properties. The value `reference` applies when the configuration value is absent.
- **Instance_Role**: The IAM role assumed by the Hosting_Service container at runtime, granting scoped access to the Artifact_Bucket and to Bedrock model invocation.
- **Access_Role**: The IAM role that allows the Hosting_Service to pull images from the Image_Repository.
- **Metric_Namespace**: The single dedicated CloudWatch metric namespace, named in the Bedrock_Config, under which the Narrative_Generator publishes its token, invocation, cache hit, and failure metrics, and which scopes the Instance_Role `cloudwatch:PutMetricData` grant.
- **Preflight_Checker**: The component that verifies identity, region, required tooling, and Bedrock model access before an IaC deployment is attempted.

### Shared terms

- **Dashboard**: The Streamlit application entry point `src/dashboard/app.py` and its registered pages.
- **Bridge_Explorer_Page**: The existing Dashboard page implemented in `src/dashboard/pages/bridge_explorer.py`.
- **Maintenance_Priority_Page**: The existing Dashboard page implemented in `src/dashboard/pages/priority_dashboard.py`.
- **Model_Confidence_Page**: The existing Dashboard page implemented in `src/dashboard/pages/model_confidence.py`.
- **About_Methodology_Page**: The existing Dashboard page implemented in `src/dashboard/pages/about_methodology.py`.
- **Repository**: The `Predictive_Asset_Maintenance` Git repository, including its source, configuration, test, documentation, and CI workflow files.
- **Makefile**: The task runner definition at the repository root.

## Requirements

### Requirement 1: Pavement Data Loading and Column Selection [P0]

**User Story:** As a data engineer, I want pavement history and labels loaded into one governed table holding only the retained columns, so that pavement modeling starts from a curated basis without build time spent on cleaning that the source data does not need. Direct measurement of the three pavement source files found 0 duplicate `pavement_observation_id` values across 135,234 history rows, 0 label identifiers and 0 test identifiers absent from Pavement_History, 0 identifiers shared between Pavement_Labels and Pavement_Test_Observations, and 0 null `iri` values, so deduplication, a per-column missing-fraction cleaning report, and orphan-identifier repair are unnecessary and are replaced by the single verification in criterion 8.

#### Acceptance Criteria

1. THE Pavement_Loader SHALL read Pavement_History, Pavement_Labels, and Pavement_Test_Observations, and SHALL load all 135,234 Pavement_History rows and all 27 Pavement_History columns before applying any column selection step.
2. THE Pavement_Loader SHALL join Pavement_History to Pavement_Labels on `pavement_observation_id` using a left join that retains every Pavement_History row and marks each row with no matching label as unlabeled, because associating pavement features with their prediction targets requires that join.
3. THE Pavement_Loader SHALL read the column retention decision for each pavement column from Pavement_Diagnostics, SHALL retain every column whose `dashboard_decision` value is `KEEP`, SHALL exclude every column whose `dashboard_decision` value is `DROP` from modeling inputs and Dashboard inputs, and SHALL derive retention decisions from that file rather than recomputing them.
4. WHEN the Pavement_Loader retains a column, THE Pavement_Loader SHALL record the `role` value that Pavement_Diagnostics assigns to that column alongside the retained column name.
5. THE Pavement_Loader SHALL read the `iri_value_type` column with an explicit string dtype, because that column holds mixed value types in Pavement_History.
6. THE Pavement_Loader SHALL retain the `iri_date_is_fallback` column in the loaded table, so that Requirement 8.6 displays it and Requirement 18.3 names it as a human-review condition.
7. WHEN loading completes, THE Pavement_Loader SHALL write the loaded table to `outputs/artifacts/pavement_clean.parquet`.
8. WHEN loading completes, THE Pavement_Loader SHALL verify that the loaded table holds 135,234 rows, that every `pavement_observation_id` value occurs exactly once, and that 7,836 rows carry a `next_iri` label, and IF any of those three measured values differs from the value stated in this criterion, THEN THE Pavement_Loader SHALL report the measured value together with the expected value and SHALL exit with a non-zero status.

### Requirement 2: Pavement Feature Engineering and Condition Classification [P0]

**User Story:** As a modeler, I want longitudinal pavement features and condition classes, so that the pavement models can learn from measurement history rather than from a single snapshot.

#### Acceptance Criteria

1. THE Pavement_Feature_Engine SHALL derive `current_iri` for every Pavement_Observation from the `iri` value recorded on that observation.
2. THE Pavement_Feature_Engine SHALL assign each Pavement_Observation an IRI_Class value of `Good` when `current_iri` is below 95, `Fair` when `current_iri` is from 95 through 170 inclusive, and `Poor` when `current_iri` is above 170, using the `iri_thresholds` values declared in Pavement_Schema, and SHALL expose that value as `current_condition`.
3. THE Pavement_Feature_Engine SHALL derive `distance_to_poor` as 170 minus `current_iri`, and SHALL set `near_poor` to true when `distance_to_poor` is greater than 0 and at most 15.
4. THE Pavement_Feature_Engine SHALL set `iri_extreme_flag` to true for every Pavement_Observation whose `current_iri` falls outside the inclusive range 0 to 400, and SHALL retain those observations with the flag set.
5. THE Pavement_Feature_Engine SHALL order Pavement_Observations by `challenge_segment_id` ascending then `measurement_sequence` ascending, and SHALL derive longitudinal trend features within each `challenge_segment_id` across ascending `measurement_sequence` values from that ordering, covering at minimum the IRI change since the previous measurement, the IRI change per month computed using `months_since_previous_measurement`, the mean IRI change per month across the observed segment history, and the count of prior measurements for the segment.
6. WHERE a Pavement_Observation is the first measurement of its Pavement_Segment, THE Pavement_Feature_Engine SHALL set each trend feature to an explicit missing value and SHALL set the prior-measurement count to 0.
7. THE Pavement_Feature_Engine SHALL derive distress features from `cracking_percent`, `rutting`, and `faulting`, and SHALL accompany each with a presence indicator that distinguishes a recorded value of zero from a missing measurement.
8. THE Pavement_Feature_Engine SHALL derive context features from `source_year`, `surface_type`, `functional_system`, `maintenance_operations`, `aadt`, `aadt_single_unit`, and `aadt_combination`, encoding each categorical value as an explicit category that includes a distinct category for missing values.
9. THE Repository SHALL document, in `docs/limitations.md` and in the About_Methodology_Page, that IRI is inverted relative to NBI condition ratings, stating that a higher IRI value indicates worse pavement condition while a higher NBI rating indicates better bridge condition.
10. WHERE a component computes a condition direction, a deterioration direction, or a worsening comparison, THE component SHALL apply the Asset_Class-specific direction defined in criterion 9 and SHALL record the applied Asset_Class in its output metadata.
11. WHEN feature engineering completes, THE Pavement_Feature_Engine SHALL write the engineered feature table to `outputs/artifacts/pavement_features.parquet` and SHALL write the feature name list with data types to `outputs/reports/pavement_feature_manifest.json`.

### Requirement 3: Pavement Next-IRI Regression [P0]

**User Story:** As a DelDOT pavement manager, I want an estimate of each segment's next measured roughness, so that I can see which segments are trending toward poor condition.

#### Acceptance Criteria

1. THE IRI_Regressor SHALL train on the Pavement_Observations that carry a `next_iri` label, being 7,836 of the 135,234 Pavement_Observations.
2. WHEN inference is requested for a Pavement_Observation, THE IRI_Regressor SHALL predict `next_iri` as a continuous non-negative value.
3. THE IRI_Regressor SHALL be evaluated on the held-out partition defined by Requirement 6 and SHALL report RMSE and MAE for that partition.
4. THE IRI_Regressor SHALL be compared against a persistence baseline that predicts `next_iri` equal to `current_iri`, and the evaluation report SHALL state RMSE and MAE for both the model and that baseline.
5. THE IRI_Regressor SHALL produce a prediction interval for every predicted `next_iri`, expressed as a lower bound and an upper bound where the lower bound is not greater than the upper bound, and SHALL state the interval coverage level and the method used to produce it.
6. THE IRI_Regressor SHALL resolve inference features for each identifier by joining that identifier to the engineered pavement feature table, and SHALL produce a prediction for every `pavement_observation_id` supplied for inference.
7. WHEN training completes, THE IRI_Regressor SHALL write `outputs/reports/pavement_regression_metrics.json` containing RMSE, MAE, the baseline metric values, the training row count, the evaluation row count, the feature count, and the random seed used.
8. THE IRI_Regressor SHALL persist the fitted model together with its preprocessing steps under `outputs/artifacts/`, and SHALL record with it the ordered feature list and the versions of the libraries used to fit it.
9. IF fewer than 500 labeled rows are available for training, THEN THE IRI_Regressor SHALL report the available labeled row count as insufficient for training and SHALL mark every metric it emits as provisional.
10. THE IRI_Regressor SHALL record in `outputs/reports/pavement_regression_metrics.json` the measured `iri` range of Pavement_History, being a minimum of 24.0 and a maximum of 2977.0 against a typical value near 100, together with the measured count of 2,893 Pavement_Observations whose `iri` value exceeds 400, because those extreme values dominate a squared-error objective.
11. THE IRI_Regressor SHALL apply one documented treatment for the extreme `iri` values named in criterion 10, drawn from a robust regression objective, a monotone target transformation, winsorization at a configured bound, and exclusion from training with the excluded observation count reported, and SHALL name the applied treatment and its configured parameter values in `outputs/reports/pavement_regression_metrics.json`.
12. THE IRI_Regressor SHALL report RMSE and MAE over all evaluation observations and, as a separate labeled pair of values, RMSE and MAE over the evaluation observations whose `iri_extreme_flag` value is false, and SHALL report the observation count behind each pair, so that the contribution of the extreme values to the headline metric is visible.

### Requirement 4: Pavement Deterioration Classification [P0]

**User Story:** As a DelDOT pavement manager, I want the probability that a segment's roughness worsens materially, so that I can rank segments by deterioration likelihood rather than by current condition alone.

#### Acceptance Criteria

1. WHEN inference is requested for a Pavement_Observation, THE IRI_Classifier SHALL predict the probability that `iri_increase_ge_10` is true as a value from 0.0 to 1.0 inclusive.
2. THE IRI_Classifier SHALL report AUC-ROC, PR-AUC, and F1 at a stated decision threshold as its headline evaluation metrics on the held-out partition defined by Requirement 6, and SHALL treat PR-AUC as the primary threshold-free metric, because AUC-ROC reads optimistically at the measured positive-class prevalence of 0.0337.
3. WHERE the IRI_Classifier report displays accuracy, THE report SHALL label accuracy as insufficient on its own for an imbalanced outcome and SHALL display it adjacent to the AUC-ROC, PR-AUC, and F1 values.
4. THE IRI_Classifier report SHALL state the positive-class prevalence of `iri_increase_ge_10` in the training partition and in the evaluation partition, SHALL state the positive observation count and the negative observation count in each of those partitions alongside the prevalence, and SHALL state the measured whole-label prevalence of 3.37 percent, being 264 positive observations of the 7,836 labeled Pavement_Observations, as the operating condition of this requirement.
5. THE IRI_Classifier SHALL select its decision threshold from the evaluation partition using a documented criterion suited to a severely imbalanced outcome, such as the threshold maximizing F1 or the threshold at a stated minimum recall, SHALL record the selected threshold value and the criterion applied in its metrics output, and SHALL treat 0.5 as a permitted threshold value only where that documented criterion selects it.
6. THE IRI_Classifier SHALL apply one documented class-imbalance treatment, drawn from class weighting, positive-class oversampling, negative-class undersampling, and a scaled positive-class objective weight, and SHALL record the applied treatment with its configured parameter values in its metrics output, because the measured positive-class prevalence of 0.0337 stated in criterion 4 leaves an untreated classifier able to score well while predicting the negative class for every observation.
7. THE IRI_Classifier SHALL produce a calibration summary comparing predicted probability deciles against observed positive rates on the evaluation partition.
8. WHERE the `iri_class_worsened` label is present, THE IRI_Classifier SHALL fit a secondary classifier for that label and SHALL report AUC-ROC, PR-AUC, and F1 for it.
9. WHEN training completes, THE IRI_Classifier SHALL write `outputs/reports/pavement_classification_metrics.json` containing AUC-ROC, PR-AUC, F1, the selected threshold with the criterion that selected it, the applied class-imbalance treatment, the prevalence values with the positive and negative counts per partition, the calibration summary, the cross-validated metric values required by criterion 12, the training and evaluation row counts, and the random seed used.
10. IF a Pavement_Observation supplied for inference has missing values for features the fitted model requires, THEN THE IRI_Classifier SHALL apply the documented imputation strategy, SHALL return a probability, and SHALL set a low-confidence flag on that prediction.
11. WHERE an evaluation partition holds fewer than 30 positive observations, THE IRI_Classifier SHALL label every classification metric reported for that partition as low-confidence using the same convention Requirement 18.7 establishes for sparse groups, and SHALL report the positive observation count of that partition alongside each labeled metric.
12. THE IRI_Classifier SHALL report AUC-ROC, PR-AUC, and F1 as cross-validated values from stratified k-fold evaluation or from repeated stratified evaluation over the labeled Pavement_Observations, SHALL report the fold count or repeat count, the mean, and the standard deviation of each metric, and SHALL present each metric with that spread rather than as a single point estimate, because 264 positive observations leave a single split's metric unstable.

### Requirement 5: Pavement Prioritization and Contributing Factors [P0]

**User Story:** As a DelDOT planner, I want an actionable ranked list of pavement segments with reasons attached, so that model output becomes a work list I can act on.

#### Acceptance Criteria

1. THE Pavement_Prioritizer SHALL compute a risk score from 0.0 to 100.0 for every scored Pavement_Observation, combining the predicted `next_iri`, the predicted probability that `iri_increase_ge_10` is true, the current IRI_Class, and a traffic exposure term derived from `aadt`, using weights declared in `configs/prioritization.yaml`.
2. THE Pavement_Prioritizer SHALL assign each scored Pavement_Observation a priority tier drawn from the same configured tier vocabulary the bridge track uses, and SHALL state the score boundary of each tier.
3. THE Pavement_Prioritizer SHALL rank scored Pavement_Observations by descending risk score using a documented deterministic tie-break, such that repeated runs over identical inputs produce an identical ordering.
4. WHEN prioritization completes, THE Pavement_Prioritizer SHALL write `outputs/predictions/prioritized_pavement.csv` containing, for each scored observation, `pavement_observation_id`, `challenge_segment_id`, the risk score, the priority tier, `current_iri`, `current_condition`, `distance_to_poor`, the predicted `next_iri` with its interval bounds, the predicted deterioration probability, and the ranked top contributing factors.
5. WHEN a pavement prediction is explained, THE Pavement_Explainer SHALL compute SHAP contribution values for that prediction and SHALL emit the 5 factors of greatest absolute contribution with their signed values.
6. WHERE SHAP values are unavailable for the fitted model family, THE Pavement_Explainer SHALL emit permutation importance values in their place and SHALL name the attribution method used in its output.
7. WHEN the Pavement_Explainer emits a factor name for display or for prompt text, THE Pavement_Explainer SHALL substitute the human-readable label from the Feature_Label_Map, and SHALL substitute a space-separated rendering of the raw name for any feature absent from that mapping.
8. WHERE the Pavement_Prioritizer or the Dashboard states a deferred-maintenance cost implication, THE statement SHALL express that implication as a relative multiplier or index, SHALL state the basis of that multiplier, and SHALL state a monetary amount only where a cited source for that amount is recorded in `docs/assumptions.md`.
9. WHEN prioritization completes, THE Pavement_Prioritizer SHALL write `outputs/reports/pavement_prioritization_summary.json` containing the observation count in each priority tier and the configured weights applied.

### Requirement 6: Leakage-Free Splitting Across Both Asset Classes [P0]

**User Story:** As an evaluator, I want confidence that reported metrics are not inflated by leakage, so that the model quality claims are believable.

#### Acceptance Criteria

1. THE Split_Builder SHALL partition bridge observations by `challenge_bridge_id` and pavement observations by `challenge_segment_id`, such that every observation of one asset falls in exactly one partition.
2. WHERE a temporal split is applied, THE Split_Builder SHALL order observations by `inspection_sequence` for bridges and by `measurement_sequence` for pavement, and SHALL place later-sequence observations in the evaluation partition.
3. WHEN a feature is computed for an observation, THE Pavement_Feature_Engine and the bridge feature engine SHALL derive that feature only from values recorded at or before that observation.
4. THE Split_Builder SHALL exclude every label-derived column from model feature inputs, covering at minimum `next_iri`, `next_iri_class`, `iri_change`, `iri_increase_ge_10`, `iri_class_worsened`, `months_to_next_measurement`, `next_lowest_applicable_rating`, `next_condition_class`, `rating_change`, `deteriorated_next_inspection`, and `class_worsened_next_inspection`.
5. WHEN splitting completes, THE Split_Builder SHALL write a split manifest for each Asset_Class recording the partition names, the asset count and observation count in each partition, the label prevalence in each partition, and the random seed used.
6. IF an asset identifier appears in more than one partition for the same Asset_Class, THEN THE Split_Builder SHALL exit with a non-zero status and SHALL name up to 20 of the affected identifiers.
7. THE Repository SHALL state in `docs/limitations.md` that splitting is performed at the asset-identifier level rather than the observation level and that features respect temporal ordering, for both Asset_Classes.

### Requirement 7: Challenge Submission Outputs [P0]

**User Story:** As a challenge evaluator, I want prediction files keyed by the identifiers I supplied, so that I can score the submission automatically.

#### Acceptance Criteria

1. THE Submission_Builder SHALL write `outputs/submission/pavement_predictions.csv` containing exactly one row for each of the 45,126 `pavement_observation_id` values present in Pavement_Test_Observations.
2. THE `outputs/submission/pavement_predictions.csv` file SHALL contain the columns `pavement_observation_id`, `predicted_next_iri`, and `prob_iri_increase_ge_10`, satisfying both parts of the `required_prediction` value declared in Pavement_Test_Observations.
3. THE Submission_Builder SHALL write `outputs/submission/bridge_predictions.csv` containing exactly one row for each `inspection_observation_id` value present in `bridge_track/bridge_test_observations.csv`, with the columns `inspection_observation_id`, `predicted_next_lowest_applicable_rating`, and `prob_deteriorated_next_inspection`.
4. WHEN a Submission_Output is written, THE Submission_Builder SHALL verify that its row count equals the identifier count of the corresponding evaluation file, that its identifier set equals that file's identifier set, and that it contains no duplicate identifier.
5. WHEN verification completes, THE Submission_Builder SHALL write `outputs/reports/submission_verification.json` recording, per Submission_Output, the expected identifier count, the written row count, the count of missing identifiers, the count of unexpected identifiers, the count of duplicate identifiers, and the count of rows carrying a fallback prediction.
6. IF verification finds a missing, unexpected, or duplicate identifier, THEN THE Submission_Builder SHALL exit with a non-zero status, SHALL report each discrepancy count, and SHALL name up to 20 example identifiers per discrepancy class.
7. THE Submission_Builder SHALL emit `predicted_next_lowest_applicable_rating` values from 0 to 9 inclusive, `prob_deteriorated_next_inspection` and `prob_iri_increase_ge_10` values from 0.0 to 1.0 inclusive, and `predicted_next_iri` values of 0 or greater.
8. THE Submission_Builder SHALL write every identifier value as the text recorded in the evaluation file, preserving leading zeros and applying no numeric coercion or reformatting.
9. IF model features cannot be resolved for a required identifier, THEN THE Submission_Builder SHALL write a documented fallback prediction for that identifier, SHALL mark that row as fallback-derived, and SHALL keep that identifier present in the Submission_Output.
10. WHEN the Submission_Builder runs twice from identical artifacts and configuration, THE Submission_Builder SHALL produce byte-identical Submission_Output files.
11. THE Repository SHALL document in `README.md` the command that produces both Submission_Output files and the directory in which they are written.

### Requirement 8: Dashboard Coverage of Both Asset Classes [P0]

**User Story:** As a DelDOT stakeholder, I want one dashboard covering bridges and pavement, so that I can review the whole network in a single place.

#### Acceptance Criteria

1. THE Dashboard SHALL provide pavement views that communicate current pavement condition, predicted future condition, prediction uncertainty, and key contributing factors.
2. THE Dashboard SHALL group pavement fields according to the Pavement_Schema groupings `identifiers`, `current_condition`, `asset_context`, `prediction_fields`, and `data_quality`, and SHALL derive its displayed pavement field set from Pavement_Schema and Pavement_Diagnostics rather than from an independently maintained list.
3. THE Dashboard SHALL provide a pavement explorer view with a `challenge_segment_id` selector that displays the IRI history of the selected segment across ascending `measurement_sequence`, the predicted `next_iri` with its interval bounds, the predicted deterioration probability, and the ranked top contributing factors.
4. THE Dashboard SHALL provide a pavement priority view that displays the ranked segment list from `outputs/predictions/prioritized_pavement.csv` with filters for priority tier, IRI_Class, and `functional_system`.
5. WHEN the Dashboard displays an IRI_Class or a priority tier using color, THE Dashboard SHALL display a text label conveying the same value adjacent to that color.
6. THE Dashboard SHALL display the data-quality indicators `iri_extreme_flag` and `iri_date_is_fallback` for the selected pavement segment, and SHALL state which requested distress measures are missing for that segment.
7. WHEN the Dashboard displays a predicted value for either Asset_Class, THE Dashboard SHALL display the corresponding prediction interval or probability together with a one-sentence plain-language statement of how confident that prediction is.
8. THE Dashboard SHALL retain the existing bridge pages, their existing data displays and controls, and their existing sidebar navigation behavior.
9. IF a pavement prediction or prioritization output file is absent when a pavement view loads, THEN THE Dashboard SHALL display a message naming the absent file and the command that produces it, and SHALL render every other view without an error state.

### Requirement 9: Reproducible Pipeline and Repository Organization [P0]

**User Story:** As an evaluator, I want to run the whole thing with one command, so that I can reproduce the results without reverse-engineering the repository.

#### Acceptance Criteria

1. WHEN a reviewer runs the Pipeline_Command from a clean checkout with dependencies installed, THE Repository SHALL execute cleaning, feature engineering, splitting, model training, prediction, prioritization, and Submission_Output generation for both Asset_Classes, and SHALL exit with a zero status.
2. IF any pipeline stage exits with a non-zero status, THEN THE Pipeline_Command SHALL exit with a non-zero status and SHALL report the name of the failing stage.
3. THE Repository SHALL fix the random seed of every stage that draws random values, SHALL read those seeds from configuration, and SHALL record the seeds used in `outputs/reports/pipeline_run.json`.
4. WHEN the Pipeline_Command completes, THE Repository SHALL write `outputs/reports/pipeline_run.json` recording each stage name, its start and end timestamps in UTC, its exit status, and the output files it wrote.
5. THE `README.md` file SHALL state the project purpose in plain language, the environment setup steps, the Pipeline_Command, the Dashboard launch command, and the directory in which each category of output is written.
6. THE `README.md` file SHALL document the repository layout, naming each top-level directory and stating what it contains.
7. THE Repository SHALL declare its Python dependencies with pinned versions and SHALL provide a documented single command that creates the environment from those pinned versions.
8. THE `.github/workflows/ci.yml` file SHALL run the lint step and the test suite on every push and pull request, SHALL fail the workflow when either step exits with a non-zero status, and SHALL configure no AWS credentials for the job.
9. THE `README.md` file SHALL state that `NotebookAPavement.ipynb` is exploratory reference material that contains machine-specific absolute paths, and that the reproducible pipeline runs from `src/` rather than from that notebook.
10. THE Repository SHALL resolve every page module under `src/dashboard/pages/` that the `src/dashboard/app.py` navigation does not register, covering `model_validation.py`, `network_overview.py`, and `narrative.py`, by applying exactly one of three outcomes to each module: registration in the `src/dashboard/app.py` navigation, removal from the Repository, or retention with a superseded note, such that a reviewer reading the module list can determine the status of every module.
11. WHERE a page module is retained under the superseded outcome defined in criterion 10, THE Repository SHALL state in `README.md` the module name, the requirement or spec that superseded it, and the module that carries its behavior now.

### Requirement 10: Executive Summary Landing View [P1]

**User Story:** As a non-technical decision maker, I want the first screen to tell me what this is and what it found, so that I understand the value without a walkthrough.

#### Acceptance Criteria

1. THE Executive_Summary_View SHALL state, in at most 150 words of plain language that avoids modeling jargon, what the system does, which data it uses, and what a reader should do with the output.
2. THE Executive_Summary_View SHALL display the asset count in each priority tier for bridges, the segment count in each priority tier for pavement, and the combined count across both Asset_Classes.
3. THE Executive_Summary_View SHALL display the single most actionable finding as one sentence naming the Asset_Class, the affected count, and the recommended next step expressed as prioritization of human inspection review.
4. THE Executive_Summary_View SHALL display the prediction run timestamp in UTC, the model identifiers used for each Asset_Class, and the record count scored per Asset_Class.
5. THE Executive_Summary_View SHALL state that the displayed outputs support prioritization of human review and are not engineering safety determinations.
6. WHEN the Executive_Summary_View displays a number, THE Executive_Summary_View SHALL name the output file that number is derived from.
7. IF an output file the Executive_Summary_View requires is absent, THEN THE Executive_Summary_View SHALL name the absent file and the command that produces it, and SHALL display the values it can resolve.

### Requirement 11: Cross-Asset Network Comparison [P1]

**User Story:** As a DelDOT planning stakeholder, I want to see how bridge and pavement deterioration compare and where they overlap, so that I can coordinate work instead of managing two separate queues.

#### Acceptance Criteria

1. THE Cross_Asset_View SHALL display predicted bridge deterioration and predicted pavement deterioration on a common normalized scale and SHALL state the normalization method applied.
2. THE Cross_Asset_View SHALL state which Asset_Class shows the faster predicted deterioration over the compared horizon and SHALL state that horizon in months.
3. THE Cross_Asset_View SHALL identify locations where high-priority bridges and high-priority pavement segments co-locate, using a documented spatial granularity of county or route corridor.
4. THE Cross_Asset_View SHALL list each co-located high-priority location together with the contributing bridge identifiers and pavement segment identifiers.
5. WHERE location fields are absent for an asset, THE Cross_Asset_View SHALL exclude that asset from the co-location analysis and SHALL report the excluded count per Asset_Class.
6. THE Cross_Asset_View SHALL state that the two Asset_Classes are measured on different condition scales, that IRI increases as condition worsens while NBI ratings decrease as condition worsens, and that the comparison is indicative rather than an equivalence.
7. WHERE the Cross_Asset_View states a combined deferred-maintenance implication, THE Cross_Asset_View SHALL express it as a relative index with its basis stated.

### Requirement 12: Demo Path, Chart Legibility, and Accessibility [P1]

**User Story:** As a judge watching a short demo, I want a guided path and readable charts, so that I can follow the story and trust what I see on screen.

#### Acceptance Criteria

1. THE Repository SHALL provide `docs/demo_walkthrough.md` containing an ordered sequence of Dashboard views that presents the problem, then the approach, then the findings, then the recommended action, with each step naming the view, the action to take, and the observation the viewer should expect.
2. THE Demo_Path SHALL include the Executive_Summary_View, a bridge view, a pavement view, the Cross_Asset_View, the Scenario_Simulator, and a view presenting the survival analysis output.
3. THE `docs/demo_walkthrough.md` file SHALL state the expected elapsed time of the Demo_Path and SHALL define a path completable within 10 minutes.
4. WHEN the Dashboard renders a chart, THE Dashboard SHALL display an axis title with units on each axis, tick labels legible at a display resolution of 1280 by 720 pixels, and a caption of one sentence stating what the reader should take away.
5. WHEN the Dashboard conveys a value through color, THE Dashboard SHALL display a text label conveying that same value.
6. THE Dashboard SHALL use a categorical color palette distinguishable under deuteranopia and protanopia, and THE Repository SHALL state the palette selection method in `docs/demo_walkthrough.md`.
7. WHEN the Dashboard renders a chart, THE Dashboard SHALL state the number of records the chart represents.
8. IF the current filter selection resolves to zero records for a chart, THEN THE Dashboard SHALL display a message naming the filters that produced the empty selection and SHALL render the remaining page elements.

### Requirement 13: Bedrock Client Invocation [P1]

**User Story:** As a dashboard developer, I want a single Bedrock client wrapper with configured timeouts and retries, so that model invocation behavior is consistent across the dashboard.

#### Acceptance Criteria

1. WHEN a caller requests a model invocation, THE Bedrock_Client SHALL invoke the boto3 `bedrock-runtime` client `InvokeModel` operation in the region named in the Bedrock_Config, using `us-east-1` when no region value is present in the Bedrock_Config.
2. WHEN a caller requests a model invocation, THE Bedrock_Client SHALL send the Primary_Model identifier named in the Bedrock_Config on the first attempt and SHALL substitute a different model identifier only as defined in criteria 3 and 9.
3. IF an attempt returns an error identifying the requested model as not available, not ready, not found, or access denied, THEN THE Bedrock_Client SHALL make exactly 1 further attempt using the Fallback_Model identifier and SHALL return the model identifier actually used in the result.
4. THE Bedrock_Client SHALL apply to every attempt a read timeout equal to the timeout value in the Bedrock_Config, defaulting to 20 seconds when absent and constrained to the range 5 to 60 seconds, and a connection timeout of 5 seconds.
5. IF an attempt returns a throttling error, returns a service quota exceeded error, or exceeds the read timeout, THEN THE Bedrock_Client SHALL retry that attempt against the same model identifier up to the retry count in the Bedrock_Config, defaulting to 3 retries and constrained to the range 0 to 5, waiting before retry N a delay of 1 second multiplied by 2 raised to the power N minus 1, plus a uniformly distributed random jitter of 0 to 1000 milliseconds.
6. IF all configured retry attempts are exhausted, or the total elapsed time for a single invocation request reaches 90 seconds, THEN THE Bedrock_Client SHALL return a result with a status value of `unavailable`, a message naming the last error type received, the count of attempts made, and no generated text, and SHALL raise no exception to the caller.
7. WHEN an attempt returns a successful response, THE Bedrock_Client SHALL return a result containing a status value of `ok`, the model identifier used, the generated text, the input token count, and the output token count reported by Bedrock, using a value of 0 for either token count that the response does not report.
8. THE Bedrock_Client SHALL resolve AWS credentials from the ambient credential chain and SHALL read no credential values from the Bedrock_Config.
9. IF an attempt returns a validation error indicating that the requested model identifier must be invoked through an inference profile, THEN THE Bedrock_Client SHALL make exactly 1 further attempt using the Inference_Profile identifier named in the Bedrock_Config when that identifier is present, and SHALL otherwise proceed to the Fallback_Model attempt defined in criterion 3.
10. IF an attempt returns an error that is not a throttling error, not a service quota exceeded error, not a read timeout, not a model availability or access error, and not an inference profile validation error, THEN THE Bedrock_Client SHALL make no further attempt and SHALL return a status value of `unavailable` with a message naming the received error type.
11. IF AWS credentials cannot be resolved from the ambient credential chain, THEN THE Bedrock_Client SHALL make no invocation attempt and SHALL return a status value of `unavailable` with a message identifying credential resolution as the failure.

### Requirement 14: Asset Narrative Generation [P1]

**User Story:** As a DelDOT maintenance planner, I want a plain-English explanation of why an asset ranks where it does, so that I can understand the model output without reading SHAP charts.

#### Acceptance Criteria

1. THE Narrative_Generator SHALL accept a Prediction_Context containing the Asset_Class, the asset identifier, the current condition value, the predicted next condition value, the deterioration probability as a number from 0.0 to 1.0 inclusive, the prediction interval lower and upper bounds where the lower bound is not greater than the upper bound, the risk score, the priority tier, and a list of 0 to 50 contributing factors, each with a factor name and a signed contribution value, ranked by descending absolute contribution value.
2. WHERE the Asset_Class is `bridge`, THE Narrative_Generator SHALL accept current and predicted condition values as NBI ratings from 0 to 9, and WHERE the Asset_Class is `pavement`, THE Narrative_Generator SHALL accept current and predicted condition values as non-negative IRI values.
3. IF the Prediction_Context omits the Asset_Class, the current condition value, the predicted next condition value, or the deterioration probability, or contains a condition value outside the range valid for its Asset_Class, a deterioration probability outside 0.0 to 1.0, or a prediction interval whose lower bound exceeds its upper bound, THEN THE Narrative_Generator SHALL return a status value of `insufficient_input` with empty narrative text and SHALL perform no Bedrock invocation.
4. THE Narrative_Generator SHALL include in the prompt at most the 5 contributing factors of greatest absolute contribution whose absolute contribution value is at least 0.01, including all qualifying factors when fewer than 5 qualify, and SHALL include no named factors and instruct the model to attribute the prediction to overall recorded condition when no factor qualifies.
5. THE Narrative_Generator SHALL instruct the model to produce between 80 and 150 words of prose.
6. WHERE the Asset_Class is `bridge`, THE Narrative_Generator SHALL instruct the model to state the predicted change in NBI rating points together with the condition class of the current and predicted rating, being Good for 7 or above, Fair for 5 to 6, and Poor for 4 or below, and to state that a lower rating indicates worse condition.
7. WHERE the Asset_Class is `pavement`, THE Narrative_Generator SHALL instruct the model to state the predicted change in IRI together with the IRI_Class of the current and predicted value using the Pavement_Schema thresholds, and to state that a higher IRI indicates worse condition.
8. THE Narrative_Generator SHALL instruct the model to state the named contributing factors supplied in the prompt and the prediction interval expressed as a lower-to-upper uncertainty range.
9. THE Narrative_Generator SHALL instruct the model to describe outputs as prioritization signals for human inspection review and to restrict its statements to condition estimates rather than structural safety or collapse.
10. THE Narrative_Generator SHALL set the Bedrock request temperature to 0.2 and SHALL set the maximum output tokens to the per-invocation limit in the Bedrock_Config when that limit is an integer within the valid range defined in Requirement 22.1, and to 400 when the limit is absent or outside that range.
11. THE Narrative_Generator SHALL return a Narrative_Result containing narrative text, a status value drawn from `ok`, `rejected_unsafe`, `rejected_no_uncertainty`, `unavailable`, `budget_exhausted`, and `insufficient_input`, the model identifier, input and output token counts as non-negative integers set to 0 when no Bedrock invocation occurred, the measured narrative word count, a non-empty prompt version identifier, and a source indicator drawn from `bedrock`, `cache`, and `fallback`.
12. WHEN the Narrative_Generator builds the prompt, THE Narrative_Generator SHALL replace each raw feature name with its human-readable label from the configured Feature_Label_Map, and SHALL substitute a space-separated rendering of the raw name for any feature absent from that mapping, such that no underscore-delimited raw feature name appears in the prompt.
13. WHEN the narrative returned by Bedrock contains fewer than 80 or more than 150 whitespace-delimited words, THE Narrative_Generator SHALL return that narrative text unmodified with a status value of `ok`, a source indicator of `bedrock`, and the measured word count recorded, and THE Narrative_Panel SHALL indicate that the word count falls outside the target band of 80 to 150 words.

### Requirement 15: Generated Text Safety Validation [P1]

**User Story:** As a challenge evaluator, I want machine-generated text checked against the challenge guardrails, so that no narrative presents a model output as an engineering safety determination.

#### Acceptance Criteria

1. THE Narrative_Generator SHALL include in every prompt an instruction prohibiting statements that an asset is safe, unsafe, structurally deficient as a verified finding, at risk of collapse, or due for scheduled maintenance, including negated forms of those statements such as asserting that an asset is not unsafe.
2. WHEN the Bedrock_Client returns generated text, THE Output_Validator SHALL scan that text, excluding the Disclaimer text and the source indicator label, for Forbidden_Claims by matching a configured phrase list against a normalized copy of the text in which letters are lowercased, consecutive whitespace characters are collapsed to a single space, and punctuation adjacent to words is removed, matching each phrase on whole-word boundaries, and SHALL complete that scan within 200 milliseconds for text up to 4,000 characters; the configured phrase list SHALL include at least `is safe`, `is unsafe`, `will collapse`, `will fail`, `structurally deficient`, `schedule maintenance`, `immediate repair`, and `must be closed`.
3. THE Output_Validator SHALL match each configured Forbidden_Claim phrase against its inflectional variants, covering at minimum `collapse`, `collapses`, `collapsing`, `collapsed`, `fail`, `fails`, `failing`, `failure`, `deficient`, `deficiency`, `deficiencies`, `repair`, `repairs`, `schedule`, `scheduled`, `scheduling`, and the copula forms `is`, `are`, `was`, `were`, `remains`, and `appears` when they precede `safe` or `unsafe` within the same sentence.
4. IF a configured Forbidden_Claim phrase or one of its configured variants occurs within a sentence that also contains a negation term including `not`, `no`, `never`, or `n't`, THEN THE Output_Validator SHALL report a Forbidden_Claim for that sentence.
5. IF the Output_Validator detects a Forbidden_Claim, THEN THE Narrative_Generator SHALL discard the generated text, SHALL return the Fallback_Narrative with a status value of `rejected_unsafe` and a source indicator of `fallback`, SHALL record the matched phrase in the application log, and SHALL derive the Fallback_Narrative from the unmodified Prediction_Context.
6. WHEN the Forbidden_Claim scan completes with no match, THE Output_Validator SHALL confirm that the scanned text contains at least one whole-word, case-insensitive occurrence of an uncertainty expression drawn from a configured list that includes `estimated`, `predicted`, `likely`, `range`, `uncertainty`, and `confidence`, counting only occurrences outside the Disclaimer text.
7. IF the Output_Validator finds no uncertainty expression, THEN THE Narrative_Generator SHALL discard the generated text and SHALL return the Fallback_Narrative with a status value of `rejected_no_uncertainty` and a source indicator of `fallback`.
8. THE Narrative_Panel SHALL render the Disclaimer as visible text directly beneath every narrative it displays, regardless of the Narrative_Result source indicator or status value.
9. THE Narrative_Panel SHALL render the Narrative_Result source indicator value of `bedrock`, `cache`, or `fallback` as visible text adjacent to the narrative text for every narrative it displays.
10. THE Output_Validator SHALL apply the checks defined in criteria 2 through 7 to every generated text it receives, covering per-asset narratives for both Asset_Classes and the Network_Briefing.
11. THE Repository SHALL record in `docs/limitations.md` that text safety is enforced by prompt constraints and the Output_Validator, and that a provisioned Bedrock guardrail is deferred to future work.

### Requirement 16: Narrative Caching and Graceful Degradation [P1]

**User Story:** As a DelDOT stakeholder, I want the dashboard to stay usable and fast whether or not the narrative service responds, so that a text generation outage does not block maintenance review.

#### Acceptance Criteria

1. THE Narrative_Cache SHALL derive each cache key as the lowercase hexadecimal SHA-256 hash of a canonical serialization of the Prediction_Context combined with the model identifier and the prompt version identifier, where the canonical serialization orders every field name lexicographically at every nesting level, renders every floating-point value with exactly 6 decimal places, renders every absent field as an explicit null value, preserves the given order of the ranked contributing factors list, and is encoded as UTF-8, so that two Prediction_Context records differing only in field ordering or in floating-point precision beyond 6 decimal places yield an identical cache key.
2. WHEN a narrative is requested and a matching cache key exists in the in-process layer, THE Narrative_Generator SHALL return the cached Narrative_Result with a source indicator of `cache` within 100 milliseconds and SHALL perform no Bedrock invocation.
3. WHEN a narrative is requested, a matching cache key is absent from the in-process layer, and a matching unexpired file-layer entry exists, THE Narrative_Generator SHALL return the stored Narrative_Result with a source indicator of `cache` within 500 milliseconds and SHALL populate the in-process layer with that result.
4. WHEN a Bedrock invocation returns a Narrative_Result with a status value of `ok`, THE Narrative_Generator SHALL write that result to the in-process layer and SHALL write it to the file layer under `outputs/narratives/` as a single complete entry named by cache key, such that a concurrent reader observes either no entry or a complete entry.
5. IF a Narrative_Result carries a status value of `rejected_unsafe`, `rejected_no_uncertainty`, `unavailable`, `budget_exhausted`, or `insufficient_input`, THEN THE Narrative_Generator SHALL write no entry to either cache layer and SHALL leave any existing entry for that cache key unchanged.
6. IF a file-layer entry has an age greater than the configured time-to-live, with a default of 30 days, or carries no readable creation timestamp, or cannot be parsed into a Narrative_Result, THEN THE Narrative_Cache SHALL treat that entry as absent, SHALL raise no error to the caller, and SHALL record the condition in the application log once per dashboard session.
7. IF the Bedrock_Client returns a status value of `unavailable`, THEN THE Narrative_Panel SHALL display the Fallback_Narrative with a source indicator of `fallback`, together with a message stating that generated narratives are temporarily unavailable and that the displayed text is template-derived.
8. WHERE the Bedrock_Config enable flag is set to false, THE Narrative_Generator SHALL return the Fallback_Narrative with a source indicator of `fallback` for every request, SHALL create no Bedrock_Client, and SHALL attempt no AWS credential resolution.
9. IF Bedrock invocation is denied by IAM, or fails with an expired or invalid credential error, or the credential chain resolves no credentials within 5 seconds, THEN THE Narrative_Generator SHALL return the Fallback_Narrative with a source indicator of `fallback`, SHALL emit at most 1 log record for that condition per dashboard session, and SHALL perform no further Bedrock invocation for the remainder of that dashboard session.
10. THE Fallback_Narrative SHALL state the predicted condition change in the unit of its Asset_Class, the deterioration probability, the prediction interval lower and upper bounds, and the 3 contributing factors of greatest absolute magnitude present in the Prediction_Context, in 40 to 150 words, and SHALL be byte-identical across repeated generation from identical Prediction_Context values.
11. THE Narrative_Generator SHALL submit every Fallback_Narrative to the Output_Validator before display, and SHALL emit Fallback_Narrative text that contains no configured Forbidden_Claim and contains at least 1 configured uncertainty expression.
12. IF the Prediction_Context omits the prediction interval bounds or contains fewer than 3 contributing factors, THEN THE Narrative_Generator SHALL assemble the Fallback_Narrative from the fields that are present, SHALL include every contributing factor that is present, and SHALL state which elements are unavailable.
13. IF the Output_Validator rejects a Fallback_Narrative, THEN THE Narrative_Panel SHALL display the numeric prediction values from the Prediction_Context and the Disclaimer, SHALL omit narrative prose, and SHALL display a message indicating that no narrative could be produced for the asset.
14. WHEN any Narrative_Generator failure path is taken, THE Dashboard SHALL render every other element of the current page, SHALL raise no unhandled exception, SHALL display no exception traceback, and SHALL complete the page render within 3 seconds of the failure result being returned.

### Requirement 17: Dashboard Narrative Integration and Network Briefing [P1]

**User Story:** As a DelDOT maintenance planner, I want narratives where I already review predictions and a briefing for the whole network, so that explanations arrive in my existing workflow.

#### Acceptance Criteria

1. WHEN an asset is selected on the Bridge_Explorer_Page, THE Bridge_Explorer_Page SHALL render a Narrative_Panel for that asset positioned below the existing SHAP feature importance chart and above the existing condition comparison display, and SHALL leave the existing SHAP feature importance chart unchanged.
2. WHEN a segment is selected on the pavement explorer view, THE pavement explorer view SHALL render a Narrative_Panel for that segment using a Prediction_Context whose Asset_Class is `pavement`.
3. THE Model_Confidence_Page SHALL provide an asset selector that defaults to the asset with the highest risk score in the currently loaded prediction set, and SHALL render a Narrative_Panel for the selected asset that states the prediction interval width and the confidence classification reported by the existing trust indicators for that asset.
4. WHEN a stakeholder requests the Network_Briefing, THE Narrative_Generator SHALL produce a Bedrock-generated briefing of 120 to 250 words summarizing the current prediction run across both Asset_Classes, covering the scored count per Asset_Class, the count in each priority tier, the Asset_Class showing faster predicted deterioration, and the count of co-located high-priority locations reported by the Cross_Asset_View.
5. THE Network_Briefing SHALL be submitted to the Output_Validator and SHALL be displayed with the Disclaimer and a source indicator, following the same status and source vocabulary defined for a Narrative_Result.
6. WHERE the Network_Briefing status value is other than `ok`, THE Dashboard SHALL display a template-derived briefing assembled from the same summary counts with a source indicator of `fallback`.
7. THE About_Methodology_Page SHALL document the Primary_Model identifier, the Fallback_Model identifier, the prompt constraints applied, the Output_Validator checks performed, the Disclaimer text, the status values `ok`, `rejected_unsafe`, `rejected_no_uncertainty`, `unavailable`, `budget_exhausted`, and `insufficient_input`, and the source indicators `bedrock`, `cache`, and `fallback`.
8. WHEN a planner activates the regenerate control in the Narrative_Panel, THE Narrative_Panel SHALL discard the cache entry for the current Prediction_Context from both the in-process layer and the file layer, and SHALL request a new generation for that Prediction_Context within the same interaction.
9. WHILE a Bedrock invocation for the current Prediction_Context is in progress, THE Narrative_Panel SHALL display a progress indicator and SHALL ignore further activations of the regenerate control until a Narrative_Result is returned or 90 seconds elapse, matching the Bedrock_Client total elapsed ceiling defined in Requirement 13.6.
10. THE Narrative_Panel SHALL render the displayed narrative text followed by the Disclaimer as a single contiguous read-only text block that exposes the Streamlit built-in copy affordance, so that both are copied by a single activation of that affordance.
11. IF no asset selection resolves on a page that hosts a Narrative_Panel, THEN THE Narrative_Panel SHALL display a message instructing the planner to select an asset, SHALL perform no Bedrock invocation, and SHALL leave every other element of the page rendered without an error state.

### Requirement 18: Responsible AI, Bias, and Data-Quality Disclosure [P1]

**User Story:** As a challenge evaluator, I want the team's honesty about limits documented, so that I can see the models are not being blindly trusted.

#### Acceptance Criteria

1. THE `docs/limitations.md` file SHALL state that the models produce no safety determination, no prediction of structural collapse, and no automated maintenance schedule, citing CHALLENGE_RULES.md rules 1, 2, and 11.
2. THE `docs/limitations.md` file SHALL state that narratives are generated from numeric model outputs, that generated text can be factually incorrect or incomplete, that narratives inherit the limitations of the underlying models, and that each narrative requires review by a qualified person before it informs an inspection decision.
3. THE `docs/limitations.md` file SHALL list the conditions warranting additional human review for each Asset_Class, covering for bridges a prediction interval width above the value of the configuration key `review_thresholds.interval_width_rating_points` in `configs/prioritization.yaml`, for pavement a prediction interval width above the value of `review_thresholds.interval_width_iri` in that same file, and for both Asset_Classes a deterioration probability within the inclusive range 0.4 to 0.6 and a Narrative_Result source indicator of `fallback`, and SHALL additionally list for pavement an `iri_extreme_flag` value of true and an `iri_date_is_fallback` value of true.
4. THE `docs/limitations.md` file SHALL state each threshold value named in criterion 3 as a numeric value together with the configuration key and file that define it.
5. THE `docs/limitations.md` file SHALL disclose the pavement data-quality limitations, naming the missing-value fractions `faulting` 94.5 percent, `year_last_improvement` 92.8 percent, `year_last_construction` 92.77 percent, `sample_id` 88.47 percent, `nhs` 78.83 percent, `section_length` 62.57 percent, `iri_value_type` 99.99 percent, and `aadt` 26.93 percent, and SHALL state that 7,836 of 135,234 Pavement_Observations carry labels.
6. THE Repository SHALL report evaluation metrics disaggregated by county, by functional class, and by asset subtype, covering culverts against bridges for the bridge track and `surface_type` groups for the pavement track, and SHALL state whether prediction quality differs across those groups rather than asserting uniform quality.
7. WHERE a disaggregation group holds fewer than 30 evaluation observations, THE Repository SHALL report that observation count and SHALL label the group metric as low-confidence.
8. THE `docs/limitations.md` file SHALL state the data-leakage prevention approach for both Asset_Classes, covering temporal ordering of features and splitting by asset identifier rather than by observation.
9. THE `docs/limitations.md` file SHALL state that no later-version NBI record, later-version HPMS record, or Delaware Open Data record was used to reconstruct a withheld outcome, citing CHALLENGE_RULES.md rules 7 and 8.
10. THE `docs/tools_and_resources.md` file SHALL disclose Claude on Amazon Bedrock as a materially used AI tool, citing CHALLENGE_RULES.md rule 8, and SHALL state the Primary_Model identifier, the Fallback_Model identifier, the purpose of each, the region `us-east-1`, and the Prediction_Context fields transmitted to Bedrock.
11. THE `docs/tools_and_resources.md` file SHALL state that narratives are produced from the Prediction_Context fields listed in criterion 10 and from no data source beyond the sources documented in that file.

### Requirement 19: Statewide Platform Evolution and Planner Handoff [P1]

**User Story:** As a DelDOT decision maker, I want to see how this prototype becomes a real statewide capability and how the output enters my current process, so that adoption is a plan rather than a hope.

#### Acceptance Criteria

1. THE Repository SHALL provide `docs/platform_evolution.md` describing a phased pathway from the current prototype to a statewide asset-health platform, naming each phase, the capability it adds, the data sources it requires, and the AWS services it uses.
2. THE `docs/platform_evolution.md` file SHALL name the stakeholder groups the platform serves, covering at minimum DelDOT bridge management, DelDOT pavement management, capital programming, district maintenance, and public transparency, and SHALL state for each group how it uses the platform output.
3. THE `docs/platform_evolution.md` file SHALL state how model outputs enter DelDOT's existing biennial bridge inspection cycle and DelDOT's existing pavement management workflow, naming the point in each workflow at which the output is consumed.
4. THE `docs/platform_evolution.md` file SHALL list the adoption barriers, covering at minimum data latency, data ownership, staff capacity, procurement, and ongoing model monitoring, and SHALL state a mitigation for each barrier.
5. THE `docs/platform_evolution.md` file SHALL state the retraining cadence and the drift-monitoring signals that would keep the models current after handover.
6. WHEN a planner activates the export control on a prioritization view, THE Dashboard SHALL write an RFC 4180 formatted CSV file with a single header row containing the asset identifiers, the priority tier, the risk score, the predicted condition value, the prediction interval bounds, the deterioration probability, the ranked top contributing factors, and the prediction run timestamp.
7. WHEN the Dashboard produces an export, THE Dashboard SHALL restrict the exported rows to the current filter selection and SHALL record the applied filters in the exported file or in a companion metadata file written alongside it.
8. THE Dashboard SHALL make the export control available for the bridge prioritization view and for the pavement prioritization view.

### Requirement 20: Deployment Bootstrap, Preflight, and Container Hosting [P1]

**User Story:** As a project maintainer, I want one reproducible deploy of the dashboard to AWS, so that stakeholders can open a URL instead of installing Python.

#### Acceptance Criteria

1. THE IaC_Stack SHALL be authored in AWS CDK TypeScript with all IaC source files located under `infra/`, and THE Repository SHALL declare the `aws-cdk` and `aws-cdk-lib` dependencies in `infra/package.json` using exact version strings containing no range operators.
2. WHEN a maintainer runs the documented bootstrap command on a machine with no globally installed IaC_CLI, THE Repository SHALL install the IaC_CLI and its dependencies into `infra/node_modules`, SHALL complete within 600 seconds, and SHALL exit with a zero status.
3. THE Makefile SHALL expose the targets `iac-bootstrap`, `iac-preflight`, `iac-synth`, `iac-diff`, `iac-deploy`, and `iac-destroy`, each invoking the corresponding IaC_CLI operation using the IaC_CLI resolved from `infra/node_modules` and propagating a non-zero exit status when the invoked operation fails.
4. WHEN a maintainer runs the `iac-synth` target, THE IaC_Stack SHALL produce Synth_Output and exit with a zero status without requiring resolvable AWS credentials and without requiring a bootstrapped environment.
5. WHEN the Preflight_Checker runs, THE Preflight_Checker SHALL verify the caller identity through AWS STS within 10 seconds, the resolved region, the presence of the Primary_Model and Fallback_Model identifiers in the Bedrock foundation model listing within 15 seconds, the responsiveness of the local Docker daemon within 10 seconds, the existence of the CDK bootstrap stack named `CDKToolkit`, and whether the Deploy_Profile is permitted to create the Hosting_Service.
6. IF the resolved account identifier differs from `700587405264`, or the resolved region differs from `us-east-1`, or the identity call fails, THEN THE Preflight_Checker SHALL report the resolved value alongside the expected value, SHALL create no AWS resource, and SHALL exit with a non-zero status.
7. IF the Bedrock model listing, the Docker daemon query, the bootstrap stack lookup, or the Hosting_Service creation permission check reports a denial, a failure, or a timeout, THEN THE Preflight_Checker SHALL record an outcome of `unavailable` for that check with an explanatory message and SHALL exit with a zero status so that the remaining deployment steps can be attempted.
8. WHEN the Preflight_Checker terminates, including terminations with a non-zero exit status, THE Preflight_Checker SHALL write `outputs/reports/iac_preflight.json` containing the run timestamp and, for each check, the check name, an outcome value drawn from `pass`, `fail`, `degraded`, `unavailable`, and `skipped`, and an explanatory message, and SHALL create the containing directory if it is absent.
9. IF the Deploy_Profile is denied creation of the Hosting_Service, THEN THE Repository SHALL record the denial and the denied action in `outputs/reports/iac_preflight.json`, THE `docs/iac_deployment.md` file SHALL direct the reader to the Local_Run_Path, and the deployment SHALL leave the Image_Repository and IAM resources provisioned.
10. THE IaC_Stack SHALL define the Image_Repository with scan-on-push enabled, AES-256 server-side encryption at rest, and a lifecycle rule that retains the 5 most recently pushed tagged images and expires untagged images more than 1 day after they become untagged.
11. WHEN the deployment runs, THE IaC_Stack SHALL build the container image from the repository root `Dockerfile` for the `linux/amd64` platform, SHALL publish it to the Image_Repository tagged with the first 7 lowercase hexadecimal characters of the current Git commit SHA, and SHALL apply the tag `latest` to that same published image digest.
12. WHEN the deployment builds the container image, THE IaC_Stack SHALL exclude from the build context the virtual environment directory, the Git metadata directory, the generated `outputs/` directory, test and coverage artifact directories, and any data file larger than 10 MB.
13. IF the container image build fails, does not complete within 1800 seconds, or the local Docker daemon does not respond within 10 seconds, THEN THE IaC_CLI SHALL exit with a non-zero status, SHALL name the failing stage or the elapsed timeout, SHALL publish no image tag for that attempt, and SHALL leave the Hosting_Service image reference unchanged.
14. THE IaC_Stack SHALL define the Hosting_Service to run the image tagged with the short Git commit SHA published by the deployment, SHALL expose container port 8501, SHALL permit WebSocket upgrade connections to that port, SHALL configure 1 vCPU and 2 GB of memory, SHALL configure the health check to use HTTP path `/_stcore/health` with a 10 second interval, a 5 second timeout, a healthy threshold of 1, and an unhealthy threshold of 5, and SHALL configure auto-scaling with a minimum of 1 instance, a maximum of 1 instance, and a maximum of 50 concurrent requests per instance so that in-memory Streamlit session state is served by a single instance.
15. THE IaC_Stack SHALL set the Hosting_Service runtime environment variables `AWS_DEFAULT_REGION` to the resolved region, `S3_BUCKET` to the Artifact_Bucket name, `BEDROCK_ENABLED` to `true` when the resolved Bedrock availability status is `available` and to `false` otherwise, and `BEDROCK_PRIMARY_MODEL_ID` and `BEDROCK_FALLBACK_MODEL_ID` to the Primary_Model and Fallback_Model identifiers, and SHALL set no environment variable holding an AWS credential value.
16. WHEN the deployment completes, THE IaC_Stack SHALL emit stack outputs containing the Hosting_Service URL using the `https` scheme, the Image_Repository URI, the deployed image tag, the Instance_Role ARN, the resolved Bedrock availability status expressed as `available` or `unavailable`, and a statement that the Hosting_Service URL is reachable from the public internet with no authentication required.
17. IF the Hosting_Service does not reach a running state that passes the criterion 14 health check within 600 seconds of the deployment starting, THEN THE IaC_CLI SHALL report the failing health check path and the last observed service status, SHALL leave any previously deployed revision serving traffic, and SHALL exit with a non-zero status.

### Requirement 21: Least-Privilege IAM Roles [P1]

**User Story:** As a security reviewer, I want the deployed roles scoped to the specific resources the dashboard uses, so that the dashboard cannot reach unrelated account resources.

#### Acceptance Criteria

1. THE IaC_Stack SHALL define the Instance_Role trust policy with exactly one principal entry, the service principal `tasks.apprunner.amazonaws.com`, and with no wildcard principal and no account, user, or role principal.
2. THE IaC_Stack SHALL grant the Instance_Role the `s3:GetObject` action restricted to exactly the four object ARNs formed from the Artifact_Bucket ARN followed by `/artifacts/*`, `/predictions/*`, `/submission/*`, and `/reports/*`, and to no other Artifact_Bucket prefix and no other bucket.
3. THE IaC_Stack SHALL grant the Instance_Role the `s3:ListBucket` action restricted to the Artifact_Bucket ARN with no object path suffix, constrained by a condition on the `s3:prefix` key whose only permitted values are `artifacts/*`, `predictions/*`, `submission/*`, and `reports/*`.
4. THE IaC_Stack SHALL grant the Instance_Role the `bedrock:InvokeModel` action restricted to exactly two resource ARNs of the form `arn:aws:bedrock:<resolved region>::foundation-model/<model identifier>`, one naming the Primary_Model identifier and one naming the Fallback_Model identifier, with no wildcard character in the model identifier segment.
5. THE IaC_Stack SHALL grant the Instance_Role the `logs:CreateLogStream` and `logs:PutLogEvents` actions restricted to the Hosting_Service log group ARN and its contained log stream ARNs, and SHALL grant the `cloudwatch:PutMetricData` action with a resource value of `*` constrained by a condition on the `cloudwatch:namespace` key whose only permitted value is the Metric_Namespace named in the Bedrock_Config.
6. THE IaC_Stack SHALL define the Access_Role with exactly two allow statements and no other ECR action: one granting `ecr:GetAuthorizationToken` with a resource value of `*`, because that action supports no resource-level scoping, and one granting `ecr:BatchGetImage`, `ecr:GetDownloadUrlForLayer`, and `ecr:BatchCheckLayerAvailability` restricted to the Image_Repository ARN.
7. WHEN the IaC_Stack is synthesized, THE Synth_Output SHALL show no AWS managed policy ARN whose policy name ends in `FullAccess` attached to the Instance_Role or the Access_Role.
8. WHEN the IaC_Stack is synthesized, THE Synth_Output SHALL contain no IAM policy statement combining `Effect: Allow` with an `Action` value of `*`, or an `Action` array containing `*`, together with a `Resource` value of `*` or a `Resource` array containing `*`, and SHALL contain a `Resource` value of `*` only in statements whose action set is exactly `ecr:GetAuthorizationToken` or exactly `cloudwatch:PutMetricData`.

### Requirement 22: Deployment Configuration, Artifact Storage, and Secret Handling [P1]

**User Story:** As a project maintainer, I want every setting in version-controlled configuration with a declared home, so that behavior is reproducible and no credentials are committed.

#### Acceptance Criteria

1. THE Bedrock_Config SHALL reside in `configs/bedrock.yaml` and SHALL define the enable flag as a boolean, the region as a non-empty string, the Primary_Model and Fallback_Model identifiers as non-empty strings of at most 128 characters drawn from the Permitted_Model_Set, the per-invocation maximum output token value as an integer from 100 to 1000 inclusive, the per-session cumulative maximum output token value as an integer from 1000 to 100000 inclusive, the per-session cumulative maximum input token value as an integer from 1000 to 300000 inclusive, the batch limit as an integer from 1 to 100 inclusive, the request timeout in seconds as an integer from 5 to 60 inclusive, the retry count as an integer from 0 to 5 inclusive, the cache time-to-live in days as an integer from 0 to 365 inclusive, the file-layer maximum entry count as an integer from 1 to 100000 inclusive, the prompt version identifier as a non-empty string of at most 32 characters, the Metric_Namespace as a non-empty string, and the Feature_Label_Map location as a non-empty string.
2. THE Deploy_Config SHALL reside in `configs/deploy.yaml` and SHALL define the Artifact_Bucket_Mode as either `create` or `reference`, the artifact bucket name as a non-empty string, the optional alarm notification topic ARN as a string, and the values of the resource tags `Project`, `Spec`, `ManagedBy`, and `CostCenter` as non-empty strings.
3. THE Narrative_Generator SHALL resolve each Bedrock_Config value in the precedence order of the environment variable formed by prefixing `BEDROCK_` to the upper snake case form of the key when that variable is set to a non-empty string, then the `configs/bedrock.yaml` value, then the documented default, and THE IaC_Stack SHALL resolve each Deploy_Config value in the precedence order of the environment variable formed by prefixing `DEPLOY_` to the upper snake case form of the key when that variable is set to a non-empty string, then the `configs/deploy.yaml` value, then the documented default.
4. IF a resolved configuration value falls outside the valid range or type defined for its key, or the resolved per-session cumulative maximum output token value is less than the resolved per-invocation maximum output token value, THEN the resolving component SHALL raise a configuration error naming the offending key, the resolved value, and the valid range or expected type, and SHALL raise that same error on every subsequent resolution in that process, including resolutions triggered by a Streamlit script rerun.
5. WHEN a component resolves a configuration value from an environment variable whose coerced value differs from the value defined for the same key in the corresponding configuration file, THE component SHALL record the key name, the file value, and the environment variable value in the application log once per process.
6. THE Repository SHALL store no AWS access key identifier and no secret access key value in `configs/bedrock.yaml`, in `configs/deploy.yaml`, in the IaC_Stack source, in `.env.example`, or in the container image.
7. THE `.env.example` file SHALL list every environment variable read by the Bedrock integration and the IaC_Stack, each with a placeholder value that is not a usable credential and with the name of the configuration key that the variable overrides.
8. WHERE the Artifact_Bucket_Mode value is `create`, THE IaC_Stack SHALL define the Artifact_Bucket using the configured bucket name with versioning enabled, SSE-S3 encryption, and all four public access block settings enabled.
9. WHERE the Artifact_Bucket_Mode value is `reference` or absent, THE IaC_Stack SHALL reference the bucket named by the configured bucket name and SHALL produce Synth_Output containing no resource that sets that bucket's versioning, encryption, public access block, or lifecycle configuration.
10. THE Repository SHALL provide a documented Makefile target that uploads the contents of `outputs/artifacts/`, `outputs/predictions/`, `outputs/submission/`, and `outputs/reports/` to the matching Artifact_Bucket prefixes, that reports the file count and total byte count uploaded per prefix, and that exits with a non-zero status when any of those source directories is absent or empty.
11. WHERE the `S3_BUCKET` environment variable is set to a non-empty value, WHEN the Dashboard loads an artifacts, predictions, submission, or reports file, THE Dashboard SHALL read that file from the matching Artifact_Bucket prefix, and WHERE that variable is unset or empty, THE Dashboard SHALL read that file from the corresponding local path under the repository root.
12. IF a Dashboard read of a required Artifact_Bucket object fails or does not complete within 10 seconds, THEN THE Dashboard SHALL retry the read at most 2 additional times, SHALL then display an error message naming the prefix and file name that could not be read, and SHALL render the affected view with an empty dataset without terminating the Dashboard process.
13. IF Artifact_Bucket creation fails because the configured bucket name is owned by another AWS account or because the Deploy_Profile is denied the bucket creation action, THEN THE IaC_CLI SHALL report the configured bucket name with the failure reason, SHALL exit with a non-zero status, and SHALL leave any pre-existing bucket of that name unmodified.
14. WHERE the Bedrock_Config supplies no Primary_Model identifier, THE Narrative_Generator SHALL resolve the Primary_Model to `anthropic.claude-haiku-4-5-20251001-v1:0`, and WHERE the Bedrock_Config supplies no Fallback_Model identifier, THE Narrative_Generator SHALL resolve the Fallback_Model to `anthropic.claude-3-haiku-20240307-v1:0`, treating Permitted_Model_Set membership as the valid range applied by criterion 4 to both keys.
15. THE `configs/bedrock.yaml` file SHALL record, adjacent to the Primary_Model key, every other Permitted_Model_Set member as an available alternative and SHALL state the rationale for the default Primary_Model, being the lowest cost per output token and the lowest observed invocation latency among Permitted_Model_Set members that satisfy the 80-to-150-word narrative instruction in Requirement 14.5, and SHALL state that selecting a different Permitted_Model_Set member changes narrative wording, cost, and latency while leaving every numeric prediction unchanged as required by Requirement 29.

### Requirement 23: Deployment Reproducibility, Teardown, and Documentation [P1]

**User Story:** As an evaluator, I want to reproduce and then remove the deployment from a clean checkout, so that I can verify the infrastructure claims without incurring ongoing cost.

#### Acceptance Criteria

1. WHEN a maintainer runs the documented bootstrap, preflight, and deploy commands in sequence using the Deploy_Profile from a checkout containing only Git-tracked files, no `infra/cdk.out/` directory, and no `infra/node_modules` directory, THE IaC_Stack SHALL provision the Image_Repository, the Hosting_Service, the Instance_Role, and the Access_Role, SHALL emit the stack outputs defined in Requirement 20.16, and SHALL reach a completed state within 60 minutes.
2. WHEN the IaC_Stack is synthesized, THE Synth_Output SHALL carry the tags `Project`, `Spec`, `ManagedBy`, and `CostCenter`, each with a non-empty value drawn from the Deploy_Config, on every taggable resource the IaC_Stack creates.
3. WHEN a deployment completes with the Hosting_Service reachable, THE Repository SHALL record in `outputs/reports/iac_deployment.json` the resolved Hosting_Service URL, the deployed image tag, the completion timestamp in UTC, the resolved account identifier and region, the HTTP status code returned by the `/_stcore/health` endpoint, the Bedrock invocation outcome expressed as a Narrative_Result status value, and an artifact-data status value of `present` or `absent` per Artifact_Bucket prefix.
4. WHEN a maintainer runs the teardown command, THE IaC_CLI SHALL delete every resource the IaC_Stack created within 30 minutes, SHALL first delete all images stored in the Image_Repository, SHALL first delete all object versions and delete markers in the Artifact_Bucket when the IaC_Stack created that bucket, SHALL delete the Hosting_Service log group, and SHALL retain the Artifact_Bucket and its contents when that bucket was referenced rather than created.
5. IF the teardown command starts while the IaC_Stack reports a status of `ROLLBACK_FAILED` or `UPDATE_ROLLBACK_FAILED`, or while the Deploy_Profile credentials are expired, THEN THE IaC_CLI SHALL report the detected condition, SHALL name every resource that was not deleted, SHALL leave those resources unmodified, and SHALL exit with a non-zero status.
6. THE `docs/iac_deployment.md` file SHALL provide one runnable command block for each of the six lifecycle operations bootstrap, preflight, synth, diff, deploy, and teardown, with the Deploy_Profile named explicitly in every block and the expected successful outcome stated for each block.
7. THE `docs/iac_deployment.md` file SHALL provide a resource table with one row per resource the IaC_Stack provisions, each row stating the resource purpose and the IAM actions required to create it, and SHALL state the reproduction prerequisites covering the minimum Node.js version 20.0.0, the Deploy_Profile account identifier and region, the required clean checkout state, and the stack outputs an evaluator should observe.
8. THE `docs/iac_deployment.md` file SHALL document the Local_Run_Path as the fallback when Hosting_Service creation is denied, covering both running the Dashboard from the repository and running the built container image locally.
9. THE `docs/deployment.md` file SHALL contain, within its first section, a notice naming `docs/iac_deployment.md` as the supported deployment path and labelling the manual AWS CLI procedure superseded, and SHALL retain the existing manual AWS CLI steps below that notice.
10. THE `docs/cloud_learnings.md` file SHALL retain its existing service selection rationale, configuration tables, cost breakdown, learnings, and production recommendation sections, SHALL add a section stating the rationale for selecting AWS CDK TypeScript over at least one considered alternative, SHALL add a section stating the rationale for selecting the Primary_Model and Fallback_Model over at least one considered alternative, and SHALL state the assumed price per 1000 input tokens and per 1000 output tokens for the Primary_Model, the assumed monthly dashboard session count, and the resulting estimated monthly cost.
11. THE `docs/assumptions.md` file SHALL record the assumption that the Deploy_Profile holds constrained workshop permissions, SHALL list every resource whose creation depends on those permissions, and SHALL state the documented system behavior when each of those permissions is denied.

### Requirement 24: Verification and Automated Testing [P1]

**User Story:** As an evaluator, I want automated tests plus a recorded live run, so that I can confirm the models, the submission outputs, and the narrative components work.

#### Acceptance Criteria

1. THE Repository SHALL provide unit tests for the Pavement_Loader asserting that Pavement_Diagnostics `DROP` columns are excluded from modeling inputs, that the label join retains every Pavement_History row, that `pavement_observation_id` values are unique in the output, and that the Requirement 1.8 verification exits with a non-zero status and reports the measured value when the loaded row count or the labeled row count differs from its expected value.
2. THE Repository SHALL provide unit tests for the Pavement_Feature_Engine asserting the IRI_Class boundary assignments at IRI values 94, 95, 170, and 171, and asserting that the first observation of a Pavement_Segment carries missing trend features and a prior-measurement count of 0.
3. THE Repository SHALL provide a test asserting that every `pavement_observation_id` in Pavement_Test_Observations and every `inspection_observation_id` in `bridge_track/bridge_test_observations.csv` appears exactly once in the corresponding Submission_Output, and that every predicted value falls within the domain defined in Requirement 7.7.
4. THE Repository SHALL provide a test asserting that no asset identifier appears in more than one split partition for either Asset_Class.
5. THE Repository SHALL provide unit tests for the Narrative_Generator that use a stubbed Bedrock_Client and include at least one case for each of the status values `ok`, `rejected_unsafe`, `rejected_no_uncertainty`, `unavailable`, `budget_exhausted`, and `insufficient_input`, each asserting the returned status value, the returned source indicator, and the number of stubbed invocations performed.
6. THE Repository SHALL provide unit tests for the Output_Validator asserting that each configured Forbidden_Claim phrase is detected inside a surrounding sentence and in mixed letter case, that the matched phrase is reported, and that text containing no Forbidden_Claim and at least one uncertainty expression is reported as passing.
7. THE Repository SHALL provide a property-based test asserting that for every generated Prediction_Context of either Asset_Class, the Fallback_Narrative contains no configured Forbidden_Claim in any letter case and contains at least one configured uncertainty expression.
8. THE Repository SHALL provide a property-based test asserting that for every generated Prediction_Context, two consecutive Narrative_Generator calls with an unchanged Prediction_Context, model identifier, and prompt version identifier produce exactly one stubbed Bedrock_Client invocation, return identical narrative text, and return a source indicator of `cache` on the second call.
9. THE Repository SHALL provide a property-based test asserting that the Narrative_Cache key is identical for two Prediction_Contexts whose canonical serialized forms are equal, including contexts whose numeric fields differ only beyond the 6-decimal-place canonicalization defined in Requirement 16.1, and differs for two Prediction_Contexts whose canonical forms differ in any included field.
10. THE Repository SHALL generate each Prediction_Context used by the property-based tests with an Asset_Class drawn from `bridge` and `pavement`, condition values within the range valid for that Asset_Class, a deterioration probability from 0.0 to 1.0, a prediction interval lower bound not greater than its upper bound, a risk score from 0.0 to 100.0, a priority tier drawn from the configured tier values, and between 0 and 20 contributing factors, and SHALL execute at least 100 generated examples per property-based test.
11. THE Repository SHALL provide a test over the Synth_Output asserting that no IAM policy statement combines an `Effect` value of `Allow` with an `Action` value of `*` or an `Action` list containing `*` and a `Resource` value of `*` or a `Resource` list containing `*`, failing with a message naming each offending logical resource identifier.
12. THE Repository SHALL provide an integration test that invokes the Primary_Model once with a fixed Prediction_Context within the configured request timeout and asserts that the returned text contains no configured Forbidden_Claim in any letter case and contains at least one configured uncertainty expression, without asserting exact narrative text.
13. IF no AWS credentials resolve or the Primary_Model invocation returns an access denial, THEN THE integration test SHALL report a skipped outcome naming the reason and SHALL report no failure.
14. THE `.github/workflows/ci.yml` file SHALL run the IaC synthesis step, the Synth_Output assertion test, and the Python unit and property-based tests on every push and pull request, SHALL fail the workflow when any of those steps exits with a non-zero status, and SHALL configure no AWS credentials for the job.

### Requirement 25: Token Budget, Batch Generation, and Monitoring [P2]

**User Story:** As a project maintainer, I want a ceiling on model usage and basic operational visibility, so that dashboard browsing cannot produce unbounded charges.

#### Acceptance Criteria

1. WHEN a Bedrock invocation returns token counts, THE Narrative_Generator SHALL add the reported input and output token counts to the per-session cumulative counters held in the Streamlit session state of the requesting browser session, initializing each counter to zero when that session first requests a narrative.
2. IF the sum of the session cumulative output token count and the per-invocation maximum output token value exceeds the per-session cumulative maximum output token value, or the sum of the session cumulative input token count and the estimated input token count of the prepared prompt exceeds the per-session cumulative maximum input token value, THEN THE Narrative_Generator SHALL perform no Bedrock invocation and SHALL return the Fallback_Narrative with a status value of `budget_exhausted` and a source indicator of `fallback`.
3. WHEN the session cumulative output token count first reaches or exceeds 80 percent of the per-session cumulative maximum output token value, THE Narrative_Panel SHALL display, at most once per dashboard session, a message reporting the consumed and remaining output token counts.
4. WHEN a planner activates the batch narrative control on a prioritization view, THE Dashboard SHALL generate narratives for the currently filtered assets in descending priority rank order up to the configured batch limit whose default is 25, SHALL update a progress indicator reporting completed count and total count, SHALL continue through the remaining assets when any single asset returns a status value other than `ok`, and SHALL report the count generated and the count skipped.
5. WHILE a batch narrative operation is in progress, THE Dashboard SHALL display a cancel control that halts the operation before the next Bedrock invocation and retains every narrative already generated in the Narrative_Cache.
6. IF a planner activates the batch narrative control while the current filter selection contains zero assets, THEN THE Dashboard SHALL display a message stating that no assets match the current filters and SHALL perform no Bedrock invocation.
7. WHEN at least 60 seconds have elapsed since the previous metric publication attempt and at least one counter value has changed, THE Narrative_Generator SHALL publish the cumulative input token count, cumulative output token count, invocation count, cache hit count, and failure count to CloudWatch under the Metric_Namespace named in the Bedrock_Config in a single call, and SHALL reset the per-interval accumulators.
8. IF a CloudWatch metric publication call fails or is denied, THEN THE Narrative_Generator SHALL retain the unpublished counter values for the next interval, SHALL record the failure once per dashboard session, and SHALL continue returning narratives without an error state in the Narrative_Panel.
9. THE IaC_Stack SHALL set the retention period of the Hosting_Service application log group to 30 days.
10. THE IaC_Stack SHALL define one CloudWatch alarm on the Hosting_Service 5xx response count metric using the Sum statistic over a 300 second period that enters ALARM state when the evaluated value exceeds 10 for 2 consecutive periods and treats a period with no published datapoint as not breaching.
11. WHERE the Deploy_Config supplies an alarm notification topic ARN, THE IaC_Stack SHALL attach that topic as the alarm action and SHALL emit a stack output naming it, and WHERE no topic ARN is supplied, THE IaC_Stack SHALL define the alarm with no notification action and SHALL emit a stack output naming the alarm, the metric it evaluates, and its threshold.
12. IF the Deploy_Profile is denied creation of a CloudWatch metric alarm, THEN THE IaC_Stack SHALL omit the alarm, SHALL provision the log group retention setting and the Hosting_Service unchanged, and THE Preflight_Checker SHALL record a `monitoring_create` outcome of `unavailable` naming the denied action.

### Requirement 26: Model Validation Metrics and Reporting [P0]

**User Story:** As a challenge evaluator, I want each model's accuracy stated in checkable metrics and in percentages a non-technical reader can follow, so that I can judge whether the predictions are worth acting on.

#### Acceptance Criteria

1. WHEN a regression model completes evaluation on the held-out partition defined by Requirement 6, THE Model_Validator SHALL compute R_Squared for the bridge next-rating regression and for the pavement next-IRI regression, and SHALL report each as a decimal value and as a percentage of variance explained rounded to 1 decimal place.
2. THE Model_Validator SHALL compute Adjusted_R_Squared for each regression model from the model feature count and the evaluation row count, and SHALL report it alongside R_Squared.
3. THE Model_Validator SHALL report the RMSE and MAE values already required by Requirement 3.3 for the `pavement` Asset_Class and the equivalent existing bridge regression RMSE and MAE values, and SHALL read those values from the existing metrics outputs named in Requirement 3.7 and from the bridge regression metrics output rather than recomputing them.
4. THE Model_Validator SHALL compute MAPE for each regression model over the evaluation observations whose true value is at or above the MAPE_Floor configured for that Asset_Class, and SHALL exclude from the MAPE computation every observation whose true value is below that floor, because MAPE is undefined at a true value of 0 and grows without bound as the true value approaches 0 while pavement IRI values can be low and NBI ratings can be 0.
5. WHEN the Model_Validator reports MAPE, THE Model_Validator SHALL report the configured MAPE_Floor value, the count of evaluation observations excluded by that floor, and the count of observations the reported MAPE was computed on.
6. THE Model_Validator SHALL compute the Within_Tolerance_Percentage for each regression model, using an absolute error tolerance of 1.0 NBI rating point for the `bridge` Asset_Class and the configured IRI tolerance for the `pavement` Asset_Class, and SHALL report the tolerance value applied together with the percentage rounded to 1 decimal place.
7. THE Model_Validator SHALL compute Interval_Coverage for each regression model from the prediction intervals required by Requirement 3.5 for pavement and by the equivalent bridge interval output, and SHALL report the empirical coverage percentage, the stated nominal coverage level, and the signed difference between them, so that a nominal 90 percent interval covering 62 percent of actual values is visible as a finding.
8. THE Model_Validator SHALL report the AUC-ROC, PR-AUC, and F1 values already required by Requirement 4.2 and Requirement 4.9 for the pavement `iri_increase_ge_10` classifier and the equivalent existing values for the bridge deterioration classifier, reading them from those existing metrics outputs rather than recomputing them.
9. THE Model_Validator SHALL compute balanced accuracy, precision, recall, and specificity for each classification model at the decision threshold selected under Requirement 4.5, and SHALL report the threshold value each was computed at.
10. THE Model_Validator SHALL compute the Brier score for each classification model on the evaluation partition and SHALL report it together with the calibration summary already required by Requirement 4.7.
11. THE Model_Validator SHALL report a confusion matrix for each classification model at the selected decision threshold, containing the true positive, false positive, true negative, and false negative counts and the same four cells expressed as percentages of their own row total rounded to 1 decimal place.
12. THE Model_Validator SHALL compute the Baseline_Lift_Percentage of each classification model over the Majority_Class_Baseline and over the Persistence_Baseline on the evaluation partition, where the Persistence_Baseline for a classification outcome predicts that the condition remains unchanged, and SHALL report the model metric value, each baseline metric value, and each lift percentage.
13. WHEN the Model_Validator reports a metric, THE Model_Validator SHALL report alongside it the evaluation row count that metric was computed on.
14. WHEN validation completes for an Asset_Class, THE Model_Validator SHALL write the Metrics_Report for that Asset_Class as a machine-readable file under `outputs/reports/`, being `outputs/reports/model_validation_bridge.json` for `bridge` and `outputs/reports/model_validation_pavement.json` for `pavement`.
15. THE Model_Validator SHALL write into each Metrics_Report a one-sentence plain-language interpretation accompanying R_Squared, the Within_Tolerance_Percentage, and the Interval_Coverage percentage, each phrased for a reader with no statistical training, stating for R_Squared the share of condition variation the model accounts for, for the Within_Tolerance_Percentage the share of predictions landing within the stated tolerance of the recorded value, and for Interval_Coverage how often the recorded value fell inside the stated range.
16. IF a metric cannot be computed, covering MAPE when every evaluation true value falls below the MAPE_Floor, R_Squared when the evaluation partition holds fewer than 2 distinct true values, Interval_Coverage when no prediction interval is present, and a classification metric when the evaluation partition holds a single outcome class, THEN THE Model_Validator SHALL record that metric as unavailable with a Metric_Unavailable_Reason naming the condition, and SHALL emit no numeric value for that metric.
17. THE Model_Validator SHALL disaggregate every metric defined in criteria 1 through 12 by the groups already required by Requirement 18.6, being county, functional class, and asset subtype, and SHALL apply the low-confidence labelling rule defined in Requirement 18.7 to each group.
18. WHEN the Pipeline_Command runs, THE Repository SHALL execute the Model_Validator for both Asset_Classes after model evaluation and SHALL record the Metrics_Report paths in `outputs/reports/pipeline_run.json` as required by Requirement 9.4.

### Requirement 27: Model Validation Dashboard View [P1]

**User Story:** As a judge watching the demo, I want the validation metrics on screen, so that I can see the accuracy evidence without opening a JSON file.

#### Acceptance Criteria

1. THE Repository SHALL register the existing module `src/dashboard/pages/model_validation.py` as the Model_Validation_View in the `src/dashboard/app.py` navigation, extending the existing navigation from seven pages to eight pages, retaining the existing seven pages and their existing order as required by Requirement 8.8, and satisfying the registration outcome that Requirement 9.10 requires for that module.
2. THE Model_Validation_View SHALL display a metrics panel per Asset_Class showing, for the regression model, R_Squared expressed as a percentage of variance explained, the Within_Tolerance_Percentage with the tolerance value applied, RMSE, MAE, and the Interval_Coverage percentage with its nominal coverage level.
3. THE Model_Validation_View SHALL display a metrics panel per Asset_Class showing, for the classification model, AUC-ROC, PR-AUC, F1, balanced accuracy, and the confusion matrix with both the counts and the row-normalized percentages defined in Requirement 26.11.
4. THE Model_Validation_View SHALL display a predicted-versus-actual scatter plot per regression model with a reference diagonal line marking exact agreement, an axis title with units on each axis, and the plotted record count stated.
5. THE Model_Validation_View SHALL display the residual distribution per regression model, where a residual is the actual value minus the predicted value, with the residual unit stated on the value axis.
6. THE Model_Validation_View SHALL display an ROC curve and a precision-recall curve per classification model, each drawn with its baseline reference line, being the diagonal chance line for the ROC curve and the positive-class prevalence line for the precision-recall curve.
7. THE Model_Validation_View SHALL display a calibration plot per classification model comparing the predicted probability deciles against the observed positive rate in each decile, using the calibration summary required by Requirement 4.7.
8. THE Model_Validation_View SHALL state the Baseline_Lift_Percentage of each model over the Persistence_Baseline as a percentage improvement, naming the metric the improvement is measured on and stating both the model value and the baseline value.
9. THE Model_Validation_View SHALL display the plain-language interpretations written by the Model_Validator under Requirement 26.15 adjacent to the R_Squared, Within_Tolerance_Percentage, and Interval_Coverage values.
10. WHEN the Model_Validation_View renders a chart or conveys a value through color, THE Model_Validation_View SHALL comply with the chart legibility and accessibility criteria defined in Requirement 12.4 through Requirement 12.8.
11. WHERE a metric is recorded in the Metrics_Report as unavailable, THE Model_Validation_View SHALL display that metric as unavailable together with its Metric_Unavailable_Reason.
12. IF a Metrics_Report file is absent when the Model_Validation_View loads, THEN THE Model_Validation_View SHALL display a message naming the absent file and the command that produces it, SHALL render the panels for the Asset_Class whose report is present, and SHALL leave every other Dashboard view rendered without an error state, matching the missing-file behavior defined in Requirement 8.9.
13. THE Demo_Path defined in Requirement 12.1 SHALL include the Model_Validation_View, and `docs/demo_walkthrough.md` SHALL state the accuracy observation the viewer should expect on that view.

### Requirement 28: SageMaker Automatic Model Tuning [P2]

**User Story:** As a modeler, I want an optional managed hyperparameter search, so that I can improve predictive accuracy where the budget and permissions allow it without making the pipeline depend on it.

#### Acceptance Criteria

1. WHERE the Tuning_Config enable flag is set to true, THE Model_Tuner SHALL launch one Tuning_Job for each of the IRI_Regressor, the IRI_Classifier, the bridge next-rating regressor, and the bridge deterioration classifier, searching the gradient-boosting hyperparameters learning rate, number of leaves or maximum depth, minimum child samples, subsample fraction, column-sample fraction, L1 regularization term, and L2 regularization term over the ranges declared in the Tuning_Config.
2. THE Model_Tuner SHALL bound each Tuning_Job by the configured maximum total training job count, defaulting to 10 and constrained to the range 1 through 100, and by the configured maximum parallel training job count, defaulting to 2 and constrained to the range 1 through 10.
3. THE Model_Tuner SHALL set the Objective_Metric of each regressor Tuning_Job to the configured regression evaluation metric and the Objective_Metric of each classifier Tuning_Job to PR-AUC, because the positive-class prevalence of the deterioration outcomes is imbalanced as reported under Requirement 4.4.
4. WHEN the Preflight_Checker runs, THE Preflight_Checker SHALL perform a check named `sagemaker_training_create` that verifies whether the Deploy_Profile is permitted to create a SageMaker training job within 15 seconds, and SHALL record its outcome using the outcome vocabulary and the report file defined in Requirement 20.8, because training job creation permission is unverified for the workshop role while the SageMaker listing operation is reachable.
5. IF the `sagemaker_training_create` check reports a denial, a failure, or a timeout, THEN THE Preflight_Checker SHALL record an outcome of `unavailable` for that check with an explanatory message and SHALL exit with a zero status, consistent with Requirement 20.7.
6. IF a Tuning_Job cannot be created, is denied, or terminates in a failed state, THEN THE Model_Tuner SHALL train that model locally using the configured default hyperparameters, SHALL record in `outputs/reports/tuning_run.json` that the tuned path was skipped together with the reason, and THE Pipeline_Command SHALL continue through the remaining stages and exit with a zero status when those stages succeed.
7. WHERE the Tuning_Config enable flag is set to false or is absent, THE Model_Tuner SHALL create no Tuning_Job, THE Repository SHALL train every model with its configured default hyperparameters, and THE Pipeline_Command SHALL produce every output required by Requirements 3, 4, 7, and 26.
8. WHEN a Tuning_Job completes, THE Model_Tuner SHALL persist the Tuned_Hyperparameters of the best training job to a version-controlled configuration file under `configs/`, together with the model name, the Objective_Metric name, the Tuning_Job identifier, and the completion timestamp in UTC, so that a reviewer reproduces the tuned model by running the Pipeline_Command with that configuration and no Tuning_Job.
9. WHEN a Tuning_Job completes, THE Model_Tuner SHALL adopt the tuned model for that model name only where the Objective_Metric of the tuned model on the held-out partition defined by Requirement 6 improves on the Objective_Metric of the untuned model on that same partition, and SHALL retain the untuned model otherwise.
10. WHEN the Model_Tuner records an adoption decision, THE Model_Tuner SHALL write to `outputs/reports/tuning_run.json` the model name, the Objective_Metric name, the untuned metric value, the tuned metric value, the evaluation row count, and the adoption outcome expressed as `tuned` or `untuned`.
11. WHEN a Tuning_Job terminates, THE Model_Tuner SHALL record in `outputs/reports/tuning_run.json` the count of training jobs run, the total billable training time reported by SageMaker, the instance type used, and the resulting estimated cost derived from the price per instance-hour recorded in `docs/assumptions.md`.
12. THE `docs/cloud_learnings.md` file SHALL state the cumulative estimated tuning cost recorded under criterion 11 and SHALL state that tuning is optional to the submission.

### Requirement 29: Foundation Model Scope Disclosure and Numeric Precedence [P1]

**User Story:** As a challenge evaluator, I want the role of the foundation models stated exactly, so that the submission makes no accuracy claim its architecture cannot support.

#### Acceptance Criteria

1. THE `docs/limitations.md` file SHALL state that the Bedrock foundation models named in the Permitted_Model_Set generate explanatory narrative text only, that those models contribute nothing to any numeric prediction, and that every numeric prediction and every accuracy value reported under Requirement 26 derives from the gradient-boosting models and the survival models trained on the challenge data.
2. THE About_Methodology_Page SHALL state the same three facts as criterion 1, in plain language, on the same page that documents the Primary_Model and Fallback_Model identifiers under Requirement 17.7.
3. WHERE the Repository or the Dashboard states a predictive accuracy value, THE statement SHALL attribute that value to the trained models named in Requirements 3, 4, and 26, and SHALL confine every stated contribution of a Bedrock foundation model to narrative text generation, prompt construction, and briefing summarization.
4. THE `docs/limitations.md` file SHALL state that substituting any Permitted_Model_Set member for the Primary_Model or the Fallback_Model changes narrative wording, invocation cost, and invocation latency while leaving every value in every Submission_Output and every Metrics_Report unchanged.
5. WHERE a displayed narrative states a condition value, a probability, or an interval bound that differs from the corresponding value in the Prediction_Context, THE Dashboard SHALL treat the Prediction_Context value produced by the trained model as authoritative and SHALL display that value.
6. THE Narrative_Panel SHALL render the Numeric_Precedence statement as visible text adjacent to the source indicator required by Requirement 15.9, stating that where the narrative and the numeric prediction disagree the numeric prediction is authoritative.
7. THE About_Methodology_Page and the `docs/tools_and_resources.md` file SHALL state the Numeric_Precedence rule, extending the Bedrock disclosure already required by Requirement 18.10 and Requirement 18.11.
8. THE Repository SHALL provide a test asserting that the text required by criterion 1 is present in `docs/limitations.md` and that the text required by criterion 2 is present in the About_Methodology_Page source, failing with a message naming the absent statement.
