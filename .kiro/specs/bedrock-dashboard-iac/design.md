# Design Document — Pavement Asset Class, Submission Outputs, Bedrock Narratives, and IaC Deployment

## Overview

This design widens the existing bridge-only system into a two-asset-class decision-support system, adds the identifier-keyed challenge prediction outputs, adds validation-metric reporting for both asset classes, and adds the Bedrock narrative and AWS deployment layers.

The bridge pipeline is not rewritten. Every pavement component either imports an existing bridge module, parallels one with a documented divergence, or is genuinely new because bridges have no equivalent. Three existing bridge modules gain small additive changes (`src/models/split.py`, `src/dashboard/data_loader.py`, `src/dashboard/app.py`); no existing bridge module is restructured.

### What the P0 slice alone delivers

P0 is Requirements 1–9 and 26. Building only P0 yields a submission that is complete against every challenge deliverable:

| P0 output | File | Requirement |
| --- | --- | --- |
| Pavement clean table | `outputs/artifacts/pavement_clean.parquet` | 1.7 |
| Pavement features | `outputs/artifacts/pavement_features.parquet` | 2.11 |
| Next-IRI predictions with intervals | `outputs/predictions/pavement_predictions.csv` | 3.5, 3.6 |
| Deterioration probabilities | same file | 4.1 |
| Pavement work list | `outputs/predictions/prioritized_pavement.csv` | 5.4 |
| Split manifests, both asset classes | `outputs/reports/split_manifest_{bridge,pavement}.json` | 6.5 |
| **Challenge submission files** | `outputs/submission/{pavement,bridge}_predictions.csv` | 7.1, 7.3 |
| Accuracy evidence | `outputs/reports/model_validation_{bridge,pavement}.json` | 26.14 |
| Dashboard covering both asset classes | 9 registered pages | 8.1–8.9 |
| One-command reproduction | `make pipeline` | 9.1 |

P0 needs **no AWS account, no Bedrock, no container, and no new Python dependency**. Every P0 module runs against the pinned dependency set already declared in `pyproject.toml` (LightGBM, scikit-learn, pandas, pyarrow, shap, streamlit, pyyaml, joblib). The AWS surface (Requirements 13–17, 20–25) is entirely P1/P2 and is gated behind config enable flags that default to a state where the P0 pipeline and dashboard behave identically whether or not credentials resolve.

P1 adds the rubric-value layer: the validation dashboard view, executive summary, Bedrock narratives, cross-asset comparison, planner export, and the single CDK deployment. P2 (Requirements 25, 28) is designed but not built.

### Measured facts this design is built against

Every number below was measured from the repository, not assumed. Four of them change the design materially.

| Fact | Value | Design consequence |
| --- | --- | --- |
| Pavement history rows / columns | 135,234 / 27 | R1.8 verification is a hard gate, not a warning |
| Labeled rows | 7,836 | Above R3.9's 500-row floor; no provisional-metric path needed |
| Test rows to predict | 45,126 | Submission_Builder must resolve features for 45,126 ids |
| `iri_increase_ge_10` positives | **264 of 7,836 (3.37%)** | Drives every classifier decision — see Decision D3 |
| `iri_class_worsened` positives | 94 of 7,836 (1.20%) | Secondary classifier is low-confidence by R4.11 in every fold |
| Segments | 127,398 for 135,234 observations (mean 1.06) | — |
| `measurement_sequence` distribution | 1: 127,398 · 2: 7,342 · 3: 494 | — |
| **Labeled rows at sequence 1** | **7,342 of 7,836 (93.7%)** | Trend features are missing for 93.7% of training rows — see Decision D2 |
| `months_since_previous_measurement` null, labeled rows | 93.7% | Same |
| Persistence baseline on labeled rows | **MAE 6.99, RMSE 44.19** | A hard baseline to beat on MAE; `next_iri` median change is 0.0 |
| `iri` range | 24.0 – 2977.0; 2,893 rows > 400 | Squared-error objective would chase 2.1% of rows — see Decision D4 |
| `iri_change` range | −2874 to +630, median 0.0 | Extremes are resurfacing events, not measurement noise |
| `months_to_next_measurement` | median 12.0 (bridge cycle is 24) | Cross-asset horizon must be stated as 12 months, not equal |
| `faulting` null in labeled rows | 92.7% | Presence indicators (R2.7) carry real signal |
| `aadt` null | 26.9% overall, 1.8% in labeled rows | Traffic exposure term (R5.1) is viable on the scored set |
| Pavement location fields | **none** — no county, route, latitude, or longitude | R11.3 co-location cannot be met as written — see Open Question OQ-1 |
| Bridge classifier metrics in `training_report.json` | `null`, note "Metrics unavailable" | R26.8 has no file to read from — see Open Question OQ-2 |
| Node / CDK tooling | Node v20.17.0 present; `aws-cdk` absent | R20.2 local install into `infra/node_modules` is required, not optional |
| Bedrock reachability | Reachable; both default models listed | Primary/Fallback defaults in R22.14 are valid as written |
| CDK bootstrap, App Runner create, SageMaker create | **unverified** | Runtime-discovered per R20.7 and R20.9; never a build-time assumption |

## Architecture

### Two-asset-class pipeline

Bridge and pavement paths run independently through training and prediction, and converge at exactly four points: the split contract, the submission builder, the validation reporter, and the dashboard.

```mermaid
flowchart TD
    subgraph SRC["Source files"]
        PH["pavement_track/hpms_pavement_history_2021_2024.csv<br/>135,234 x 27"]
        PL["pavement_track/pavement_training_labels.csv<br/>7,836"]
        PT["pavement_track/pavement_test_observations.csv<br/>45,126"]
        PD["pavement_dashboard_diagnostics.csv (38)<br/>pavement_dashboard_schema.json"]
        BH["bridge_track/*.csv"]
    end

    subgraph LOAD["Load and curate"]
        PLD["src/pavement/data_loader.py<br/>PavementLoader — R1"]
        BLD["src/data_cleaner.py<br/>DataCleaner — EXISTING"]
        PH --> PLD
        PL --> PLD
        PT --> PLD
        PD --> PLD
        BH --> BLD
        PLD --> PCP["outputs/artifacts/pavement_clean.parquet"]
        PLD --> PCM["outputs/reports/pavement_column_manifest.json"]
        BLD --> BCP["outputs/artifacts/cleaned_train.parquet<br/>cleaned_test.parquet"]
    end

    subgraph FEAT["Features"]
        PFE["src/pavement/feature_engine.py<br/>PavementFeatureEngine — R2"]
        BFE["src/feature_engine.py<br/>FeatureEngine — EXISTING"]
        PCP --> PFE
        BCP --> BFE
        PFE --> PFP["outputs/artifacts/pavement_features.parquet"]
        PFE --> PFM["outputs/reports/pavement_feature_manifest.json"]
    end

    subgraph SPLIT["CONVERGENCE 1 — shared split contract"]
        SP["src/models/split.py — EXTENDED<br/>get_feature_columns(df, asset_class)<br/>create_train_val_split(group_col=...)<br/>R6"]
        PFP --> SP
        BFE --> SP
        SP --> SM["outputs/reports/split_manifest_bridge.json<br/>split_manifest_pavement.json"]
    end

    subgraph TRAIN["Training — parallel, not shared"]
        PR["src/pavement/models/regression.py<br/>IRIRegressor — LightGBM huber + quantiles<br/>R3"]
        PC["src/pavement/models/classification.py<br/>IRIClassifier — reuses DeteriorationClassifier<br/>R4"]
        BR["src/models/regression.py + ensemble.py<br/>EXISTING"]
        BC["src/models/classification.py<br/>EXISTING"]
        SP --> PR
        SP --> PC
        SP --> BR
        SP --> BC
    end

    subgraph PRED["Prediction and explanation"]
        PP["src/pavement/predict.py — R3.6, R4.1"]
        PX["src/pavement/explain.py<br/>wraps src/explainer.py ModelExplainer — R5.5"]
        BP["src/predict.py — EXISTING"]
        PR --> PP
        PC --> PP
        BR --> BP
        BC --> BP
        PP --> PX
        PP --> PPC["outputs/predictions/pavement_predictions.csv"]
        BP --> BPC["outputs/predictions/bridge_predictions.csv"]
        PR --> VP["outputs/artifacts/validation_predictions_pavement.parquet"]
        PC --> VP
        BR --> VB["outputs/artifacts/validation_predictions_bridge.parquet<br/>NEW emitter, additive"]
        BC --> VB
    end

    subgraph PRIO["Prioritization"]
        PZ["src/pavement/prioritization.py<br/>PavementRiskScorer — R5"]
        BZ["src/prioritization.py — EXISTING"]
        PPC --> PZ
        PX --> PZ
        PZ --> PZO["outputs/predictions/prioritized_pavement.csv<br/>outputs/reports/pavement_prioritization_summary.json"]
        BPC --> BZ
        BZ --> BZO["outputs/predictions/prioritized_bridges.csv"]
    end

    subgraph VAL["CONVERGENCE 2 — shared validator"]
        MV["src/models/validation_metrics.py<br/>ModelValidator — R26"]
        VP --> MV
        VB --> MV
        MV --> MVR["outputs/reports/model_validation_pavement.json<br/>model_validation_bridge.json"]
    end

    subgraph SUB["CONVERGENCE 3 — shared submission builder"]
        SB["src/submission/build.py<br/>SubmissionBuilder — R7"]
        PPC --> SB
        BPC --> SB
        PT --> SB
        BH --> SB
        SB --> SBO["outputs/submission/pavement_predictions.csv 45,126<br/>outputs/submission/bridge_predictions.csv<br/>outputs/reports/submission_verification.json"]
    end

    subgraph DASH["CONVERGENCE 4 — one dashboard"]
        AIO["src/dashboard/artifact_io.py<br/>local or S3 switch — R22.11"]
        DL["src/dashboard/data_loader.py — EXTENDED<br/>src/dashboard/pavement_loader.py — NEW"]
        APP["src/dashboard/app.py — page registry"]
        PZO --> AIO
        BZO --> AIO
        MVR --> AIO
        SBO --> AIO
        AIO --> DL --> APP
    end

    PIPE["src/pipeline.py — Pipeline_Command, R9<br/>outputs/reports/pipeline_run.json"]
    PIPE -.orchestrates.-> LOAD
    PIPE -.-> FEAT
    PIPE -.-> SPLIT
    PIPE -.-> TRAIN
    PIPE -.-> PRED
    PIPE -.-> PRIO
    PIPE -.-> VAL
    PIPE -.-> SUB
```

**Where the paths diverge.** Loading, feature engineering, model configuration, prediction, and prioritization are separate implementations. They must be: IRI is continuous and unbounded above with worse-is-higher; NBI ratings are discrete 0–9 with worse-is-lower. Every direction-sensitive computation carries an `asset_class` value in its output metadata (R2.10).

**Where they converge.** Four points, deliberately kept to four:

1. **Split contract** (`src/models/split.py`) — one module owns the label-derived exclusion list (R6.4) and the group-split mechanic, parameterised by asset class. One list, one place, no drift.
2. **Model validator** (`src/models/validation_metrics.py`) — one module computes every R26 metric for both asset classes from a single uniform input artifact.
3. **Submission builder** (`src/submission/build.py`) — one module writes both files with one verification routine.
4. **Dashboard** — one page registry, one artifact reader, shared chart/disclaimer/uncertainty components.

### AWS deployment and Bedrock narrative flow

```mermaid
flowchart LR
    subgraph LOCAL["Maintainer machine"]
        MK["make iac-bootstrap<br/>npm install --save-exact into infra/node_modules<br/>R20.2"]
        PF["make iac-preflight<br/>src/deploy/preflight.py<br/>R20.5-20.9"]
        BLD["make iac-deploy<br/>1 docker buildx --platform linux/amd64<br/>2 push :SHA7 and :latest to ECR<br/>3 cdk deploy -c imageTag=SHA7<br/>R20.11-20.13"]
        UP["make s3-sync-artifacts<br/>R22.10"]
        MK --> PF --> BLD
        PF --> PFR["outputs/reports/iac_preflight.json"]
    end

    subgraph STACK["infra/ — CDK TypeScript, DashboardStack"]
        ECR["Image_Repository<br/>aws_ecr.Repository<br/>scanOnPush, AES256<br/>keep 5 tagged, expire untagged 1d<br/>R20.10"]
        AR["Hosting_Service<br/>aws_apprunner.CfnService L1<br/>port 8501, 1 vCPU / 2 GB<br/>health /_stcore/health<br/>min 1 max 1 instance<br/>R20.14"]
        IR["Instance_Role<br/>trust tasks.apprunner.amazonaws.com<br/>R21.1-21.5"]
        ACR["Access_Role<br/>2 statements only<br/>R21.6"]
        S3["Artifact_Bucket<br/>create or reference<br/>R22.8-22.9"]
        LG["LogGroup 30d — R25.9"]
        ECR --> AR
        ACR --> AR
        IR --> AR
        AR --> LG
    end

    BLD --> ECR
    BLD --> AR
    UP --> S3
    S3 -. "s3:GetObject on 4 prefixes" .-> IR

    subgraph RUNTIME["Running container"]
        ST["Streamlit — src/dashboard/app.py<br/>S3_BUCKET, BEDROCK_ENABLED,<br/>BEDROCK_PRIMARY_MODEL_ID, BEDROCK_FALLBACK_MODEL_ID<br/>R20.15"]
        AIO2["artifact_io — S3 read, 3 attempts, 10s<br/>R22.11-22.12"]
        NP["Narrative_Panel<br/>narrative + Disclaimer + source + Numeric_Precedence<br/>R15.8-15.9, R29.6"]
        ST --> AIO2 --> S3
        ST --> NP
    end

    subgraph NARR["Narrative flow — src/bedrock/"]
        PCX["Prediction_Context<br/>from prioritized_*.csv + SHAP"]
        VAL0{"validate input<br/>R14.3"}
        CA{"Narrative_Cache<br/>in-process then file<br/>SHA-256 canonical key<br/>R16.1-16.3"}
        BUD{"Token_Budget<br/>R25.2"}
        CL["Bedrock_Client<br/>InvokeModel, 20s read / 5s conn<br/>3 retries expo+jitter, 90s ceiling<br/>Primary then Inference_Profile then Fallback<br/>R13"]
        OV["Output_Validator<br/>Forbidden_Claim scan + uncertainty check<br/>R15.2-15.7"]
        FB["Fallback_Narrative<br/>deterministic template<br/>R16.10-16.12"]
        NR["Narrative_Result<br/>status + source + tokens + words"]
        PCX --> VAL0
        VAL0 -- invalid --> NR
        VAL0 -- valid --> CA
        CA -- hit --> NR
        CA -- miss --> BUD
        BUD -- exhausted --> FB
        BUD -- ok --> CL
        CL -- ok --> OV
        CL -- unavailable --> FB
        OV -- pass --> NR
        OV -- fail --> FB
        FB --> OV2["Output_Validator on fallback<br/>R16.11"] --> NR
    end

    NP --> PCX
    NR --> NP
    IR -. "bedrock:InvokeModel on exactly 2 model ARNs" .-> CL
    IR -. "cloudwatch:PutMetricData scoped to Metric_Namespace" .-> CW["CloudWatch — R25.7, P2"]
```

Every arrow into Bedrock has a non-Bedrock exit. The dashboard renders completely with `BEDROCK_ENABLED=false`, with no credentials, with IAM denial, and with a Bedrock timeout — four distinct paths, all landing on `Fallback_Narrative`.

### Key Design Decisions

| # | Decision | Choice | Rationale |
| --- | --- | --- | --- |
| D1 | Pavement regression model family | **Single LightGBM `LGBMRegressor`**, not the bridge's LightGBM+XGBoost ensemble | The bridge ensemble buys RMSE 0.6195 → 0.6155, a 0.6% gain for double the training and serialization surface. On pavement the binding constraint is data structure, not model variance (see D2). One model halves the build, and `IRIRegressor` still parallels `RatingRegressionModel` so the code reads the same. Ensembling is the first thing to add if time allows. |
| D2 | Longitudinal trend features, given 93.7% of labeled rows are first-measurement | **Compute them per R2.5, feed them to the model, and rely on LightGBM's native NaN handling rather than imputing.** Add `n_prior_measurements` as an explicit feature so the model can learn the "no history" regime. Report trend-feature availability in the feature manifest. | R2.5/R2.6 require the features and require explicit missing values for first measurements. Imputing a trend for 93.7% of rows would inject a constant that the model reads as signal. LightGBM routes NaN down a learned default branch, which is the honest treatment. The design consequence is that **cross-sectional features (current IRI, distress, surface type, functional system, AADT) carry the model**, and `docs/limitations.md` must say so rather than claim a longitudinal model. |
| D3 | 3.37% positive-class imbalance (264 positives) | **Scaled positive-class objective weight**: LightGBM `scale_pos_weight = n_neg/n_pos` on the training partition (≈28.7), computed by the existing `src/models/classification.py::_compute_scale_pos_weight`. **Primary metric PR-AUC. Threshold = argmax F1 on the evaluation partition** via the existing `optimize_threshold()`. **Metrics reported as mean ± std over stratified 5-fold**, not a single split. | Of R4.6's four permitted treatments, this one is already implemented and unit-tested for bridges — zero new code, and the same treatment across both asset classes is easier to defend. Oversampling and undersampling both change row counts, which would corrupt the partition prevalence counts R4.4 requires to be reported; undersampling at 264 positives would discard ~96% of the data. Stratified 5-fold over 7,836 rows puts ~53 positives per fold, above R4.11's 30-positive low-confidence floor, so the spread is reportable rather than degenerate — whereas a single 70/30 split leaves ~79 positives in evaluation and a metric that moves several points on reseeding. R4.5's `argmax F1` is chosen over "minimum recall" because the requirements state no recall target, and F1 is already the reported at-threshold headline (R4.2). |
| D4 | IRI extreme values (2,893 rows > 400; max 2977) — R3.11 permits four treatments | **Robust regression objective: LightGBM `objective="huber"`, `alpha=25.0`** (IRI units). No exclusion, no winsorization, no target transform. | Exclusion would drop 130 of 7,836 labeled rows — scarcity is the dominant risk here and R3.9 sets a 500-row floor we should not walk toward. Winsorization at 400 caps the reachable prediction range, but 126 labeled rows have `next_iri > 400` (max 1733), so a capped model is wrong by construction for exactly the segments that matter most. A log transform reports predictions on a scale that cannot be compared like-for-like against the persistence baseline in IRI units, which R3.4 requires. Huber attacks the stated problem — extremes dominating a squared-error objective — without distorting the output scale. `alpha=25.0` sits above the interquartile range of `iri_change` (−1 to 0) and below the extreme tail, so ordinary year-to-year drift stays in the quadratic region. `iri_extreme_flag` stays available as both a feature and the partition key for R3.12's stratified metric pair. |
| D5 | Prediction-interval method for pavement | **LightGBM quantile regression, two extra fits at `alpha=0.05` and `0.95`, nominal 90% coverage**, mirroring `RatingRegressionModel._train_quantile_model` / `predict_quantiles`. Post-process: sort the pair so lower ≤ upper, clip lower at 0. | Already implemented and tested for bridges; same library, same call shape. Chosen over conformal calibration deliberately: R26.7 wants empirical-versus-nominal coverage surfaced as a finding, and quantile regression produces honest miscoverage where a conformal wrapper would make coverage true by construction and remove the finding. |
| D6 | Shared versus duplicated code | **Import unchanged**: `src/models/model_io.py`, `src/explainer.py::ModelExplainer`, `src/models/classification.py::{DeteriorationClassifier, _compute_scale_pos_weight, optimize_threshold}`, `src/prioritization.py::_min_max_normalize`, all four `src/dashboard/components/*`. **Extend in place** (additive only): `src/models/split.py` gains an `asset_class` parameter; `src/dashboard/data_loader.py` routes through a new `artifact_io`; `src/dashboard/app.py` gains page entries. **Duplicate deliberately**: `PavementLoader`, `PavementFeatureEngine`, `IRIRegressor`, `PavementRiskScorer`. | The duplicated four are the direction-sensitive ones — every line differs on IRI-versus-NBI polarity, unbounded-versus-0–9 range, and column names. Factoring them into a shared base would produce an abstraction whose every method needs an asset-class branch, which is worse code and a refactor of working bridge modules. The shared abstraction is drawn at exactly one place where duplication would be dangerous: the R6.4 label-derived exclusion list, where two copies would silently drift into leakage. |
| D7 | Dashboard page structure for pavement | **Two new pages** mirroring the two bridge pages one-to-one: `pavement_explorer.py` ↔ `bridge_explorer.py`, `pavement_priority.py` ↔ `priority_dashboard.py`. Not one combined asset-switcher page. | R8.3 and R8.4 specify a segment selector with IRI history and a filtered ranked list — the same two shapes the bridge pages already implement, so mirroring lets each new page start from a known-good file. A single page with an asset-class toggle would need a branch at every widget and would put R8.8's "retain existing bridge pages unchanged" at risk. |
| D8 | IaC tool | **AWS CDK TypeScript** — fixed by R20.1, no choice to make. Within CDK: **L1 `aws_apprunner.CfnService`**, not the alpha L2 construct. | R20.14 specifies health-check interval, timeout, thresholds, and a min-1/max-1 autoscaling configuration in exact detail. L1 exposes all of it directly and keeps `infra/package.json` to three exactly-pinned dependencies (`aws-cdk` 2.1137.0, `aws-cdk-lib` 2.265.0, `constructs` 10.8.1) with no `-alpha` package in the graph. Documented alternative for R23.10: Terraform, rejected because it is not installed on the host and would add a second toolchain. |
| D9 | Image build ownership | **`make iac-deploy` performs build + ECR push, then `cdk deploy -c imageTag=<sha7>`.** The stack consumes the tag; it does not build. | R20.11–20.13 require a specific ECR repository, a specific tag pair (`sha7` + `latest` on the same digest), a 1800-second build ceiling, and "publish no image tag for that attempt" on failure. CDK's `DockerImageAsset` publishes to the bootstrap assets repository, not ours, and `cdk-ecr-deployment` is a third-party construct. A shell step gives exact control of tag, platform, timeout, and exit code. **Flagged as a deviation**: R20.11 attributes the build to the IaC_Stack; this design attributes it to the deployment target that invokes the IaC_CLI. Recorded in `docs/iac_deployment.md`. |
| D10 | Local-versus-S3 artifact read switch | **One module, `src/dashboard/artifact_io.py`**, switching on the `S3_BUCKET` environment variable. Every loader in `data_loader.py` and `pavement_loader.py` calls it; no loader touches `Path` or `boto3` directly. | R22.11 makes the switch a per-file behavior across four prefixes and two asset classes. One chokepoint means the retry/timeout policy of R22.12 is written once. It also preserves the existing `PROJECT_ROOT`-relative resolution as the unset-variable branch, so the current local dashboard behavior is bit-for-bit unchanged. |
| D11 | Pavement risk score scale | **0–100** per R5.1, with pavement tier boundaries at 80/60/35 in a new `pavement:` block in `configs/prioritization.yaml`. Bridge stays on its existing 0–1 scale with 0.80/0.60/0.35. | R5.1 fixes 0.0–100.0 for pavement; R5.2 requires the same tier *vocabulary* (Critical/High/Medium/Low), not the same numbers. The two scales are 100× apart with identical relative boundaries, so tier assignment is comparable while raw scores are not. Consequence: R11.1's cross-asset comparison must normalize before plotting, and the Executive_Summary_View must compare tier counts, never raw scores. |
| D12 | Dependency pinning for R9.7 | Keep `pyproject.toml` ranges; add **`requirements.lock.txt`** (exact `==` pins, generated from the working `.venv`) and `make setup-locked`. Target Python 3.10, matching `requires-python`, `ruff target-version`, `mypy python_version`, `Dockerfile python:3.10-slim`, and CI. | R9.7 wants pinned versions and one command; converting `pyproject.toml` to `==` would break editable installs on any other interpreter and is a change to a working file for no gain. **No new Python dependency is required by this design** — `boto3`, `pyyaml`, `hypothesis` are already declared. All new code targets 3.10 (`from __future__ import annotations`, no PEP 695 syntax), matching every existing module. |
| D13 | Resolving `pavement_dashboard_diagnostics.csv` DROP rows against Requirements 2 and 5 | **`dashboard_decision` governs the display and raw-pass-through boundary, not derivation.** DROP columns may be read as derivation sources; they may not appear as displayed fields or be fed raw to a model where a derived equivalent exists. | The diagnostics file marks `iri`, `aadt`, `measurement_sequence`, `months_since_previous_measurement`, and `iri_date_is_fallback` as DROP, yet R2.1 derives `current_iri` from `iri`, R2.5 needs `measurement_sequence` and `months_since_previous_measurement`, R2.8 and R5.1 need `aadt`, and R1.6 explicitly requires retaining `iri_date_is_fallback`. R1.6 overriding a DROP row is itself evidence that the requirements treat DROP as a display rule. Under this reading the KEEP set is exactly the derived/curated field set in `pavement_dashboard_schema.json`, which is consistent. **Flagged**: R1.3's literal wording ("exclude every DROP column from modeling inputs") conflicts with R2.5/R2.8/R5.1. See Open Question OQ-3. |

### Open questions and requirement-satisfaction gaps

These are flagged rather than papered over. Each names what is missing and what the design does in the meantime.

**OQ-1 — R11.3 / R11.4 co-location cannot be satisfied at county or route granularity.** The pavement source has no county, route, latitude, or longitude column. All 27 columns were checked. Bridges have `county` (3 values) and `approx_latitude`/`approx_longitude`; pavement has neither, and no HPMS-to-route crosswalk exists in the repository.

Design response: use **functional-class corridor** as the documented spatial granularity, crosswalking NBI `bridge_functional_class_desc` to HPMS `functional_system` (1 Interstate, 2 Other Freeway/Expressway, 3 Other Principal Arterial, 4 Minor Arterial, 5 Major Collector, 6 Minor Collector, 7 Local; rural "COLLECTOR" maps to 5 and is flagged as an approximation). The Cross_Asset_View states that this is a functional-class comparison, not a geographic one, and reports the county-granularity result as unavailable with the reason. 1,131 bridge inventory rows carry functional class `0`/`-1`/`-2` with a null description; these are excluded and counted per R11.5.

This is a **partial satisfaction of R11.3**, which names "county or route corridor". Closing it fully requires a pavement-segment-to-county or segment-to-route crosswalk that is not available. R11 is P1, so the gap does not affect the P0 submission.

**OQ-2 — R26.8 has no bridge classification metrics file to read.** `outputs/reports/training_report.json` records `auc_roc`, `auc_pr`, `f1`, `prevalence`, `threshold`, and `confusion_matrix` as `null` with the note "Metrics unavailable — loaded from artifact without re-evaluation". R26.8 says to read these values "rather than recomputing them", but there is nothing to read.

Design response: the new `src/models/validation_predictions.py` emitter (see Components) recomputes bridge classification metrics once on the held-out partition and writes `outputs/reports/bridge_classification_metrics.json` in the same schema as `pavement_classification_metrics.json`. `ModelValidator` then reads that file, satisfying R26.8's intent (single source of truth, no recomputation inside the validator) while acknowledging the file must first be created. Bridge regression metrics *are* present in `training_report.json` (`regression_lgb.metrics.rmse` 0.6195, `mae` 0.4059, `r2` 0.6023) and are read from there per R26.3.

**OQ-3 — R1.3 versus R2.5 / R2.8 / R5.1.** Resolved by Decision D13 above, but the conflict is in the requirements text, not the design. If the intended reading is the literal one, then `aadt`-derived traffic exposure (R5.1), the AADT context features (R2.8), and the ordering keys for trend features (R2.5) all become unsatisfiable. The design proceeds on the display-boundary reading and records it in `docs/assumptions.md`.

**OQ-4 — R27.1's page arithmetic.** R27.1 says registering `model_validation.py` extends navigation "from seven pages to eight". But R8.1/8.3/8.4 also require pavement views, which are new registry entries. The design reads R27.1 as "model_validation is +1 relative to the seven pages registered today", and states the actual registry sizes explicitly: **P0 = 9 pages** (7 existing + Pavement Explorer + Pavement Priority); **P0+P1 = 12 pages** (+ Model Validation + Executive Summary + Cross-Asset Network). R8.8's requirement that the existing seven retain their order and behavior is honored in both.

**OQ-5 — Pavement county disaggregation (R26.17, R18.6).** Same root cause as OQ-1. `ModelValidator` records the pavement `county` disaggregation group as unavailable with `Metric_Unavailable_Reason: "no county field present in HPMS pavement source"` under R26.16's mechanism, and disaggregates pavement by `functional_system` and `surface_type` only.

**OQ-6 — Runtime-discovered AWS permissions.** CDK bootstrap state, App Runner creation, SageMaker training-job creation, CloudWatch alarm creation, and S3 bucket creation are all unverified for the workshop role. None is treated as a build-time assumption. Each is a named `Preflight_Checker` check whose denial produces an `unavailable` outcome and a zero exit status (R20.7), and a documented degraded path (R20.9, R25.12, R28.5).

## Components and Interfaces

Every signature below targets Python 3.10 with `from __future__ import annotations`, matching every existing module. The "Relation to bridge code" line states explicitly whether the component reuses, extends, parallels, or is new.

### C1 — Pavement_Loader

**Module**: `src/pavement/data_loader.py` · **Requirements**: 1.1–1.8 · **Tier**: P0
**Relation to bridge code**: Parallels `src/data_cleaner.py::DataCleaner`, much thinner. The bridge cleaner imputes, decodes categoricals, handles culverts, and validates rating ranges. None of that applies: the pavement source has 0 duplicate ids, 0 null `iri`, and 0 orphan identifiers, so R1 replaces all of it with one verification. Follows `DataCleaner`'s dataclass-config + `from_yaml` convention.

```python
@dataclass
class PavementLoadConfig:
    history_path: str = "pavement_track/hpms_pavement_history_2021_2024.csv"
    labels_path: str = "pavement_track/pavement_training_labels.csv"
    test_path: str = "pavement_track/pavement_test_observations.csv"
    diagnostics_path: str = "pavement_dashboard_diagnostics.csv"
    schema_path: str = "pavement_dashboard_schema.json"
    expected_history_rows: int = 135_234
    expected_history_columns: int = 27
    expected_labeled_rows: int = 7_836
    expected_test_rows: int = 45_126
    output_parquet: str = "outputs/artifacts/pavement_clean.parquet"
    column_manifest: str = "outputs/reports/pavement_column_manifest.json"

    @classmethod
    def from_yaml(cls, path: str | Path) -> PavementLoadConfig: ...


@dataclass
class ColumnDecision:
    """One row of Pavement_Diagnostics. Satisfies R1.3, R1.4."""
    column: str
    dashboard_decision: str      # "KEEP" | "DROP"
    role: str                    # identifier | current_condition | asset_context
                                 # | prediction_target | data_quality | context
    retained: bool               # dashboard_decision == "KEEP"


@dataclass
class PavementLoadReport:
    """Written to outputs/reports/pavement_column_manifest.json. R1.4, R1.8."""
    history_rows: int
    history_columns: int
    labeled_rows: int
    test_rows: int
    unlabeled_rows: int
    duplicate_observation_ids: int
    retained_columns: list[ColumnDecision]
    dropped_columns: list[ColumnDecision]
    derivation_source_columns: list[str]   # DROP columns read as sources — D13
    verification_passed: bool
    verification_failures: list[str]       # "history_rows: measured 135233, expected 135234"


class PavementLoader:
    def __init__(self, config: PavementLoadConfig) -> None: ...

    def read_history(self) -> pd.DataFrame:
        """Read all 135,234 rows and all 27 columns before any selection. R1.1.
        Reads iri_value_type with dtype='string' (mixed types in source). R1.5.
        challenge_segment_id and pavement_observation_id read as dtype='string'
        so R7.8 identifier fidelity holds end to end."""

    def read_labels(self) -> pd.DataFrame: ...
    def read_test_observations(self) -> pd.DataFrame: ...

    def read_column_decisions(self) -> list[ColumnDecision]:
        """Parse Pavement_Diagnostics. Retention is read, never recomputed. R1.3."""

    def join_labels(self, history: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
        """Left join on pavement_observation_id retaining every history row.
        Adds is_labeled: bool. R1.2."""

    def verify(self, df: pd.DataFrame) -> PavementLoadReport:
        """Assert 135,234 rows, unique ids, 7,836 next_iri labels. R1.8."""

    def load(self) -> tuple[pd.DataFrame, PavementLoadReport]:
        """Full pipeline. Writes pavement_clean.parquet and the column manifest.
        Raises SystemExit(1) with measured-vs-expected text if verify fails. R1.7, R1.8."""


def main() -> None:
    """CLI: python -m src.pavement.data_loader [--config configs/pavement.yaml]"""
```

**Design note.** `pavement_clean.parquet` holds the **full joined table** — all 27 source columns plus the 6 non-key label columns plus `is_labeled` — not just KEEP columns. Retention is metadata in the manifest and is enforced at the two boundaries where R1.3 matters: model feature selection (C7) and dashboard display (C15). This is Decision D13; it is what makes R2.5, R2.8, and R5.1 buildable while `iri`, `aadt`, and `measurement_sequence` remain DROP in the diagnostics file. `iri_date_is_fallback` is retained in the loaded table under R1.6's explicit override.

### C2 — Pavement_Feature_Engine

**Module**: `src/pavement/feature_engine.py` · **Requirements**: 2.1–2.11 · **Tier**: P0
**Relation to bridge code**: Parallels `src/feature_engine.py::FeatureEngine` — same `FeatureConfig`/`from_yaml`/`feature_toggles` shape, same one-method-per-feature-family structure, same `engineer()` terminal method. `compute_trend_features` is the direct analogue of `compute_rate_of_change`, including its group-then-sort-then-diff mechanic.

```python
@dataclass
class PavementFeatureConfig:
    iri_good_below: float = 95.0            # from Pavement_Schema iri_thresholds
    iri_poor_above: float = 170.0
    iri_extreme_low: float = 0.0            # R2.4 inclusive range 0-400
    iri_extreme_high: float = 400.0
    near_poor_window: float = 15.0          # R2.3
    feature_toggles: dict[str, bool] = field(default_factory=lambda: {
        "condition_class": True, "trend_features": True, "distress_features": True,
        "context_features": True, "interaction_features": True,
    })

    @classmethod
    def from_yaml(cls, path: str | Path) -> PavementFeatureConfig: ...
    @classmethod
    def from_schema(cls, schema_path: str | Path) -> PavementFeatureConfig:
        """Read iri_thresholds from pavement_dashboard_schema.json. R2.2."""


class PavementFeatureEngine:
    def __init__(self, config: PavementFeatureConfig) -> None: ...

    def compute_condition_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """current_iri from iri (R2.1); current_condition Good/Fair/Poor with
        Good < 95, Fair 95-170 inclusive, Poor > 170 (R2.2);
        current_condition_ord 0/1/2; distance_to_poor = 170 - current_iri (R2.3);
        near_poor = 0 < distance_to_poor <= 15 (R2.3);
        iri_extreme_flag = current_iri outside [0, 400] (R2.4)."""

    def compute_trend_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Sort by challenge_segment_id asc, measurement_sequence asc (R2.5).
        Within each segment: iri_change_prev, iri_change_per_month
        (= iri_change_prev / months_since_previous_measurement),
        iri_change_per_month_mean (expanding mean over observed history),
        n_prior_measurements.
        First observation of a segment: every trend feature is pd.NA,
        n_prior_measurements = 0 (R2.6).
        MEASURED: 93.7% of labeled rows and 83.7% of test rows are first
        measurements, so these columns are mostly NA by construction. Left as NA
        for LightGBM's learned default branch — Decision D2."""

    def compute_distress_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """cracking_percent, rutting, faulting each paired with a
        *_present: bool indicator distinguishing a recorded 0 from a missing
        measurement (R2.7). Also distress_measures_missing: int (0-3), consumed
        by R8.6. MEASURED nulls in labeled rows: faulting 92.7%, rutting 9.1%,
        cracking_percent 0.01%."""

    def compute_context_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """source_year; surface_type, functional_system, maintenance_operations as
        pd.Categorical with an explicit "__missing__" category (R2.8);
        aadt, aadt_log = log1p(aadt), aadt_single_unit, aadt_combination,
        truck_share = (single_unit + combination) / aadt;
        pavement_age = source_year - year_last_construction with
        pavement_age_present, years_since_improvement with
        years_since_improvement_present."""

    def compute_interaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """iri_x_aadt_log = current_iri * aadt_log (parallels the bridge
        condition_x_age / aadt_log_x_age pair);
        iri_x_prior_count = current_iri * n_prior_measurements."""

    def engineer(self, df: pd.DataFrame) -> tuple[pd.DataFrame, FeatureManifest]:
        """Full pipeline. Sets asset_class = "pavement" on every row (R2.10).
        Writes pavement_features.parquet and pavement_feature_manifest.json (R2.11)."""


@dataclass
class FeatureManifest:
    """outputs/reports/pavement_feature_manifest.json. R2.11."""
    asset_class: str                                  # "pavement"
    features: list[dict[str, str]]                    # {name, dtype, family, role}
    feature_count: int
    row_count: int
    non_null_fraction: dict[str, float]               # exposes the D2 trend sparsity
    iri_thresholds: dict[str, float]
    generated_at_utc: str
```

**R2.9 / R2.10 direction handling.** `docs/limitations.md` and the About_Methodology_Page state that IRI is inverted relative to NBI ratings. Every component that computes a worsening comparison reads its direction from one module-level constant per asset class and writes `asset_class` into its output metadata:

```python
# src/pavement/direction.py  (new, 12 lines) — R2.9, R2.10
ASSET_CLASS = "pavement"
WORSE_IS_HIGHER = True       # bridge equivalent is False

def is_worsening(before: float, after: float) -> bool: ...
def describe_condition_delta(before: float, after: float) -> str: ...
```

### C3 — IRI_Regressor

**Module**: `src/pavement/models/regression.py` · **Requirements**: 3.1–3.12 · **Tier**: P0
**Relation to bridge code**: Parallels `src/models/regression.py::RatingRegressionModel` — same `__init__(params, config_path)` shape, same `train`/`predict`/`_train_quantile_model`/`predict_quantiles` method set. Diverges in three places: `objective="huber"` instead of the bridge's L2 (Decision D4), clip to `[0, ∞)` instead of `clip_predictions(0, 9)`, and the extra R3.10–R3.12 extreme-value reporting.

```python
IRI_MODEL_NAME = "pavement_iri_regressor"          # -> outputs/artifacts/*.joblib
IRI_QUANTILE_LOWER, IRI_QUANTILE_UPPER = 0.05, 0.95   # nominal 90% — Decision D5

DEFAULT_PARAMS = {
    "objective": "huber", "alpha": 25.0,           # R3.11 named treatment
    "metric": "mae", "n_estimators": 1000, "learning_rate": 0.05,
    "num_leaves": 63, "max_depth": 6, "min_child_samples": 20,
    "subsample": 0.8, "colsample_bytree": 0.8,
    "reg_alpha": 0.1, "reg_lambda": 1.0, "verbose": -1, "random_state": 42,
}


class IRIRegressor:
    def __init__(self, params: dict | None = None,
                 config_path: Path | None = None) -> None:
        """Reads configs/model_pavement_regression.yaml."""

    def train(self, X_train: pd.DataFrame, y_train: pd.Series,
              X_val: pd.DataFrame, y_val: pd.Series,
              early_stopping_rounds: int = 50) -> IRIRegressionMetrics:
        """Fits the huber point model plus the two quantile models.
        Trains on the 7,836 labeled observations only (R3.1)."""

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Continuous, non-negative: np.clip(raw, 0.0, None). R3.2."""

    def predict_quantiles(self, X: pd.DataFrame | np.ndarray
                          ) -> tuple[np.ndarray, np.ndarray]:
        """(lower, upper), element-wise sorted so lower <= upper, lower
        clipped at 0. R3.5."""

    def save(self, output_dir: str = "outputs/artifacts/") -> Path:
        """joblib payload via src.models.model_io.save_model — reused unchanged.
        Payload: {model, quantile_lower, quantile_upper, feature_names (ordered),
        params, library_versions: {lightgbm, sklearn, pandas, numpy},
        random_seed, asset_class}. R3.8."""

    @classmethod
    def load(cls, output_dir: str = "outputs/artifacts/") -> IRIRegressor: ...


def persistence_baseline(current_iri: pd.Series) -> np.ndarray:
    """Predicts next_iri = current_iri. R3.4.
    MEASURED on all 7,836 labeled rows: RMSE 44.19, MAE 6.99."""


def evaluate_regression(y_true, y_pred, y_lower, y_upper,
                        current_iri, iri_extreme_flag,
                        feature_count: int, random_seed: int
                        ) -> IRIRegressionMetrics:
    """Computes every value R3.3, R3.4, R3.7, R3.10, R3.12 require."""
```

`IRIRegressionMetrics` is serialized to `outputs/reports/pavement_regression_metrics.json` — schema in Data Models.

### C4 — IRI_Classifier

**Module**: `src/pavement/models/classification.py` · **Requirements**: 4.1–4.12 · **Tier**: P0
**Relation to bridge code**: **Reuses `src/models/classification.py::DeteriorationClassifier` unchanged** as the fitted estimator — it is already a generic binary LightGBM wrapper with `train`/`predict_proba`/`calibrate`. Also reuses `_compute_scale_pos_weight` (Decision D3) and `optimize_threshold` (R4.5) unchanged. `IRIClassifier` is a thin orchestrator adding the stratified k-fold reporting (R4.12), the calibration summary (R4.7), and the secondary `iri_class_worsened` fit (R4.8).

```python
PRIMARY_LABEL = "iri_increase_ge_10"        # 264 pos / 7,572 neg — 3.37%
SECONDARY_LABEL = "iri_class_worsened"      # 94 pos — 1.20%
CV_FOLDS = 5                                # ~53 positives per fold — Decision D3
THRESHOLD_CRITERION = "max_f1"              # R4.5
LOW_CONFIDENCE_MIN_POSITIVES = 30           # R4.11


class IRIClassifier:
    def __init__(self, params: dict | None = None,
                 config_path: Path | None = None) -> None:
        """Reads configs/model_pavement_classification.yaml.
        Sets scale_pos_weight from the training partition. R4.6."""

    def train(self, X_train, y_train, X_val, y_val) -> IRIClassificationMetrics: ...

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Positive-class probability in [0.0, 1.0]. R4.1."""

    def predict_with_confidence(self, X: pd.DataFrame
                                ) -> tuple[np.ndarray, np.ndarray]:
        """(probability, low_confidence_flag). Flag set when any model-required
        feature was missing and imputed for that row. R4.10."""

    def cross_validate(self, X: pd.DataFrame, y: pd.Series,
                       groups: pd.Series, folds: int = CV_FOLDS) -> CVMetrics:
        """StratifiedGroupKFold over the 7,836 labeled rows, grouped by
        challenge_segment_id so R6.1 holds inside every fold.
        Returns mean and std of AUC-ROC, PR-AUC, F1 per R4.12."""

    def calibration_summary(self, y_true, y_prob, deciles: int = 10
                            ) -> list[CalibrationBin]:
        """Predicted-probability decile vs observed positive rate. R4.7."""

    def save(self, output_dir: str = "outputs/artifacts/") -> Path: ...


@dataclass
class CalibrationBin:
    decile: int; lower_edge: float; upper_edge: float
    n: int; mean_predicted: float; observed_rate: float


@dataclass
class CVMetrics:
    folds: int
    auc_roc_mean: float; auc_roc_std: float
    pr_auc_mean: float;  pr_auc_std: float
    f1_mean: float;      f1_std: float
    per_fold_positive_counts: list[int]
    low_confidence: bool          # any fold below 30 positives — R4.11
```

**Why PR-AUC leads.** At 3.37% prevalence a classifier that predicts the negative class for all 7,836 rows scores 96.6% accuracy and an AUC-ROC that reads well above chance on small evaluation partitions. R4.2 makes PR-AUC the primary threshold-free metric; R4.3 forces accuracy to be labeled insufficient and displayed adjacent to the other three. Metrics are reported as mean ± std over 5 folds, never as a point estimate (R4.12), because 264 positives make a single split's PR-AUC move several points on reseeding. The secondary `iri_class_worsened` classifier at 94 positives yields ~19 positives per fold, below the 30-positive floor, so **every** metric it reports is labeled low-confidence under R4.11 — expected, not a defect.

### C5 — Pavement_Prioritizer and Pavement_Explainer

**Modules**: `src/pavement/prioritization.py`, `src/pavement/explain.py` · **Requirements**: 5.1–5.9 · **Tier**: P0
**Relation to bridge code**: `PavementRiskScorer` **duplicates** `src/prioritization.py::RiskScorer`'s structure (`compute_risk_score` → `assign_priority_tier` → `rank_*`) while importing its `_min_max_normalize` helper unchanged. Duplicated rather than shared because the bridge formula has six terms including a survival-hazard and a geographic-cluster term that pavement has no input for, and because the score scales differ (Decision D11). `PavementExplainer` **reuses `src/explainer.py::ModelExplainer` unchanged** — it is model-agnostic SHAP TreeExplainer — and adds only the top-5 emission and Feature_Label_Map substitution.

```python
# src/pavement/prioritization.py
@dataclass
class PavementRiskWeights:
    """configs/prioritization.yaml -> pavement.risk_weights. Must sum to 1.0."""
    predicted_iri: float = 0.30        # normalized predicted next_iri
    deterioration_prob: float = 0.35   # P(iri_increase_ge_10)
    condition_severity: float = 0.20   # Poor 1.0 / Fair 0.5 / Good 0.0
    aadt: float = 0.15                 # normalized log1p(aadt)


PAVEMENT_TIER_THRESHOLDS = {"Critical": 80.0, "High": 60.0, "Medium": 35.0}  # 0-100 — D11
PAVEMENT_TIERS = ("Critical", "High", "Medium", "Low")   # same vocabulary as bridge — R5.2


class PavementRiskScorer:
    def __init__(self, weights: PavementRiskWeights,
                 tier_thresholds: dict[str, float]) -> None: ...

    def compute_risk_score(self, predictions: pd.DataFrame) -> pd.Series:
        """0.0-100.0 inclusive. R5.1."""

    def assign_priority_tier(self, risk_scores: pd.Series) -> pd.Series:
        """R5.2."""

    def rank_segments(self, predictions: pd.DataFrame) -> pd.DataFrame:
        """Deterministic total order (R5.3): risk_score desc,
        then aadt desc with NaN filled to -1.0,
        then pavement_observation_id asc as text.
        The third key guarantees a total order, so repeated runs over identical
        inputs are byte-identical — the precondition for R7.10."""

    def export(self, ranked: pd.DataFrame, predictions_dir: str,
               reports_dir: str) -> tuple[Path, Path]:
        """Writes prioritized_pavement.csv (R5.4) and
        pavement_prioritization_summary.json (R5.9)."""


# src/pavement/explain.py
def load_feature_label_map(path: str) -> dict[str, str]:
    """Path comes from Bedrock_Config feature_label_map_path, not hardcoded. R14.12."""

def humanize(raw_name: str, label_map: dict[str, str]) -> str:
    """Mapped label, else raw_name.replace('_', ' '). R5.7, R14.12.
    Extends src/dashboard/components/charts.py::format_feature_name."""

def top_contributing_factors(model, X: pd.DataFrame, k: int = 5,
                             label_map: dict[str, str] | None = None,
                             ) -> list[list[ContributingFactor]]:
    """SHAP via ModelExplainer (R5.5); permutation importance fallback with the
    method named in the output (R5.6). Returns k factors of greatest absolute
    contribution with signed values, descending by |value|."""


@dataclass
class ContributingFactor:
    name: str             # humanized
    raw_name: str
    contribution: float   # signed
    method: str           # "shap" | "permutation_importance"
```

**R5.8 deferred-cost handling.** Any cost implication is a relative multiplier or index with its basis stated, never a dollar figure, unless a cited source exists in `docs/assumptions.md`. The existing `configs/prioritization.yaml` `scenario_simulator.cost_multiplier_per_cycle: 1.3` is such an index and is reused for pavement with the cycle length changed from 24 months to the measured pavement median of 12 months.

### C6 — Pavement prediction driver

**Module**: `src/pavement/predict.py` · **Requirements**: 3.6, 4.1, 4.10 · **Tier**: P0
**Relation to bridge code**: Parallels `src/predict.py::generate_predictions`, minus the ensemble-weighting and survival-hazard branches.

```python
def resolve_inference_features(identifiers: pd.Series,
                               features: pd.DataFrame,
                               feature_names: list[str]
                               ) -> tuple[pd.DataFrame, pd.Index]:
    """Left-join identifiers to pavement_features.parquet on
    pavement_observation_id, reindexed to feature_names in trained order.
    Returns (X, unresolved_index). R3.6."""


def generate_pavement_predictions(features_path: str, artifacts_dir: str,
                                  predictions_dir: str,
                                  identifiers: pd.Series | None = None,
                                  ) -> pd.DataFrame:
    """Scores every supplied id (defaults to all 45,126 test ids plus the
    7,836 labeled ids). Writes outputs/predictions/pavement_predictions.csv.
    Rows with missing required features are imputed, still receive a
    probability, and carry low_confidence = True. R4.10."""


def emit_validation_predictions(...) -> Path:
    """Writes outputs/artifacts/validation_predictions_pavement.parquet —
    the uniform artifact ModelValidator consumes. See C8."""
```

### C7 — Split_Builder (extension of an existing module)

**Module**: `src/models/split.py` (**extended in place, additive**) · **Requirements**: 6.1–6.7 · **Tier**: P0
**Relation to bridge code**: This is the one place the design factors out a shared abstraction instead of duplicating. Two copies of the label-derived exclusion list would drift, and drift here means silent leakage. `get_feature_columns` gains an `asset_class` parameter with a `"bridge"` default, so every existing call site keeps working unchanged.

```python
# Existing, unchanged:
_ID_COLUMNS, _TARGET_COLUMNS, _METADATA_COLUMNS, _LABEL_SUFFIX

# New:
_PAVEMENT_ID_COLUMNS = frozenset({"pavement_observation_id", "challenge_segment_id"})
_PAVEMENT_TARGET_COLUMNS = frozenset({
    "next_iri", "next_iri_class", "iri_change", "iri_increase_ge_10",
    "iri_class_worsened", "months_to_next_measurement",
})
_PAVEMENT_METADATA_COLUMNS = frozenset({
    "is_labeled", "asset_class", "current_condition", "iri_class", "iri_value_type",
})
# R6.4 requires one list covering both asset classes:
LABEL_DERIVED_COLUMNS = _TARGET_COLUMNS | _PAVEMENT_TARGET_COLUMNS

GROUP_COLUMN = {"bridge": "challenge_bridge_id", "pavement": "challenge_segment_id"}
SEQUENCE_COLUMN = {"bridge": "inspection_sequence", "pavement": "measurement_sequence"}


def get_feature_columns(df: pd.DataFrame, asset_class: str = "bridge") -> list[str]:
    """Signature-compatible with today's call sites. R6.4."""


def create_train_val_split(df, target_col, group_col="challenge_bridge_id",
                           val_fraction=0.3, random_state=42):
    """Unchanged. Pavement passes group_col="challenge_segment_id". R6.1."""


def write_split_manifest(asset_class: str, train_df: pd.DataFrame,
                         val_df: pd.DataFrame, label_cols: list[str],
                         random_seed: int, reports_dir: str) -> Path:
    """outputs/reports/split_manifest_{asset_class}.json. R6.5.
    Records partition names, asset and observation counts, label prevalence,
    and the seed."""


def assert_no_partition_overlap(asset_class: str, train_ids: pd.Series,
                                val_ids: pd.Series) -> None:
    """Raises SystemExit(1) naming up to 20 offending identifiers. R6.6."""
```

**Pavement split shape.** 7,342 labeled segments across 7,836 labeled observations; 5-fold `StratifiedGroupKFold` grouped by `challenge_segment_id` for classifier reporting (R4.12), plus a single 70/30 `GroupShuffleSplit(random_state=42)` — the same mechanic and seed the bridge side uses — for the held-out partition R3.3, R4.2, and R26 report on. R6.2's temporal ordering applies where a segment has more than one measurement (7,342 observations at sequence 2 and 494 at sequence 3, out of 135,234): later-sequence observations go to the evaluation partition.

### C8 — Model_Validator

**Module**: `src/models/validation_metrics.py` · **Requirements**: 26.1–26.18 · **Tier**: P0
**Relation to bridge code**: New shared component. Reuses `src/models/evaluation.py::{RegressionEvaluator, ClassificationEvaluator}` for the primitives it already implements and adds the R26-specific measures. Asset-class-agnostic by construction: it reads one uniform artifact per asset class and never imports a pavement or bridge module.

```python
VALIDATION_PREDICTIONS = {
    "bridge":   "outputs/artifacts/validation_predictions_bridge.parquet",
    "pavement": "outputs/artifacts/validation_predictions_pavement.parquet",
}
METRICS_REPORT = {
    "bridge":   "outputs/reports/model_validation_bridge.json",
    "pavement": "outputs/reports/model_validation_pavement.json",
}
TOLERANCE = {"bridge": 1.0}   # NBI rating points, fixed by R26.6
                              # pavement reads validation.iri_tolerance
LOW_CONFIDENCE_MIN_ROWS = 30  # R18.7


class ModelValidator:
    def __init__(self, asset_class: str, config_path: str) -> None:
        """Reads validation.mape_floor and validation.iri_tolerance from
        configs/prioritization.yaml."""

    # --- regression, R26.1-26.7 ---
    def r_squared(self, y_true, y_pred) -> MetricValue: ...
    def adjusted_r_squared(self, r2: float, n: int, p: int) -> MetricValue: ...
    def read_rmse_mae(self) -> dict[str, MetricValue]:
        """Reads, never recomputes (R26.3). Pavement:
        outputs/reports/pavement_regression_metrics.json. Bridge:
        outputs/reports/training_report.json -> regression_lgb.metrics
        (measured today: rmse 0.6195, mae 0.4059, r2 0.6023)."""
    def mape(self, y_true, y_pred, floor: float) -> MetricValue:
        """Excludes y_true < floor; reports floor, excluded count, included
        count. R26.4, R26.5."""
    def within_tolerance_pct(self, y_true, y_pred, tol: float) -> MetricValue: ...
    def interval_coverage(self, y_true, lower, upper,
                          nominal: float) -> MetricValue:
        """Empirical %, nominal %, signed difference. R26.7."""

    # --- classification, R26.8-26.12 ---
    def read_classification_headline(self) -> dict[str, MetricValue]:
        """R26.8. Pavement: pavement_classification_metrics.json.
        Bridge: bridge_classification_metrics.json — see OQ-2; this file does
        not exist today and is created by emit_validation_predictions()."""
    def threshold_metrics(self, y_true, y_prob, threshold: float
                          ) -> dict[str, MetricValue]:
        """Balanced accuracy, precision, recall, specificity. R26.9."""
    def brier_score(self, y_true, y_prob) -> MetricValue: ...
    def confusion_matrix(self, y_true, y_prob, threshold: float
                         ) -> ConfusionMatrix:
        """Counts plus row-normalized percentages to 1 dp. R26.11."""
    def baseline_lift(self, model_value: float, baseline_value: float,
                      baseline_name: str, metric_name: str) -> BaselineLift:
        """Majority_Class_Baseline and Persistence_Baseline. R26.12."""

    # --- assembly ---
    def disaggregate(self, df: pd.DataFrame, group_col: str
                     ) -> list[GroupMetrics]:
        """R26.17, R18.6, R18.7. Bridge groups: county, bridge_functional_class,
        is_culvert. Pavement groups: functional_system, surface_type.
        Pavement county is recorded unavailable — see OQ-5."""
    def plain_language(self, metric: str, value: float) -> str:
        """One sentence, no statistical vocabulary. R26.15."""
    def validate(self) -> MetricsReport:
        """Writes the Metrics_Report. R26.14."""


@dataclass
class MetricValue:
    """Every metric carries its row count and can be unavailable. R26.13, R26.16."""
    name: str
    value: float | None
    unit: str | None                     # "iri" | "rating_points" | "percent" | None
    evaluation_rows: int
    available: bool = True
    unavailable_reason: str | None = None   # Metric_Unavailable_Reason
    low_confidence: bool = False
    plain_language: str | None = None       # R26.15


def emit_validation_predictions(asset_class: str) -> tuple[Path, Path]:
    """NEW, additive to the bridge pipeline — does not modify it.

    Reproduces the held-out partition (GroupShuffleSplit, test_size=0.3,
    random_state=42 — identical to training and to the existing
    data_loader.load_validation_predictions), scores it with the saved
    artifacts, and writes:
      1. outputs/artifacts/validation_predictions_{asset_class}.parquet
      2. outputs/reports/{asset_class}_classification_metrics.json

    For bridge this lifts the split/score logic already living inside
    src/dashboard/data_loader.py::load_validation_predictions into a pipeline
    stage and adds the quantile intervals that function omits, which
    Interval_Coverage (R26.7) needs. It resolves OQ-2 by producing the bridge
    classification metrics file that training_report.json records as null."""
```

### C9 — Submission_Builder

**Module**: `src/submission/build.py` · **Requirements**: 7.1–7.11 · **Tier**: P0 — *the one requirement whose omission makes the submission incomplete*
**Relation to bridge code**: New shared component. Note the column renames it must perform: the existing `outputs/predictions/bridge_predictions.csv` uses `predicted_next_rating`, `deterioration_probability`, `prediction_interval_lower/upper`, but R7.3 mandates `predicted_next_lowest_applicable_rating` and `prob_deteriorated_next_inspection` in the submission file. The builder renames on write and leaves the existing prediction file untouched.

```python
@dataclass(frozen=True)
class SubmissionSpec:
    asset_class: str
    identifier_column: str
    evaluation_file: str
    output_file: str
    columns: tuple[str, ...]
    domains: dict[str, tuple[float, float]]
    source_column_map: dict[str, str]     # submission name -> prediction name


PAVEMENT_SPEC = SubmissionSpec(
    asset_class="pavement",
    identifier_column="pavement_observation_id",
    evaluation_file="pavement_track/pavement_test_observations.csv",
    output_file="outputs/submission/pavement_predictions.csv",
    columns=("pavement_observation_id", "predicted_next_iri",
             "prob_iri_increase_ge_10"),                        # R7.2
    domains={"predicted_next_iri": (0.0, float("inf")),
             "prob_iri_increase_ge_10": (0.0, 1.0)},            # R7.7
    source_column_map={"predicted_next_iri": "predicted_next_iri",
                       "prob_iri_increase_ge_10": "prob_iri_increase_ge_10"},
)

BRIDGE_SPEC = SubmissionSpec(
    asset_class="bridge",
    identifier_column="inspection_observation_id",
    evaluation_file="bridge_track/bridge_test_observations.csv",
    output_file="outputs/submission/bridge_predictions.csv",
    columns=("inspection_observation_id",
             "predicted_next_lowest_applicable_rating",
             "prob_deteriorated_next_inspection"),              # R7.3
    domains={"predicted_next_lowest_applicable_rating": (0.0, 9.0),
             "prob_deteriorated_next_inspection": (0.0, 1.0)},  # R7.7
    source_column_map={
        "predicted_next_lowest_applicable_rating": "predicted_next_rating",
        "prob_deteriorated_next_inspection": "deterioration_probability"},
)

FALLBACK = {                              # R7.9, documented, deterministic
    "pavement": {"predicted_next_iri": "current_iri (persistence)",
                 "prob_iri_increase_ge_10": 0.0337},   # measured prevalence
    "bridge":   {"predicted_next_lowest_applicable_rating":
                     "last known lowest_applicable_rating (persistence)",
                 "prob_deteriorated_next_inspection": "training prevalence"},
}


class SubmissionBuilder:
    def __init__(self, spec: SubmissionSpec) -> None: ...

    def read_required_identifiers(self) -> pd.Series:
        """dtype='string'. No numeric coercion anywhere in this class, so
        leading zeros survive. R7.8."""

    def assemble(self, predictions: pd.DataFrame
                 ) -> tuple[pd.DataFrame, int]:
        """Left-joins required identifiers to predictions. Returns
        (submission_frame, fallback_row_count). Applies FALLBACK and sets
        is_fallback for unresolvable identifiers, keeping them present. R7.9."""

    def clamp_domains(self, df: pd.DataFrame) -> pd.DataFrame:
        """R7.7."""

    def verify(self, df: pd.DataFrame) -> SubmissionVerification:
        """Row count == identifier count, identifier set equality, no
        duplicates. R7.4."""

    def write(self, df: pd.DataFrame) -> Path:
        """Byte-identical on repeat runs (R7.10): sort by identifier ascending
        as text, float_format="%.6f", index=False, lineterminator="\\n",
        no timestamp column inside the file."""

    def build(self, predictions: pd.DataFrame) -> SubmissionVerification:
        """Raises SystemExit(1) with per-class counts and up to 20 example
        identifiers on any discrepancy. R7.6."""


def build_all(reports_dir: str = "outputs/reports") -> Path:
    """Both specs, then writes submission_verification.json. R7.5.
    CLI: python -m src.submission.build   (documented in README per R7.11)"""
```

### C10 — Pipeline_Command

**Module**: `src/pipeline.py`, `Makefile` target `pipeline` · **Requirements**: 9.1–9.11 · **Tier**: P0
**Relation to bridge code**: New orchestrator wrapping the existing Makefile targets rather than replacing them. `make all` keeps working.

```python
@dataclass
class Stage:
    name: str
    command: list[str]              # python -m ... argv
    outputs: list[str]
    asset_class: str | None


STAGES: list[Stage] = [
    Stage("bridge_clean",        ["-m", "src.data_cleaner", ...], [...], "bridge"),
    Stage("bridge_features",     ["-m", "src.feature_engine"], [...], "bridge"),
    Stage("bridge_train",        ["-m", "src.models.regression"], [...], "bridge"),
    Stage("bridge_classify",     ["-m", "src.models.classification"], [...], "bridge"),
    Stage("bridge_predict",      ["-m", "src.predict"], [...], "bridge"),
    Stage("bridge_prioritize",   ["-m", "src.prioritization"], [...], "bridge"),
    Stage("pavement_load",       ["-m", "src.pavement.data_loader"], [...], "pavement"),
    Stage("pavement_features",   ["-m", "src.pavement.feature_engine"], [...], "pavement"),
    Stage("pavement_train",      ["-m", "src.pavement.models.regression"], [...], "pavement"),
    Stage("pavement_classify",   ["-m", "src.pavement.models.classification"], [...], "pavement"),
    Stage("pavement_predict",    ["-m", "src.pavement.predict"], [...], "pavement"),
    Stage("pavement_prioritize", ["-m", "src.pavement.prioritization"], [...], "pavement"),
    Stage("validate_bridge",     ["-m", "src.models.validation_metrics", "--asset", "bridge"], [...], "bridge"),
    Stage("validate_pavement",   ["-m", "src.models.validation_metrics", "--asset", "pavement"], [...], "pavement"),
    Stage("submission",          ["-m", "src.submission.build"], [...], None),
]


def run_pipeline(stages: list[Stage] = STAGES,
                 seeds_config: str = "configs/pipeline.yaml") -> int:
    """Sequential. On a non-zero stage status: names the failing stage, writes
    pipeline_run.json, returns non-zero. R9.1, R9.2.
    Seeds are read from configuration and recorded. R9.3."""


def write_pipeline_run(stage_results: list[StageResult],
                       seeds: dict[str, int]) -> Path:
    """outputs/reports/pipeline_run.json — stage name, UTC start/end, exit
    status, files written, plus the Metrics_Report paths R26.18 requires."""
```

**Makefile additions** (existing targets untouched):

```make
pipeline:            python -m src.pipeline
pavement-load:       python -m src.pavement.data_loader
pavement-features:   python -m src.pavement.feature_engine
pavement-train:      python -m src.pavement.models.regression && python -m src.pavement.models.classification
pavement-predict:    python -m src.pavement.predict
pavement-prioritize: python -m src.pavement.prioritization
validate:            python -m src.models.validation_metrics --asset bridge && python -m src.models.validation_metrics --asset pavement
submission:          python -m src.submission.build
setup-locked:        pip install -r requirements.lock.txt && pip install -e . --no-deps
iac-bootstrap:       cd infra && npm install
iac-preflight:       python -m src.deploy.preflight
iac-synth:           cd infra && ./node_modules/.bin/cdk synth
iac-diff:            cd infra && ./node_modules/.bin/cdk diff --profile default
iac-deploy:          scripts/iac_deploy.sh          # build, push, cdk deploy — D9
iac-destroy:         cd infra && ./node_modules/.bin/cdk destroy --profile default --force
s3-sync-artifacts:   python -m src.deploy.sync_artifacts
```

**R9.10 / R9.11 module resolution** — one outcome per unregistered module:

| Module | Outcome | Note |
| --- | --- | --- |
| `src/dashboard/pages/model_validation.py` | **Registered** as Model_Validation_View | R27.1. The 490-line file already renders accuracy metrics and reasonableness checks; it is extended to read the Metrics_Report and to add the pavement panel. |
| `src/dashboard/pages/network_overview.py` | **Retained, superseded** | Superseded by Executive_Summary_View (R10), which covers both asset classes where this page covers bridges only. README records module, superseding requirement, and successor. Retained rather than deleted because deletion is an irreversible change to working code for no requirement benefit. |
| `src/dashboard/pages/narrative.py` | **Retained, superseded** | Superseded by `docs/demo_walkthrough.md` (R12.1) plus Executive_Summary_View. README additionally records that this module predates and is unrelated to the Bedrock Narrative_Generator (`src/bedrock/narrative.py`), so a reviewer does not conflate them. If it is ever registered it must be renamed first. |

### C11 — Bedrock_Client

**Module**: `src/bedrock/client.py` · **Requirements**: 13.1–13.11 · **Tier**: P1
**Relation to bridge code**: Entirely new. No bridge equivalent.

```python
DEFAULT_REGION = "us-east-1"
DEFAULT_READ_TIMEOUT_S, READ_TIMEOUT_RANGE = 20, (5, 60)
CONNECT_TIMEOUT_S = 5
DEFAULT_RETRIES, RETRY_RANGE = 3, (0, 5)
TOTAL_ELAPSED_CEILING_S = 90

RETRYABLE = ("ThrottlingException", "TooManyRequestsException",
             "ServiceQuotaExceededException", "ReadTimeout")
MODEL_UNAVAILABLE = ("AccessDeniedException", "ResourceNotFoundException",
                     "ModelNotReadyException", "ModelTimeoutException")


@dataclass
class InvocationResult:
    status: str            # "ok" | "unavailable"
    model_id: str
    text: str
    input_tokens: int      # 0 when unreported — R13.7
    output_tokens: int
    attempts: int
    message: str | None    # last error type — R13.6, R13.10, R13.11


class BedrockClient:
    def __init__(self, config: BedrockConfig) -> None:
        """botocore Config(read_timeout, connect_timeout=5,
        retries={"max_attempts": 0}) — retry is owned here, not by botocore,
        so the R13.5 backoff schedule is exact. Credentials come only from the
        ambient chain (R13.8)."""

    def invoke(self, prompt: str, max_output_tokens: int,
               temperature: float = 0.2) -> InvocationResult:
        """Attempt ladder:
          1. Primary_Model                                        R13.2
          2. Inference_Profile, once, on an inference-profile
             validation error, when configured                    R13.9
          3. Fallback_Model, exactly once, on a model
             availability or access error                         R13.3
        Retry within an attempt on RETRYABLE or read timeout, up to the
        configured count, sleeping 1s * 2**(N-1) + uniform(0, 1000ms).  R13.5
        Any other error: no further attempt.                      R13.10
        Unresolvable credentials: no attempt at all.              R13.11
        Never raises to the caller; returns status "unavailable".  R13.6
        Hard stop at 90s total elapsed."""
```

### C12 — Narrative_Generator, Output_Validator, Narrative_Cache

**Modules**: `src/bedrock/narrative.py`, `src/bedrock/validator.py`, `src/bedrock/cache.py`, `src/bedrock/config.py` · **Requirements**: 14, 15, 16, 17.4, 22.1–22.5, 25.1–25.3 · **Tier**: P1

```python
# src/bedrock/narrative.py
PROMPT_VERSION = "pv1"
TEMPERATURE = 0.2                      # R14.10
DEFAULT_MAX_OUTPUT_TOKENS = 400        # R14.10 fallback
WORD_BAND = (80, 150)                  # R14.5
BRIEFING_WORD_BAND = (120, 250)        # R17.4
MAX_PROMPT_FACTORS = 5                 # R14.4
MIN_ABS_CONTRIBUTION = 0.01            # R14.4

STATUSES = ("ok", "rejected_unsafe", "rejected_no_uncertainty",
            "unavailable", "budget_exhausted", "insufficient_input")
SOURCES = ("bedrock", "cache", "fallback")


class NarrativeGenerator:
    def __init__(self, config: BedrockConfig,
                 client: BedrockClient | None = None,
                 cache: NarrativeCache | None = None) -> None:
        """client is injectable so R24.5 and R24.8 can stub it.
        When config.enabled is False no client is created and no credential
        resolution is attempted. R16.8."""

    def generate(self, context: PredictionContext,
                 force_refresh: bool = False) -> NarrativeResult:
        """Order: validate input (R14.3) -> cache lookup (R16.2, R16.3) ->
        token budget (R25.2) -> invoke -> Output_Validator (R15) ->
        cache write on ok only (R16.4, R16.5).
        force_refresh evicts both layers first. R17.8."""

    def generate_briefing(self, summary: NetworkSummary) -> NarrativeResult:
        """Network_Briefing, 120-250 words, same validator and vocabulary.
        R17.4, R17.5."""

    def build_prompt(self, context: PredictionContext) -> str:
        """Asset-class-specific instructions:
          bridge   — NBI change in rating points, class Good >=7 / Fair 5-6 /
                     Poor <=4, lower rating is worse            R14.6
          pavement — IRI change, IRI_Class by Pavement_Schema
                     thresholds, higher IRI is worse            R14.7
        Always: named factors and the interval as a lower-to-upper
        uncertainty range (R14.8); outputs framed as prioritization signals
        for human inspection review, condition estimates only (R14.9); the
        forbidden-claim prohibition including negated forms (R15.1).
        Every raw feature name is replaced by its Feature_Label_Map label, so
        no underscore-delimited name reaches the prompt. R14.12."""

    def fallback_narrative(self, context: PredictionContext) -> str:
        """Deterministic template. States the condition change in the asset
        class unit, the probability, both interval bounds, and the 3 factors
        of greatest absolute magnitude, in 40-150 words. Byte-identical for
        identical input. Names any unavailable element. R16.10, R16.12."""


# src/bedrock/validator.py
@dataclass
class ValidationOutcome:
    passed: bool
    matched_phrase: str | None
    matched_sentence: str | None
    has_uncertainty_expression: bool
    elapsed_ms: float


FORBIDDEN_PHRASES = ("is safe", "is unsafe", "will collapse", "will fail",
                     "structurally deficient", "schedule maintenance",
                     "immediate repair", "must be closed")           # R15.2 minimum
INFLECTIONS = {"collapse": ("collapse", "collapses", "collapsing", "collapsed"),
               "fail": ("fail", "fails", "failing", "failure"),
               "deficient": ("deficient", "deficiency", "deficiencies"),
               "repair": ("repair", "repairs"),
               "schedule": ("schedule", "scheduled", "scheduling")}  # R15.3
COPULAS = ("is", "are", "was", "were", "remains", "appears")         # R15.3
NEGATIONS = ("not", "no", "never", "n't")                            # R15.4
UNCERTAINTY = ("estimated", "predicted", "likely", "range",
               "uncertainty", "confidence")                          # R15.6


def normalize(text: str) -> str:
    """Lowercase, collapse consecutive whitespace to one space, strip
    word-adjacent punctuation. R15.2."""

def scan(text: str, exclude: Sequence[str] = ()) -> ValidationOutcome:
    """Whole-word matching on the normalized copy, excluding the Disclaimer
    and the source indicator label. A forbidden phrase inside a sentence that
    also negates it is still a Forbidden_Claim (R15.4). Precompiled patterns
    keep this under 200ms for 4,000 characters (R15.2). Applied to per-asset
    narratives for both asset classes, the Network_Briefing, and every
    Fallback_Narrative. R15.10, R16.11."""


# src/bedrock/cache.py
class NarrativeCache:
    def key(self, context: PredictionContext, model_id: str,
            prompt_version: str) -> str:
        """Lowercase hex SHA-256 of a canonical UTF-8 serialization:
        field names sorted lexicographically at every nesting level, floats
        rendered with exactly 6 decimal places, absent fields as explicit
        null, contributing-factor order preserved. R16.1."""

    def get(self, key: str) -> NarrativeResult | None:
        """In-process @st.cache_data layer first (<100ms, R16.2), then the file
        layer under outputs/narratives/ (<500ms, R16.3), promoting a file hit
        into the in-process layer. An entry older than the configured TTL
        (default 30 days), or with no readable creation timestamp, or
        unparseable, is treated as absent, logged once per session, and never
        raised. R16.6."""

    def put(self, key: str, result: NarrativeResult) -> None:
        """status "ok" only (R16.5). File write is atomic: temp file in the
        same directory then os.replace, so a concurrent reader sees either no
        entry or a complete one. R16.4."""

    def evict(self, key: str) -> None:
        """Both layers. R17.8."""


# src/bedrock/config.py
def resolve(key: str, expected_type: type, valid_range=None,
            default=None) -> Any:
    """Precedence: BEDROCK_<UPPER_SNAKE> env var if set non-empty, then
    configs/bedrock.yaml, then the documented default. R22.3.
    Out-of-range or wrong type, or per-session output token max below the
    per-invocation max, raises ConfigurationError naming the key, the resolved
    value, and the valid range — and keeps raising on every subsequent
    resolution in the process, including Streamlit reruns, via a cached
    sentinel. R22.4.
    An env var disagreeing with the file value is logged once per process. R22.5."""
```

### C13 — Preflight_Checker and artifact sync

**Modules**: `src/deploy/preflight.py`, `src/deploy/sync_artifacts.py` · **Requirements**: 20.5–20.9, 22.10, 25.12, 28.4 · **Tier**: P1

```python
EXPECTED_ACCOUNT, EXPECTED_REGION = "700587405264", "us-east-1"
OUTCOMES = ("pass", "fail", "degraded", "unavailable", "skipped")   # R20.8


@dataclass
class CheckResult:
    name: str
    outcome: str
    message: str
    elapsed_s: float


CHECKS = [
    ("identity",                 10),   # STS, hard fail on mismatch — R20.6
    ("region",                    1),   # hard fail on mismatch      — R20.6
    ("bedrock_models",           15),   # both model ids listed      — R20.5
    ("docker_daemon",            10),
    ("cdk_bootstrap",            10),   # CDKToolkit stack           — unverified
    ("apprunner_create",         10),   # dry-run permission probe   — R20.9
    ("s3_bucket_access",         10),
    ("cloudwatch_alarm_create",  10),   # R25.12
    ("sagemaker_training_create", 15),  # R28.4
]


def run_preflight() -> int:
    """Writes outputs/reports/iac_preflight.json on every termination path,
    creating the directory if absent (R20.8).
    Non-zero exit ONLY for an account mismatch, a region mismatch, or an
    identity call failure (R20.6). Every other denial, failure, or timeout
    records `unavailable` and exits zero so deployment can proceed (R20.7,
    R25.12, R28.5).
    A denied apprunner_create records the denied action and directs the reader
    to the Local_Run_Path; Image_Repository and IAM resources stay
    provisioned (R20.9)."""
```

`sync_artifacts.py` uploads `outputs/{artifacts,predictions,submission,reports}/` to the matching Artifact_Bucket prefixes, reports file count and byte count per prefix, and exits non-zero when any source directory is absent or empty (R22.10).

### C14 — IaC_Stack

**Location**: `infra/` · **Requirements**: 20.1, 20.10–20.17, 21, 22.8–22.9, 22.13, 23, 25.9–25.12 · **Tier**: P1

```
infra/
  package.json          aws-cdk 2.1137.0, aws-cdk-lib 2.265.0, constructs 10.8.1
                        exact strings, no range operators — R20.1
  cdk.json              app: npx ts-node --prefer-ts-exts bin/app.ts
  tsconfig.json
  bin/app.ts            reads Deploy_Config, tags every resource — R23.2
  lib/dashboard-stack.ts
  test/synth-iam.test.ts  wildcard assertion over Synth_Output — R21.8, R24.11
  cdk.out/              Synth_Output — gitignored, R20.4
```

```typescript
export interface DashboardStackProps extends cdk.StackProps {
  readonly imageTag: string;              // sha7, from -c imageTag — D9
  readonly artifactBucketMode: 'create' | 'reference';
  readonly artifactBucketName: string;
  readonly metricNamespace: string;
  readonly primaryModelId: string;
  readonly fallbackModelId: string;
  readonly bedrockAvailable: boolean;     // from iac_preflight.json — R20.15
  readonly alarmTopicArn?: string;
}

export class DashboardStack extends cdk.Stack {
  readonly imageRepository: ecr.Repository;      // R20.10
  readonly artifactBucket: s3.IBucket;           // R22.8 / R22.9
  readonly instanceRole: iam.Role;               // R21.1-21.5
  readonly accessRole: iam.Role;                 // R21.6
  readonly service: apprunner.CfnService;        // L1 — Decision D8, R20.14
  readonly logGroup: logs.LogGroup;              // 30d — R25.9
  readonly alarm?: cloudwatch.Alarm;             // P2 — R25.10-25.12
}
```

`cdk synth` must succeed with no resolvable credentials and no bootstrapped environment (R20.4), so the stack is constructed with an explicit `env: { account, region }` from `Deploy_Config` and uses no `fromLookup` call anywhere.

**IAM shape** (R21) — every statement enumerated so the R24.11 test has a fixed target:

| Role | Action set | Resource | Condition |
| --- | --- | --- | --- |
| Instance_Role trust | `sts:AssumeRole` | principal `tasks.apprunner.amazonaws.com`, exactly one entry | — |
| Instance_Role | `s3:GetObject` | 4 ARNs: bucket + `/artifacts/*`, `/predictions/*`, `/submission/*`, `/reports/*` | — |
| Instance_Role | `s3:ListBucket` | bucket ARN, no object suffix | `s3:prefix` ∈ the same 4 prefixes |
| Instance_Role | `bedrock:InvokeModel` | exactly 2 ARNs `arn:aws:bedrock:us-east-1::foundation-model/<id>`, no wildcard in the id segment | — |
| Instance_Role | `logs:CreateLogStream`, `logs:PutLogEvents` | service log group ARN + `:log-stream:*` | — |
| Instance_Role | `cloudwatch:PutMetricData` | `*` (no resource-level scoping exists) | `cloudwatch:namespace` = Metric_Namespace |
| Access_Role | `ecr:GetAuthorizationToken` | `*` (no resource-level scoping exists) | — |
| Access_Role | `ecr:BatchGetImage`, `ecr:GetDownloadUrlForLayer`, `ecr:BatchCheckLayerAvailability` | Image_Repository ARN | — |

No managed policy is attached (R21.7). `Resource: "*"` appears in exactly the two statements above (R21.8).

**Build context exclusions** — a new root `.dockerignore` (R20.12): `.venv/`, `.git/`, `outputs/`, `htmlcov/`, `.pytest_cache/`, `.ruff_cache/`, `.hypothesis/`, `.coverage`, `infra/node_modules/`, `infra/cdk.out/`, `notebooks/`, `*.ipynb`, and the one measured data file above 10 MB, `pavement_track/hpms_pavement_history_2021_2024.csv` (14 MB). `pavement_track/pavement_test_observations.csv` is 3.6 MB and `bridge_track/` totals under 1 MB, so both stay in the image; the container reads generated artifacts from S3 regardless.

### C15 — Dashboard

**Modules**: `src/dashboard/artifact_io.py`, `pavement_loader.py`, `data_loader.py` (extended), `app.py` (extended), 4 new pages, 2 new components · **Requirements**: 8, 10, 11, 12, 17, 19.6–19.8, 22.11–22.12, 27 · **Tier**: P0 for pavement pages, P1 for the rest

```python
# src/dashboard/artifact_io.py — Decision D10, R22.11, R22.12
PROJECT_ROOT = Path(__file__).resolve().parents[2]     # same as data_loader today
PREFIXES = ("artifacts", "predictions", "submission", "reports")
S3_READ_TIMEOUT_S, S3_MAX_ATTEMPTS = 10, 3             # 1 + 2 retries — R22.12


def artifact_exists(prefix: str, name: str) -> bool: ...
def read_csv_artifact(prefix: str, name: str, **kw) -> pd.DataFrame: ...
def read_parquet_artifact(prefix: str, name: str) -> pd.DataFrame: ...
def read_json_artifact(prefix: str, name: str) -> dict: ...
def missing_artifact_message(prefix: str, name: str) -> str:
    """'outputs/<prefix>/<name> not found. Produce it with: make <target>'
    — the single message shape R8.9, R10.7, and R27.12 all require."""
```

When `S3_BUCKET` is non-empty every read goes to `s3://$S3_BUCKET/<prefix>/<name>`; otherwise to `PROJECT_ROOT/outputs/<prefix>/<name>`, preserving today's behavior exactly. On S3 failure or a read exceeding 10 seconds: 2 more attempts, then an error message naming the prefix and file, then an empty DataFrame — never a terminated process (R22.12).

```python
# src/dashboard/pavement_loader.py — mirrors data_loader.py's @st.cache_data style
@st.cache_data
def load_pavement_predictions() -> pd.DataFrame: ...
@st.cache_data
def load_prioritized_pavement() -> pd.DataFrame: ...
@st.cache_data
def load_pavement_features() -> pd.DataFrame: ...
@st.cache_data
def load_pavement_history(segment_id: str) -> pd.DataFrame:
    """IRI history for one segment across ascending measurement_sequence. R8.3."""
@st.cache_data
def load_pavement_schema() -> dict:
    """pavement_dashboard_schema.json — the field groupings are read, never
    hardcoded. R8.2."""
@st.cache_data
def load_pavement_column_manifest() -> dict:
    """KEEP/DROP + role. Display field set derives from schema + diagnostics. R8.2."""
@st.cache_data
def load_metrics_report(asset_class: str) -> dict:
    """model_validation_{bridge,pavement}.json. R27."""
```

**Page registry** (`src/dashboard/app.py`) — additive; the existing seven keep their names and order, satisfying R8.8:

| # | Page label | Module | Tier | Status |
| --- | --- | --- | --- | --- |
| 1 | Maintenance Priority | `priority_dashboard` | — | existing |
| 2 | Bridge Explorer | `bridge_explorer` | — | existing, + Narrative_Panel (R17.1) |
| 3 | Historical Trends | `historical_trends` | — | existing |
| 4 | Geographic View | `geographic_view` | — | existing |
| 5 | Model Confidence | `model_confidence` | — | existing, + asset selector and Narrative_Panel (R17.3) |
| 6 | Scenario Simulator | `scenario_simulator` | — | existing |
| 7 | About & Methodology | `about_methodology` | — | existing, + R17.7, R29.2 content |
| 8 | **Pavement Explorer** | `pavement_explorer` | **P0** | new — R8.1, R8.3, R8.6, R8.7 |
| 9 | **Pavement Priority** | `pavement_priority` | **P0** | new — R8.4, R19.8 |
| 10 | Model Validation | `model_validation` | P1 | **registered** (exists, unregistered) — R27.1 |
| 11 | Executive Summary | `executive_summary` | P1 | new — R10 |
| 12 | Cross-Asset Network | `cross_asset` | P1 | new — R11 |

P0 registry = 9 pages. P0+P1 = 12. See OQ-4 on R27.1's "seven to eight" wording. Executive Summary becomes the landing page when built; the `st.session_state["navigate_to"]` mechanism and the sidebar radio are unchanged.

**New pages and shared components:**

```python
# src/dashboard/pages/pavement_explorer.py — mirrors bridge_explorer.py — P0
def render() -> None:
    """challenge_segment_id selector; IRI history across ascending
    measurement_sequence; predicted next_iri with interval bounds; predicted
    deterioration probability; ranked top contributing factors (R8.3).
    Fields grouped per Pavement_Schema: identifiers, current_condition,
    asset_context, prediction_fields, data_quality (R8.2).
    Data-quality panel: iri_extreme_flag, iri_date_is_fallback, and which
    requested distress measures are missing (R8.6).
    Every predicted value shows its interval or probability plus a
    one-sentence plain-language confidence statement (R8.7).
    Narrative_Panel with asset_class="pavement" (R17.2, P1)."""

# src/dashboard/pages/pavement_priority.py — mirrors priority_dashboard.py — P0
def render() -> None:
    """Ranked list from prioritized_pavement.csv with priority tier, IRI_Class,
    and functional_system filters (R8.4). Export control (R19.6-19.8)."""

# src/dashboard/components/narrative_panel.py — P1
def render_narrative_panel(context: PredictionContext,
                           generator: NarrativeGenerator) -> None:
    """Narrative text and Disclaimer as one contiguous read-only block
    exposing Streamlit's copy affordance (R17.10). Source indicator as visible
    text (R15.9). Numeric_Precedence statement adjacent to it (R29.6).
    Word-count-outside-band notice (R14.13). Regenerate control that evicts
    both cache layers (R17.8), with a progress indicator and further
    activations ignored until a result returns or 90s elapse (R17.9).
    No asset selected: an instruction message, no invocation, page otherwise
    fully rendered (R17.11). Fallback rejected: numeric values plus the
    Disclaimer, no prose, with an explanatory message (R16.13)."""

# src/dashboard/components/export.py — P1
def render_export_control(df: pd.DataFrame, asset_class: str,
                          applied_filters: dict[str, Any],
                          run_timestamp_utc: str) -> None:
    """RFC 4180 CSV, single header row, current filter selection only, with
    the applied filters recorded in a companion metadata file. R19.6-19.8."""

# src/dashboard/components/charts.py — EXTENDED, existing helpers unchanged
CB_SAFE_PALETTE: tuple[str, ...]      # Okabe-Ito, deuteranopia/protanopia safe — R12.6
def render_chart(fig, *, x_title: str, y_title: str, caption: str,
                 record_count: int) -> None:
    """One wrapper enforcing R12.4 and R12.7 — axis titles with units, a
    one-sentence takeaway caption, and the record count — so no chart in the
    codebase can omit them. Empty selection: names the filters that produced
    it and renders the remaining page elements (R12.8)."""
```

**Cross_Asset_View specifics** (R11, P1). Bridge and pavement deterioration are plotted on a common percentile-rank scale within each asset class, with the normalization method stated (R11.1) — required because the two risk scores live on 0–1 and 0–100 (Decision D11). The compared horizon is stated as **12 months for pavement** (measured median `months_to_next_measurement`) against **24 months for bridges** (biennial inspection cycle), and the faster-deteriorating asset class is named on a per-month basis (R11.2). Co-location uses functional-class corridor granularity with the crosswalk and exclusion counts described in OQ-1 (R11.3–11.5). The view states that IRI rises as condition worsens while NBI ratings fall, and that the comparison is indicative rather than an equivalence (R11.6).

## Data Models

Every artifact this design writes, with its exact columns and types. Identifier columns are `string` everywhere so R7.8's leading-zero fidelity holds end to end.

### `outputs/artifacts/pavement_clean.parquet` — 135,234 rows

Full joined table. Retention metadata lives in the column manifest, not in this file (Decision D13).

| Column | Type | Source | Note |
| --- | --- | --- | --- |
| `pavement_observation_id` | string | history | unique, verified R1.8 |
| `challenge_segment_id` | string | history | 127,398 distinct |
| `measurement_sequence` | int64 | history | 1: 127,398 · 2: 7,342 · 3: 494 |
| `source_year` | int64 | history | 4 distinct |
| `iri` | float64 | history | 24.0–2977.0, 0 nulls |
| `iri_class` | string | history | source-provided; used only to cross-check R2.2 |
| `iri_value_type` | string | history | explicit string dtype, R1.5; 99.99% null |
| `iri_date_is_fallback` | bool | history | retained under R1.6 despite a DROP row |
| `section_length` | float64 | history | 62.6% null |
| `rutting`, `faulting`, `cracking_percent` | float64 | history | 9.1% / 92.7% / 0.01% null in labeled rows |
| `rutting_date`, `faulting_date`, `cracking_date` | string | history | |
| `surface_type`, `nhs`, `functional_system`, `sample_id` | float64 | history | coded |
| `aadt`, `aadt_single_unit`, `aadt_combination` | float64 | history | 26.9% / 80.4% / 80.4% null |
| `maintenance_operations` | float64 | history | |
| `year_last_improvement`, `year_last_construction` | string | history | 92.8% / 92.8% null |
| `months_since_previous_measurement` | float64 | history | 94.2% null overall |
| `months_since_first_measurement` | float64 | history | |
| `next_iri` | float64 | labels | non-null on exactly 7,836 rows |
| `next_iri_class` | string | labels | |
| `iri_change` | float64 | labels | −2874 to +630, median 0.0 |
| `iri_increase_ge_10` | boolean | labels | 264 true — equals `iri_change >= 10`, verified |
| `iri_class_worsened` | boolean | labels | 94 true |
| `months_to_next_measurement` | float64 | labels | median 12.0 |
| `is_labeled` | bool | derived | 7,836 true, 127,398 false — R1.2 |

### `outputs/reports/pavement_column_manifest.json`

```json
{
  "asset_class": "pavement",
  "generated_at_utc": "2026-01-01T00:00:00Z",
  "history_rows": 135234, "history_columns": 27,
  "labeled_rows": 7836, "unlabeled_rows": 127398, "test_rows": 45126,
  "duplicate_observation_ids": 0,
  "verification_passed": true, "verification_failures": [],
  "retained_columns": [
    {"column": "pavement_observation_id", "dashboard_decision": "KEEP", "role": "identifier"},
    {"column": "current_iri", "dashboard_decision": "KEEP", "role": "current_condition"}
  ],
  "dropped_columns": [
    {"column": "section_length", "dashboard_decision": "DROP", "role": "context"}
  ],
  "derivation_source_columns": [
    "iri", "aadt", "aadt_single_unit", "aadt_combination",
    "measurement_sequence", "months_since_previous_measurement",
    "year_last_construction", "year_last_improvement"
  ]
}
```

`derivation_source_columns` is the explicit, auditable record of Decision D13: DROP columns read as derivation sources, never displayed and never passed raw to a model.

### `outputs/artifacts/pavement_features.parquet` — 135,234 rows

| Family | Columns | Type |
| --- | --- | --- |
| Keys | `pavement_observation_id`, `challenge_segment_id` | string |
| Keys | `measurement_sequence`, `is_labeled`, `asset_class` | int64, bool, string |
| Targets (excluded from features by C7) | `next_iri`, `next_iri_class`, `iri_change`, `iri_increase_ge_10`, `iri_class_worsened`, `months_to_next_measurement` | float64 / string / boolean |
| Condition | `current_iri` | float64 |
| Condition | `current_condition` | string `Good`/`Fair`/`Poor` |
| Condition | `current_condition_ord` | int8 0/1/2 |
| Condition | `distance_to_poor` | float64 = 170 − `current_iri` |
| Condition | `near_poor` | bool, 0 < distance ≤ 15 |
| Data quality | `iri_extreme_flag` | bool, outside [0, 400] |
| Data quality | `iri_date_is_fallback` | bool |
| Data quality | `distress_measures_missing` | int8 0–3 |
| Trend | `iri_change_prev`, `iri_change_per_month`, `iri_change_per_month_mean` | float64, NA on first measurement |
| Trend | `n_prior_measurements` | int8, 0 on first measurement |
| Trend | `months_since_previous_measurement`, `months_since_first_measurement` | float64 |
| Distress | `cracking_percent`, `rutting`, `faulting` | float64 |
| Distress | `cracking_percent_present`, `rutting_present`, `faulting_present` | bool |
| Context | `source_year` | int64 |
| Context | `surface_type_cat`, `functional_system_cat`, `maintenance_operations_cat` | category, explicit `__missing__` level |
| Context | `aadt`, `aadt_log`, `aadt_single_unit`, `aadt_combination`, `truck_share` | float64 |
| Context | `pavement_age`, `years_since_improvement` | float64 |
| Context | `pavement_age_present`, `years_since_improvement_present` | bool |
| Interaction | `iri_x_aadt_log`, `iri_x_prior_count` | float64 |

**Model feature set** = everything except keys, targets, `current_condition` (string; `current_condition_ord` carries it), and `iri_class`/`iri_value_type`. Roughly 28 numeric/categorical features. `non_null_fraction` in the feature manifest makes the trend sparsity from Decision D2 visible to a reviewer without running anything.

### `outputs/predictions/pavement_predictions.csv` — 52,962 rows (45,126 test + 7,836 labeled)

| Column | Type | Domain |
| --- | --- | --- |
| `pavement_observation_id` | string | |
| `challenge_segment_id` | string | |
| `predicted_next_iri` | float | ≥ 0 |
| `predicted_next_iri_lower` | float | ≥ 0, ≤ upper |
| `predicted_next_iri_upper` | float | ≥ lower |
| `interval_nominal_coverage` | float | 0.90 |
| `prob_iri_increase_ge_10` | float | [0, 1] |
| `prob_iri_class_worsened` | float | [0, 1] |
| `low_confidence` | bool | R4.10 |
| `is_test_observation` | bool | |
| `asset_class` | string | `pavement` — R2.10 |

### `outputs/predictions/prioritized_pavement.csv` — R5.4

| Column | Type | Domain / note |
| --- | --- | --- |
| `rank` | int64 | 1..N, deterministic total order (R5.3) |
| `pavement_observation_id` | string | |
| `challenge_segment_id` | string | |
| `risk_score` | float | **[0, 100]** — 100× the bridge scale, Decision D11 |
| `priority_tier` | string | Critical / High / Medium / Low (R5.2) |
| `current_iri` | float | |
| `current_condition` | string | Good / Fair / Poor |
| `distance_to_poor` | float | |
| `near_poor` | bool | |
| `predicted_next_iri` | float | |
| `predicted_next_iri_lower`, `predicted_next_iri_upper` | float | |
| `prob_iri_increase_ge_10` | float | |
| `top_contributing_factors` | string | `"label:+0.42; label:-0.31; ..."`, 5 factors, humanized (R5.5, R5.7) |
| `attribution_method` | string | `shap` or `permutation_importance` (R5.6) |
| `aadt` | float | tie-break key |
| `functional_system` | float | dashboard filter (R8.4) |
| `iri_extreme_flag`, `iri_date_is_fallback` | bool | R8.6 |
| `prediction_run_timestamp_utc` | string | R10.4, R19.6 |
| `asset_class` | string | `pavement` |

### `outputs/submission/pavement_predictions.csv` — exactly 45,126 rows, 3 columns

```
pavement_observation_id,predicted_next_iri,prob_iri_increase_ge_10
```
`string`, `float ≥ 0` formatted `%.6f`, `float [0,1]` formatted `%.6f`. Sorted by identifier ascending as text. `index=False`, `lineterminator="\n"`, no extra column, no timestamp — the conditions for R7.10 byte-identical reruns.

### `outputs/submission/bridge_predictions.csv` — one row per `inspection_observation_id`, 3 columns

```
inspection_observation_id,predicted_next_lowest_applicable_rating,prob_deteriorated_next_inspection
```
Renamed on write from the existing `predicted_next_rating` / `deterioration_probability` columns of `outputs/predictions/bridge_predictions.csv`; rating clamped to [0, 9], probability to [0, 1]. Same formatting and sort rules.

### `outputs/reports/submission_verification.json` — R7.5

```json
{
  "generated_at_utc": "...",
  "outputs": [
    {
      "asset_class": "pavement",
      "output_file": "outputs/submission/pavement_predictions.csv",
      "identifier_column": "pavement_observation_id",
      "expected_identifier_count": 45126,
      "written_row_count": 45126,
      "missing_identifier_count": 0,
      "unexpected_identifier_count": 0,
      "duplicate_identifier_count": 0,
      "fallback_row_count": 0,
      "example_missing_identifiers": [],
      "example_unexpected_identifiers": [],
      "example_duplicate_identifiers": []
    },
    { "asset_class": "bridge", "...": "same shape" }
  ],
  "verification_passed": true
}
```

### `outputs/reports/pavement_regression_metrics.json` — R3.7, R3.10, R3.11, R3.12

```json
{
  "asset_class": "pavement",
  "model": "pavement_iri_regressor",
  "target": "next_iri",
  "random_seed": 42,
  "training_rows": 5485, "evaluation_rows": 2351, "feature_count": 28,
  "metrics": { "rmse": null, "mae": null },
  "baseline": {
    "name": "persistence", "definition": "next_iri = current_iri",
    "rmse": 44.188, "mae": 6.993,
    "measured_on": "all 7836 labeled observations"
  },
  "interval": { "method": "lightgbm_quantile_regression",
                "quantiles": [0.05, 0.95], "nominal_coverage": 0.90 },
  "extreme_value_treatment": {
    "treatment": "robust_regression_objective",
    "objective": "huber", "alpha": 25.0,
    "excluded_observation_count": 0,
    "rationale": "keeps all 7836 labeled rows; preserves the IRI output scale"
  },
  "iri_distribution": {
    "measured_min": 24.0, "measured_max": 2977.0, "typical_value": 100,
    "count_above_400": 2893, "source": "Pavement_History, 135234 rows"
  },
  "stratified_metrics": [
    { "stratum": "all_evaluation_observations",
      "rmse": null, "mae": null, "observation_count": 2351 },
    { "stratum": "iri_extreme_flag_false",
      "rmse": null, "mae": null, "observation_count": null }
  ]
}
```

### `outputs/reports/pavement_classification_metrics.json` — R4.9

```json
{
  "asset_class": "pavement",
  "primary_label": "iri_increase_ge_10",
  "random_seed": 42,
  "training_rows": 5485, "evaluation_rows": 2351,
  "class_imbalance_treatment": {
    "treatment": "scaled_positive_class_objective_weight",
    "parameter": "scale_pos_weight", "value": 28.68,
    "computation": "n_negative / n_positive on the training partition"
  },
  "prevalence": {
    "whole_label": { "rate": 0.0337, "positive": 264, "negative": 7572,
                     "total": 7836 },
    "train": { "rate": null, "positive": null, "negative": null },
    "evaluation": { "rate": null, "positive": null, "negative": null }
  },
  "threshold": { "value": null, "criterion": "max_f1",
                 "criterion_source": "evaluation partition sweep, R4.5" },
  "single_split_metrics": {
    "auc_roc": null, "pr_auc": null, "f1": null,
    "accuracy": null,
    "accuracy_note": "Accuracy is insufficient on its own for an imbalanced outcome; a negative-only predictor scores 96.6% here. R4.3",
    "primary_metric": "pr_auc"
  },
  "cross_validated_metrics": {
    "scheme": "StratifiedGroupKFold", "folds": 5,
    "group_column": "challenge_segment_id",
    "auc_roc": { "mean": null, "std": null },
    "pr_auc":  { "mean": null, "std": null },
    "f1":      { "mean": null, "std": null },
    "per_fold_positive_counts": [],
    "low_confidence": false,
    "note": "Reported with spread because 264 positives leave a single split unstable. R4.12"
  },
  "calibration_summary": [
    { "decile": 1, "lower_edge": 0.0, "upper_edge": 0.1,
      "n": null, "mean_predicted": null, "observed_rate": null }
  ],
  "secondary_label": {
    "label": "iri_class_worsened",
    "positive_count": 94,
    "auc_roc": null, "pr_auc": null, "f1": null,
    "low_confidence": true,
    "low_confidence_reason": "94 positives yields ~19 per fold, below the 30-positive floor. R4.11"
  }
}
```

`outputs/reports/bridge_classification_metrics.json` uses this same schema for `deteriorated_next_inspection` (see OQ-2).

### `outputs/reports/model_validation_{bridge,pavement}.json` — Metrics_Report, R26.14

```json
{
  "asset_class": "pavement",
  "generated_at_utc": "...",
  "evaluation_partition": { "rows": 2351, "assets": 2203,
                            "source": "outputs/artifacts/validation_predictions_pavement.parquet" },
  "regression": {
    "r_squared": { "value": null, "percent_variance_explained": null,
                   "evaluation_rows": 2351, "available": true,
                   "plain_language": "The model accounts for NN% of the variation in next measured roughness across the segments it was tested on." },
    "adjusted_r_squared": { "value": null, "feature_count": 28,
                            "evaluation_rows": 2351 },
    "rmse": { "value": null, "unit": "iri", "source_file": "outputs/reports/pavement_regression_metrics.json" },
    "mae":  { "value": null, "unit": "iri", "source_file": "outputs/reports/pavement_regression_metrics.json" },
    "mape": { "value": null, "unit": "percent", "floor": 50.0,
              "excluded_count": null, "included_count": null },
    "within_tolerance_percentage": {
      "value": null, "tolerance": 10.0, "unit": "iri",
      "plain_language": "NN% of predictions landed within 10 IRI points of the recorded value." },
    "interval_coverage": {
      "empirical_percent": null, "nominal_percent": 90.0,
      "signed_difference": null,
      "plain_language": "The recorded value fell inside the stated range NN% of the time, against a stated NN%." }
  },
  "classification": {
    "auc_roc": { "value": null, "source_file": "outputs/reports/pavement_classification_metrics.json" },
    "pr_auc":  { "value": null, "source_file": "..." },
    "f1":      { "value": null, "source_file": "..." },
    "threshold": null,
    "balanced_accuracy": null, "precision": null, "recall": null,
    "specificity": null, "brier_score": null,
    "confusion_matrix": {
      "threshold": null,
      "counts": { "tp": null, "fp": null, "tn": null, "fn": null },
      "row_normalized_percent": { "actual_positive": { "tp": null, "fn": null },
                                  "actual_negative": { "fp": null, "tn": null } }
    },
    "baseline_lift": [
      { "baseline": "majority_class", "metric": "pr_auc",
        "model_value": null, "baseline_value": null, "lift_percent": null },
      { "baseline": "persistence", "metric": "pr_auc",
        "model_value": null, "baseline_value": null, "lift_percent": null }
    ]
  },
  "disaggregation": [
    { "group_column": "functional_system", "group_value": "7",
      "evaluation_rows": null, "low_confidence": false, "metrics": { } },
    { "group_column": "surface_type", "group_value": "7",
      "evaluation_rows": null, "low_confidence": false, "metrics": { } },
    { "group_column": "county", "available": false,
      "unavailable_reason": "no county field present in HPMS pavement source" }
  ],
  "unavailable_metrics": [
    { "metric": "...", "reason": "..." }
  ]
}
```

The bridge report is identical in shape with `unit: "rating_points"`, `tolerance: 1.0`, and disaggregation groups `county`, `bridge_functional_class`, `is_culvert`.

### `outputs/artifacts/validation_predictions_{bridge,pavement}.parquet`

The single uniform input to `ModelValidator`. One row per held-out evaluation observation.

| Column | Type | Note |
| --- | --- | --- |
| `observation_id` | string | `pavement_observation_id` or `inspection_observation_id` |
| `asset_id` | string | `challenge_segment_id` or `challenge_bridge_id` |
| `y_true` | float | `next_iri` or `next_lowest_applicable_rating` |
| `y_pred` | float | |
| `pi_lower`, `pi_upper` | float | |
| `nominal_coverage` | float | 0.90 |
| `y_true_class` | boolean | `iri_increase_ge_10` or `deteriorated_next_inspection` |
| `y_prob` | float | [0, 1] |
| `threshold` | float | selected decision threshold |
| `persistence_pred` | float | `current_iri` or last known rating — R26.12 |
| `disagg_county` | string | pavement: all null, see OQ-5 |
| `disagg_functional_class` | string | |
| `disagg_subtype` | string | `surface_type` / `is_culvert` |
| `iri_extreme_flag` | boolean | pavement only, R3.12 |
| `asset_class` | string | |

### Prediction_Context and Narrative_Result — R14.1, R14.11, R16.1

```python
@dataclass(frozen=True)
class ContributingFactor:
    name: str                     # humanized via Feature_Label_Map
    raw_name: str
    contribution: float           # signed
    method: str = "shap"


@dataclass(frozen=True)
class PredictionContext:
    asset_class: str                       # "bridge" | "pavement"
    asset_id: str
    current_condition: float               # NBI 0-9 | IRI >= 0   R14.2
    predicted_condition: float
    deterioration_probability: float       # [0.0, 1.0]
    interval_lower: float | None
    interval_upper: float | None           # lower <= upper        R14.1
    risk_score: float                      # [0,1] bridge | [0,100] pavement — D11
    priority_tier: str                     # Critical|High|Medium|Low
    contributing_factors: tuple[ContributingFactor, ...]   # 0..50, |value| desc

    def is_valid(self) -> tuple[bool, str | None]:
        """R14.3: missing asset_class, current, predicted, or probability;
        condition outside the asset-class range; probability outside [0,1];
        lower > upper. Returns (False, reason) -> status insufficient_input,
        empty text, no invocation."""

    def canonical_json(self) -> bytes:
        """Field names sorted lexicographically at every level, floats at
        exactly 6 decimals, absent fields as explicit null, factor order
        preserved, UTF-8. The cache-key input. R16.1."""


@dataclass(frozen=True)
class NarrativeResult:
    text: str
    status: str                  # ok|rejected_unsafe|rejected_no_uncertainty|
                                 # unavailable|budget_exhausted|insufficient_input
    model_id: str
    input_tokens: int            # >= 0, 0 when no invocation occurred
    output_tokens: int
    word_count: int              # measured, whitespace-delimited   R14.13
    prompt_version: str          # non-empty
    source: str                  # bedrock | cache | fallback
    within_word_band: bool       # 80-150, or 120-250 for a briefing


@dataclass(frozen=True)
class NetworkSummary:
    """Input to generate_briefing. R17.4."""
    run_timestamp_utc: str
    scored_counts: dict[str, int]                  # asset_class -> count
    tier_counts: dict[str, dict[str, int]]         # asset_class -> tier -> count
    faster_deteriorating_asset_class: str
    horizon_months: dict[str, float]               # pavement 12.0, bridge 24.0
    colocated_high_priority_count: int
```

### Configuration files

| File | Status | Contents |
| --- | --- | --- |
| `configs/pavement.yaml` | new | Pavement_Loader paths, expected counts, feature toggles, IRI thresholds |
| `configs/model_pavement_regression.yaml` | new | huber objective, `alpha: 25.0`, quantile levels, seed |
| `configs/model_pavement_classification.yaml` | new | `scale_pos_weight` mode, threshold criterion `max_f1`, `cv_folds: 5`, seed |
| `configs/prioritization.yaml` | **extended, additive** | new `pavement:` block (`risk_weights`, `tier_thresholds` on the 0–100 scale, `tiebreaker`); new `validation:` block (`mape_floor: {bridge: 3.0, pavement: 50.0}`, `iri_tolerance: 10.0`); new `review_thresholds:` block (`interval_width_rating_points: 2.0`, `interval_width_iri: 40.0`) for R18.3/R18.4. Existing bridge keys untouched. |
| `configs/pipeline.yaml` | new | per-stage random seeds for R9.3 |
| `configs/bedrock.yaml` | new | every key in R22.1, with the Permitted_Model_Set recorded adjacent to the Primary_Model key and the selection rationale (R22.15) |
| `configs/feature_labels.yaml` | new | Feature_Label_Map; its path comes from `bedrock.yaml`, not from source (R14.12 glossary) |
| `configs/deploy.yaml` | new | Artifact_Bucket_Mode, bucket name, alarm topic ARN, tags `Project`/`Spec`/`ManagedBy`/`CostCenter` (R22.2) |
| `configs/tuning.yaml` | new, P2 | Tuning_Config per R28 — written, `enabled: false` |
| `.env.example` | **extended** | every `BEDROCK_*` and `DEPLOY_*` variable with a non-credential placeholder and the config key it overrides (R22.7) |
| `requirements.lock.txt` | new | exact `==` pins for R9.7 (Decision D12) |

No AWS access key identifier or secret access key value appears in any of these files, in `infra/`, or in the container image (R22.6).

## Correctness Properties

*A property is a characteristic or behavior that should hold true across all valid executions of a system — essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees.*

These 22 properties are the consolidated result of analyzing every acceptance criterion for testability and then eliminating logical redundancy. Requirements 24.7–24.10 seed four of them directly (P16, P17, P18, and the generator contract); the rest are derived from the same analysis. Criteria that are documentation content, Streamlit rendering, declarative infrastructure, or external AWS service behavior are covered by unit, snapshot, and integration tests instead — see Testing Strategy.

### Property 1: IRI condition derivation is total, exclusive, and algebraically exact

*For any* finite non-negative IRI value, the feature engine assigns exactly one `current_condition` of `Good`, `Fair`, or `Poor` agreeing with the thresholds Good < 95, Fair 95–170 inclusive, Poor > 170; `distance_to_poor` equals 170 minus the IRI value exactly; and `near_poor` is true if and only if `distance_to_poor` is greater than 0 and at most 15.

**Validates: Requirements 2.1, 2.2, 2.3**

### Property 2: Extreme-value flagging never removes an observation

*For any* pavement observation frame, the flagged output holds exactly as many rows as the input, and `iri_extreme_flag` is true for an observation if and only if its `current_iri` falls outside the inclusive range 0 to 400.

**Validates: Requirements 2.4**

### Property 3: Trend features are order-invariant and predecessor-correct

*For any* set of pavement segment histories, computing trend features on a row-permuted copy of the frame produces the same result as computing them on the frame sorted by `challenge_segment_id` ascending then `measurement_sequence` ascending; and within every segment, `iri_change_prev` at an observation equals that observation's IRI minus the IRI of its immediate predecessor in that ordering.

**Validates: Requirements 2.5**

### Property 4: First measurements carry explicit missing trend features

*For any* set of pavement segment histories, every observation holding the minimum `measurement_sequence` within its `challenge_segment_id` has an explicit missing value for each trend feature and a prior-measurement count of exactly 0.

**Validates: Requirements 2.6**

### Property 5: Presence indicators distinguish a recorded zero from a missing measurement

*For any* frame of distress measurements, each `*_present` indicator is true if and only if the corresponding measurement is non-null — so a recorded value of exactly 0.0 yields a present indicator of true — and every categorical encoding maps null inputs, and only null inputs, to the explicit missing category.

**Validates: Requirements 2.7, 2.8**

### Property 6: Features never depend on future observations

*For any* segment or bridge history and *any* observation index within it, perturbing the source values of every strictly later observation leaves the computed feature vector at that index unchanged.

**Validates: Requirements 6.3**

### Property 7: Retention decisions bound both the model and the display boundary

*For any* diagnostics table with arbitrary KEEP and DROP assignments, the resolved model feature set and the resolved dashboard display field set each intersect the DROP set only within the recorded `derivation_source_columns` allowlist, every retained column carries the role the diagnostics table assigns it, and the resolved feature set intersects the label-derived column list nowhere for either asset class.

**Validates: Requirements 1.3, 1.4, 6.4, 8.2**

### Property 8: Count verification reports the measured value and fails loudly

*For any* loaded pavement table whose row count, identifier uniqueness, or labeled-row count differs from the expected value, the loader exits with a non-zero status and its message states both the measured value and the expected value; and for a table matching all three, it exits zero.

**Validates: Requirements 1.8**

### Property 9: The label join preserves every history row

*For any* pavement history frame and *any* subset of its identifiers carrying labels, the joined output holds exactly as many rows as the history frame, and the set of rows marked labeled equals exactly the supplied label identifier set.

**Validates: Requirements 1.2**

### Property 10: Predicted values stay inside their declared domain at every stage

*For any* feature frame, including frames containing extreme, non-finite, and missing values, every predicted next-IRI value is finite and at least 0, every predicted probability is finite and within 0.0 to 1.0 inclusive, every predicted bridge rating written to a submission file is within 0 to 9 inclusive, and no written submission cell is null.

**Validates: Requirements 3.2, 4.1, 7.7**

### Property 11: Prediction intervals are ordered and non-negative

*For any* feature frame, every produced prediction interval satisfies lower bound not greater than upper bound, and every pavement lower bound is at least 0.

**Validates: Requirements 3.5**

### Property 12: Identifier coverage is exact at every stage

*For any* set of required observation identifiers and *any* subset of them for which model features resolve, the produced output contains each required identifier exactly once and no other identifier, unresolvable identifiers remain present carrying a documented fallback prediction, and the reported fallback row count equals the number of unresolvable identifiers.

**Validates: Requirements 3.6, 7.1, 7.3, 7.4, 7.9**

### Property 13: Identifier text survives the round trip

*For any* identifier string, including strings with leading zeros and long purely numeric strings, reading the evaluation file, building the submission, and reading the submission back yields identifier text byte-identical to the original.

**Validates: Requirements 7.8**

### Property 14: Submission output is byte-identical across runs

*For any* prediction frame, two Submission_Builder runs over identical artifacts and configuration produce byte-identical files, including after the input row order is permuted and including across the configured random seeds recorded for the run.

**Validates: Requirements 7.10, 9.3**

### Property 15: Risk scoring, tiering, and ranking are bounded, monotone, and deterministic

*For any* prediction frame and *any* weight vector summing to 1.0, every pavement risk score is finite and within 0.0 to 100.0 inclusive; for *any* two scores where the first is at least the second, the tier assigned to the first is no less severe than the tier assigned to the second, and every assigned tier is drawn from the configured vocabulary; the per-tier counts sum to the number of scored observations; and for *any* permutation of the input rows, including frames with duplicate risk scores and duplicate AADT values, the emitted identifier ordering is identical and risk score is non-increasing along it.

**Validates: Requirements 5.1, 5.2, 5.3, 5.9**

### Property 16: Top-k contributing factors are the true top k by absolute magnitude

*For any* vector of contribution values and *any* magnitude filter, the emitted factor list holds exactly the smaller of k and the number of qualifying factors, its absolute contribution values are non-increasing, and no omitted qualifying factor has a larger absolute contribution than any included factor.

**Validates: Requirements 5.5, 14.4**

### Property 17: Feature labels are substituted with no raw name surviving

*For any* raw feature name and *any* Feature_Label_Map, the emitted label is the mapped value when the name is present in the map and the space-separated rendering of the raw name otherwise; and *for any* Prediction_Context and label map, no underscore-delimited raw feature name appears anywhere in the built prompt.

**Validates: Requirements 5.7, 14.12**

### Property 18: Asset identifiers never span partitions

*For any* observation frame, *any* group column, and *any* number of partitions, the group identifier sets of the partitions are pairwise disjoint, the partition row counts sum to the input row count, and where a temporal split is applied, the maximum sequence value in the training partition of an asset does not exceed the minimum sequence value in its evaluation partition. Where an overlap is injected, the split builder exits non-zero and names exactly the smaller of 20 and the overlap size, each named identifier genuinely in the overlap.

**Validates: Requirements 6.1, 6.2, 6.6, 4.12, 7.6**

### Property 19: Forbidden claims are detected under every configured variation, and only on whole words

*For any* configured Forbidden_Claim phrase, *any* of its configured inflectional or copula variants, *any* surrounding sentence, *any* letter case, *any* adjacent punctuation, and *any* negation term placed in the same sentence, the Output_Validator reports a Forbidden_Claim and names the matched phrase; and for any sentence in which the phrase occurs only as a substring inside a longer word, it reports no Forbidden_Claim.

**Validates: Requirements 15.2, 15.3, 15.4**

### Property 20: The Fallback_Narrative is always safe, always complete, and always identical

*For any* generated Prediction_Context of either asset class, including contexts with omitted interval bounds and with fewer than three contributing factors, the Fallback_Narrative contains no configured Forbidden_Claim in any letter case, contains at least one configured uncertainty expression, states every element the context supplies and names every element it does not, holds between 40 and 150 whitespace-delimited words, and is byte-identical across repeated generation from the same context.

**Validates: Requirements 16.10, 16.11, 16.12, 24.7**

### Property 21: Every degradation path yields a fallback-sourced result and the session latch holds

*For any* Prediction_Context and *any* failure mode drawn from an unavailable client, a disabled enable flag, an IAM denial, an expired credential, an unresolvable credential chain, an exhausted token budget, a detected Forbidden_Claim, and an absent uncertainty expression, the returned Narrative_Result carries a source indicator of `fallback`, a status drawn from the configured vocabulary, non-negative token counts, a measured word count equal to the whitespace-delimited word count of its text, and a non-empty prompt version identifier; no exception reaches the caller; and *for any* number of subsequent requests in the same session following a credential or IAM failure, no further Bedrock invocation occurs.

**Validates: Requirements 13.6, 13.10, 13.11, 14.11, 15.5, 15.7, 16.7, 16.8, 16.9, 25.2**

### Property 22: Cache keys are canonical, and a cached context invokes Bedrock exactly once

*For any* Prediction_Context, the cache key is identical for two contexts whose canonical serialized forms are equal — including contexts differing only in field construction order and contexts whose numeric fields differ only beyond the sixth decimal place — and differs whenever the canonical forms differ in any included field; and *for any* Prediction_Context, two consecutive Narrative_Generator calls with an unchanged context, model identifier, and prompt version produce exactly one stubbed Bedrock invocation, return identical narrative text, and return a source indicator of `cache` on the second call. No result whose status is other than `ok` is written to either cache layer.

**Validates: Requirements 16.1, 16.2, 16.3, 16.5, 24.8, 24.9**

### Additional properties earning their place

The 22 above are the consolidated set. Six more are worth building and are listed here separately because they cover the validation and configuration layers rather than the modeling and narrative core.

### Property 23: Regression metric identities hold and degenerate cases are marked unavailable

*For any* pair of true and predicted value vectors, R_Squared equals 1 minus the residual sum of squares over the total sum of squares; Adjusted_R_Squared equals 1 minus the quantity 1 minus R_Squared times the ratio of the row count minus 1 to the row count minus the feature count minus 1; the MAPE excluded and included counts sum to the row count with no contribution from any true value below the floor; Within_Tolerance_Percentage equals the mean of the indicator that absolute error is at most the tolerance, and is non-decreasing in the tolerance; and where the evaluation partition holds fewer than 2 distinct true values or every true value falls below the MAPE floor, the affected metric is recorded unavailable with a non-empty reason and no numeric value.

**Validates: Requirements 26.1, 26.2, 26.4, 26.5, 26.6, 26.16**

### Property 24: Classification metric identities hold and interval coverage counts boundaries as covered

*For any* true label vector, probability vector, and decision threshold, the confusion matrix cells sum to the row count, recall equals true positives over actual positives, specificity equals true negatives over actual negatives, balanced accuracy equals their mean, each confusion-matrix row's percentages sum to 100.0 within 0.1, the Brier score equals the mean squared probability error, the selected threshold's F1 is at least the F1 of every other swept candidate, and Baseline_Lift_Percentage equals the model value minus the baseline value over the baseline value times 100 with a zero baseline reported unavailable. *For any* triple of true values and interval bounds, empirical Interval_Coverage equals the fraction of observations satisfying lower bound at most true value at most upper bound, counting boundary equality as covered, and the reported signed difference equals empirical minus nominal.

**Validates: Requirements 4.5, 26.7, 26.9, 26.10, 26.11, 26.12**

### Property 25: Every reported metric carries provenance, and every group partitions the data

*For any* evaluation frame and *any* disaggregation group column, every metric the Metrics_Report marks available carries a positive integer evaluation row count; the per-group evaluation row counts sum to the total evaluation row count; a group is labeled low-confidence if and only if its evaluation row count is below 30; and every plain-language interpretation is non-empty, states its numeric value, and contains no term from the configured statistical-jargon exclusion list.

**Validates: Requirements 26.13, 26.15, 26.17, 4.11, 18.7**

### Property 26: Class-imbalance and prevalence arithmetic is exact

*For any* label vector holding at least one positive and one negative, the reported positive and negative counts sum to the vector length, the reported prevalence equals positive count over length, and the applied `scale_pos_weight` equals negative count over positive count; and *for any* single-class vector, the treatment is applied without a division error and the affected metrics are marked unavailable.

**Validates: Requirements 4.4, 4.6, 26.16**

### Property 27: Configuration resolution follows precedence and invalid values stay invalid

*For any* configuration key and *any* combination of an environment variable value, a file value, and a documented default, the resolved value is the first present and non-empty value in that precedence order. *For any* key and *any* value outside its declared range or type, and for any resolution where the per-session output token maximum is below the per-invocation maximum, the resolver raises an error naming the key, the resolved value, and the valid range, and raises the identical error on every subsequent resolution in that process. *For any* disagreeing environment and file value pair and *any* number of resolutions, exactly one log record is emitted.

**Validates: Requirements 22.3, 22.4, 22.5, 14.10**

### Property 28: Artifact reads resolve to one location and degrade without raising

*For any* prefix drawn from `artifacts`, `predictions`, `submission`, `reports` and *any* file name, the read resolves to the Artifact_Bucket prefix when `S3_BUCKET` is set to a non-empty value and to the corresponding local path under the repository root otherwise, never a mixture. *For any* number of stubbed read failures, the attempt count is the smaller of failures plus one and three; on exhaustion an empty dataset is returned together with a message naming the prefix and the file name, and no exception reaches the caller. *For any* absent artifact, the produced message names both the file path and the command that produces it.

**Validates: Requirements 8.9, 10.7, 22.11, 22.12, 27.12**

### Explicitly not property-tested

| Area | Why not | Instead |
| --- | --- | --- |
| CDK stack resources (R20.10–20.15, 21.1–21.7, 22.8–22.9, 23.2, 25.9–25.11) | Declarative configuration, not a function. The synthesized template is deterministic, so 100 iterations equal 1. | One `cdk synth`, then structural assertions over `infra/cdk.out/*.template.json` |
| The IAM wildcard scan (R21.8, R24.11) | High value but a snapshot assertion over one deterministic template | Single test naming each offending logical resource identifier |
| App Runner health, ECR lifecycle, bootstrap state, CloudFormation rollback (R20.16–20.17, R23.1, R23.3–23.5) | AWS service behavior, not ours; real cost per iteration | One recorded live run, results in `outputs/reports/iac_deployment.json` |
| Preflight checks (R20.5–20.9, R25.12, R28.4) | External-service probes with no meaningful input variation | Integration test with stubbed boto3 clients per outcome value |
| Live Bedrock invocation (R24.12–24.13) | One real call, skipped when credentials or access are absent | Single integration test asserting no Forbidden_Claim and at least one uncertainty expression, never exact text |
| Documentation content (R2.9, R9.5–9.9, R11.2–11.4, R11.6–11.7, R12.1–12.3, R12.6, R15.11, R18.1–18.5, R18.8–18.11, R19.1–19.5, R22.15, R23.6–23.11, R29.1–29.4, R29.7–29.8) | Fixed text; nothing varies | Text-presence unit tests, one per required statement |
| Streamlit widget placement (R8.1, R8.3, R8.4, R8.6, R17.1–17.2, R17.7–17.11, R27.2–27.4, R27.6–27.9) | Rendering, not computation | Example tests on the pure helper beneath each widget; the chart contract (R12.4–12.8) is property-tested through the single `render_chart` wrapper |
| SageMaker tuning (R28) | P2, not built. Every model produces valid predictions with configured defaults per R28.7. | Deferred; design recorded |

## Error Handling

Each row states the trigger, the required response, and the requirement that demands it. The common shape: **name the thing, name the fix, keep rendering, exit zero unless the failure invalidates the run.**

### Data and pipeline

| Trigger | Response | Requirement |
| --- | --- | --- |
| Loaded row count, identifier uniqueness, or labeled count differs from expected | Report measured **and** expected value; `SystemExit(1)` | 1.8 |
| An asset identifier appears in two split partitions | `SystemExit(1)` naming up to 20 identifiers | 6.6 |
| Fewer than 500 labeled pavement rows | Report the count as insufficient; mark every emitted metric provisional; continue | 3.9 |
| An evaluation partition holds fewer than 30 positives | Label every metric for it low-confidence with the positive count; continue | 4.11, 18.7 |
| Model features missing for an inference row | Impute, return a probability, set `low_confidence`; never raise | 4.10 |
| SHAP unavailable for the fitted model family | Emit permutation importance; name the method in the output | 5.6 |
| Model features unresolvable for a required submission identifier | Write the documented fallback, mark the row fallback-derived, keep the identifier present | 7.9 |
| Submission verification finds a missing, unexpected, or duplicate identifier | `SystemExit(1)`; report each count; name up to 20 examples per class | 7.6 |
| A metric cannot be computed (all truths below the MAPE floor, fewer than 2 distinct truths, no interval present, single outcome class) | Record unavailable with a `Metric_Unavailable_Reason`; emit no numeric value | 26.16 |
| Any pipeline stage exits non-zero | Stop; name the failing stage; write `pipeline_run.json`; exit non-zero | 9.2 |

### Missing artifacts in the dashboard

One code path, one message shape, used by every view (`artifact_io.missing_artifact_message`): *"`outputs/<prefix>/<name>` not found. Produce it with: `make <target>`."* The affected view renders with an empty dataset; **every other view renders without an error state**. This covers R8.9 (pavement prediction or prioritization file), R10.7 (executive summary input), R27.12 (Metrics_Report), and R12.8 (a filter selection resolving to zero records, which additionally names the filters that produced it).

### Bedrock unavailable or IAM-denied

Five distinct triggers, one visible outcome — the panel shows a `Fallback_Narrative` with source `fallback`, the Disclaimer, and the Numeric_Precedence statement. No traceback, no partial page, render complete within 3 seconds of the failure result (R16.14).

| Trigger | Attempts made | Status returned | Session effect |
| --- | --- | --- | --- |
| `BEDROCK_ENABLED=false` | 0; no client created, no credential resolution attempted | `unavailable` | none |
| Credential chain resolves nothing within 5s | 0 | `unavailable` | Latch: no further invocation this session (R16.9) |
| IAM denies `bedrock:InvokeModel`, or credentials expired or invalid | 1 | `unavailable` | Latch set; at most 1 log record (R16.9) |
| Throttling, quota, or read timeout | Up to configured retries against the same model, then Inference_Profile if configured, then Fallback_Model once; hard stop at 90s total | `unavailable` on exhaustion | none |
| Any other error type | 1, no further attempt; message names the error type | `unavailable` | none |
| Token budget would be exceeded by the next invocation | 0 | `budget_exhausted` | none |
| Generated text contains a Forbidden_Claim | 1; text discarded, matched phrase logged | `rejected_unsafe` | Nothing written to either cache layer (R16.5) |
| Generated text has no uncertainty expression | 1; text discarded | `rejected_no_uncertainty` | Nothing cached |
| The Fallback_Narrative itself fails validation | 0 | Panel shows numeric values plus the Disclaimer, no prose, with an explanatory message | R16.13 |
| A cache file entry is expired, timestamp-less, or unparseable | Treated as absent; logged once per session; nothing raised | — | R16.6 |
| A configuration value is out of range | `ConfigurationError` naming key, value, and range — raised on every subsequent resolution including Streamlit reruns | — | R22.4 |

The `Bedrock_Client` never raises to its caller under any of these (R13.6).

### Deployment permission denials

Every one is runtime-discovered, recorded, and non-fatal except an identity or region mismatch.

| Trigger | Response | Requirement |
| --- | --- | --- |
| Resolved account ≠ `700587405264`, region ≠ `us-east-1`, or the STS call fails | Report resolved alongside expected; create no resource; **exit non-zero** | 20.6 |
| **App Runner creation denied** | Record the denial and the denied action in `iac_preflight.json`; leave Image_Repository and IAM resources provisioned; `docs/iac_deployment.md` directs the reader to the Local_Run_Path (run from the repository, or run the built image locally); preflight exits **zero** | 20.7, 20.9, 23.8 |
| **SageMaker training-job creation denied** | `sagemaker_training_create` outcome `unavailable`; preflight exits zero; the Model_Tuner trains locally with configured defaults and records the skip and reason in `tuning_run.json`; the pipeline exits zero | 28.4, 28.5, 28.6 |
| CDK bootstrap stack `CDKToolkit` absent | Outcome `unavailable` with the remediation command; preflight exits zero; `cdk deploy` will fail and report it | 20.7 |
| Bedrock model listing denied or timing out | Outcome `unavailable`; `BEDROCK_ENABLED` set to `false` in the service environment; the deployed dashboard serves template narratives | 20.7, 20.15 |
| Docker daemon unresponsive within 10s | Outcome `unavailable` at preflight; at deploy time the build step exits non-zero, publishes no tag, and leaves the service image reference unchanged | 20.7, 20.13 |
| CloudWatch alarm creation denied | Omit the alarm; provision log-group retention and the service unchanged; record `monitoring_create` as `unavailable` | 25.12 |
| Artifact_Bucket creation denied, or the name is owned by another account | Report the configured bucket name with the reason; exit non-zero; leave any pre-existing bucket unmodified | 22.13 |
| Container image build fails or exceeds 1800s | Exit non-zero naming the failing stage or elapsed timeout; publish no tag; leave the service image reference unchanged | 20.13 |
| Service does not pass the health check within 600s | Report the health-check path and last observed status; leave the previous revision serving; exit non-zero | 20.17 |
| **Workshop credentials expire mid-operation** | Any AWS call failing with an expired-token error is reported with the operation name and the remediation step (refresh the workshop session, re-run the target). Teardown starting with expired credentials, or with the stack in `ROLLBACK_FAILED` or `UPDATE_ROLLBACK_FAILED`, reports the detected condition, names every resource not deleted, leaves them unmodified, and exits non-zero. In the dashboard, an expired credential during a Bedrock call takes the IAM-denial path with the session latch, so a workshop session expiring mid-demo degrades to template narratives rather than an error page. | 23.5, 16.9 |
| `s3-sync-artifacts` finds a source directory absent or empty | Report which directory; exit non-zero | 22.10 |
| An S3 artifact read fails or exceeds 10s | 2 more attempts, then a message naming the prefix and file; render the view with an empty dataset; never terminate the process | 22.12 |

### Notes on defaults

`Artifact_Bucket_Mode` defaults to `reference` when absent (glossary), so a missing `configs/deploy.yaml` value never causes an accidental bucket creation. Teardown retains a referenced bucket and its contents, and deletes a created bucket's object versions and delete markers first (R23.4).

## Testing Strategy

### Dual approach

Property tests verify universal behavior over generated inputs; unit tests pin specific examples, boundaries, and error conditions. Both run in CI with no AWS credentials configured (R9.8, R24.14).

### Property-based tests

**Library**: Hypothesis, already declared in `pyproject.toml` dev extras and already used in `tests/property/` for ten bridge property suites. Not reimplemented.

**Configuration**: minimum **100 generated examples per property test** (R24.10), via `@settings(max_examples=100)`. Each correctness property is implemented as a **single** property-based test.

**Tag format**, one comment line per test:

```python
# Feature: bedrock-dashboard-iac, Property 20: For any generated Prediction_Context
# of either asset class, the Fallback_Narrative contains no configured
# Forbidden_Claim, contains at least one uncertainty expression, holds 40-150
# words, and is byte-identical across repeated generation.
@settings(max_examples=100, deadline=None)
@given(prediction_contexts())
def test_fallback_narrative_is_always_safe(context: PredictionContext) -> None:
    ...
```

**The Prediction_Context generator** (R24.10), in `tests/property/strategies.py` and shared by Properties 16, 17, 20, 21, and 22:

```python
@st.composite
def prediction_contexts(draw) -> PredictionContext:
    asset_class = draw(st.sampled_from(["bridge", "pavement"]))
    if asset_class == "bridge":
        current = draw(st.floats(0.0, 9.0, allow_nan=False))
        predicted = draw(st.floats(0.0, 9.0, allow_nan=False))
    else:
        current = draw(st.floats(0.0, 3000.0, allow_nan=False))
        predicted = draw(st.floats(0.0, 3000.0, allow_nan=False))
    prob = draw(st.floats(0.0, 1.0, allow_nan=False))
    lo = draw(st.floats(0.0, 3000.0, allow_nan=False))
    hi = draw(st.floats(min_value=lo, max_value=3000.0, allow_nan=False))
    risk_max = 100.0 if asset_class == "pavement" else 1.0
    factors = draw(st.lists(contributing_factors(), min_size=0, max_size=20))
    return PredictionContext(
        asset_class=asset_class, asset_id=draw(identifier_strings()),
        current_condition=current, predicted_condition=predicted,
        deterioration_probability=prob,
        interval_lower=lo, interval_upper=hi,
        risk_score=draw(st.floats(0.0, risk_max, allow_nan=False)),
        priority_tier=draw(st.sampled_from(PAVEMENT_TIERS)),
        contributing_factors=tuple(sorted(factors,
                                  key=lambda f: -abs(f.contribution))),
    )
```

`identifier_strings()` deliberately generates leading zeros, long numeric strings, and mixed alphanumerics so Property 13 exercises the dtype-coercion failure mode. `contributing_factors()` generates raw names both present in and absent from the label map, and labels containing punctuation and words that are substrings of forbidden phrases, so Property 20 is adversarial rather than cooperative.

**Property test map** (`tests/property/`):

| File | Properties |
| --- | --- |
| `test_property_pavement_features.py` | 1, 2, 3, 4, 5 |
| `test_property_pavement_leakage.py` | 6, 7, 18 |
| `test_property_pavement_loader.py` | 8, 9 |
| `test_property_pavement_predictions.py` | 10, 11 |
| `test_property_submission.py` | 12, 13, 14 |
| `test_property_pavement_risk_score.py` | 15 |
| `test_property_explain_labels.py` | 16, 17 |
| `test_property_output_validator.py` | 19 |
| `test_property_fallback_narrative.py` | 20 (R24.7) |
| `test_property_narrative_degradation.py` | 21 |
| `test_property_narrative_cache.py` | 22 (R24.8, R24.9) |
| `test_property_validation_metrics.py` | 23, 24, 25, 26 |
| `test_property_config_resolution.py` | 27 |
| `test_property_artifact_io.py` | 28 |

### Unit tests

Named requirement obligations (`tests/unit/`), plus example and boundary coverage for everything not property-tested.

| File | Covers |
| --- | --- |
| `test_pavement_loader.py` | R24.1 — DROP exclusion, join row preservation, id uniqueness, verification failure exit and message |
| `test_pavement_feature_engine.py` | R24.2 — IRI_Class at exactly **94, 95, 170, 171**; first-observation missing trend features and prior count 0 |
| `test_pavement_regression.py` | huber objective configured, quantile ordering, `save`/`load` feature-order round trip, persistence baseline |
| `test_pavement_classification.py` | `scale_pos_weight` computation, threshold criterion recorded, calibration bins tile [0,1], secondary-label low-confidence label |
| `test_pavement_prioritization.py` | Tier boundary values, tie-break with duplicate score and duplicate AADT, summary count sum |
| `test_validation_metrics.py` | Each metric formula on hand-computed fixtures; every `Metric_Unavailable_Reason` branch |
| `test_submission_build.py` | R24.3 on the **real files** — every one of the 45,126 `pavement_observation_id` and every `inspection_observation_id` appears exactly once; every value in domain |
| `test_split_asset_class.py` | R24.4 — no identifier in two partitions, both asset classes; existing bridge call sites unchanged |
| `test_bedrock_client.py` | Attempt ladder per error category, backoff schedule, 90s ceiling, unresolvable credentials, token defaults |
| `test_narrative_generator.py` | R24.5 — **one case per status**: `ok`, `rejected_unsafe`, `rejected_no_uncertainty`, `unavailable`, `budget_exhausted`, `insufficient_input`; each asserting the status, the source indicator, and the stubbed invocation count |
| `test_output_validator.py` | R24.6 — each configured phrase inside a surrounding sentence in mixed case, the matched phrase reported, and a clean text with an uncertainty expression reported passing; 200 ms timing on a 4,000-character input |
| `test_dashboard_registry.py` | Existing seven pages retained in order (R8.8); `model_validation` registered (R27.1); R9.10 resolution complete for every module |
| `test_chart_contract.py` | `render_chart` rejects missing axis titles, caption, or record count; zero-record path names the filters |
| `test_docs_content.py` | Every documentation criterion, including R29.8's assertion that the R29.1 text is in `docs/limitations.md` and the R29.2 text is in the About page source |

### Infrastructure tests

- `infra/test/synth-iam.test.ts` — R21.8 and R24.11. Runs `cdk synth`, walks every IAM policy statement in the template, fails naming each logical resource identifier that combines `Effect: Allow` with a wildcard action and a wildcard resource, and asserts `Resource: "*"` appears only in the `ecr:GetAuthorizationToken` and `cloudwatch:PutMetricData` statements.
- `infra/test/synth-resources.test.ts` — structural assertions for R20.10, R20.14, R22.8/22.9, R23.2, R25.9–25.11 against `cdk.out/*.template.json`.
- `cdk synth` runs in CI with **no credentials and no bootstrapped environment** (R20.4, R24.14).

### Integration tests

`tests/integration/`, additive to the two existing files.

- `test_pipeline_both_assets.py` — one `make pipeline` run on a reduced fixture; asserts a zero exit, all 15 stages recorded in `pipeline_run.json`, and both Metrics_Report paths present (R9.1, R26.18).
- `test_bedrock_live.py` — **R24.12**: one real Primary_Model invocation with a fixed Prediction_Context within the configured timeout; asserts no Forbidden_Claim in any letter case and at least one uncertainty expression; never asserts exact text. **R24.13**: reports `pytest.skip` naming the reason when credentials do not resolve or the invocation returns an access denial — a skip, never a failure.
- `test_preflight_outcomes.py` — stubbed boto3 clients producing each outcome value; asserts `iac_preflight.json` is written on every termination path and that only an identity or region mismatch exits non-zero.

### CI

`.github/workflows/ci.yml` gains a Node 20 job step. Final shape (R9.8, R24.14):

| Step | Command | Fails the workflow |
| --- | --- | --- |
| Lint | `ruff check src/ tests/` | yes |
| Type-check | `mypy src/` | yes |
| Python tests | `pytest tests/ --cov=src --cov-report=term-missing` | yes |
| IaC install | `cd infra && npm ci` | yes |
| IaC synth | `cd infra && npx cdk synth` | yes |
| Synth assertions | `cd infra && npm test` | yes |

No AWS credentials are configured for the job. `test_bedrock_live.py` therefore skips in CI, which is the R24.13 behavior.

## Build Sequence

The design maps linearly onto the Time-Constrained Build Guidance order. Each step names the components, the artifacts that prove it done, and its requirements.

### P0 — a complete, defensible submission

| # | Step | Components | Proof of completion | Requirements |
| --- | --- | --- | --- | --- |
| 1 | Pavement loading and column selection | C1, `configs/pavement.yaml` | `pavement_clean.parquet` at 135,234 rows; `pavement_column_manifest.json`; verification exits zero | 1 |
| 2 | Pavement features | C2, `src/pavement/direction.py` | `pavement_features.parquet`; `pavement_feature_manifest.json` showing trend non-null fractions | 2 |
| 3 | Split contract extension | C7 | `split_manifest_pavement.json`; existing bridge tests still green | 6 |
| 4 | IRI_Regressor | C3 | `pavement_regression_metrics.json` with RMSE/MAE against the persistence baseline (MAE 6.99 to beat), the huber treatment named, and the two stratified metric pairs | 3 |
| 5 | IRI_Classifier | C4 | `pavement_classification_metrics.json` with PR-AUC as primary, 5-fold mean ± std, the selected threshold and criterion, `scale_pos_weight`, calibration bins | 4 |
| 6 | Pavement prediction | C6 | `pavement_predictions.csv` covering all 45,126 test ids plus the 7,836 labeled ids; `validation_predictions_pavement.parquet` | 3.6, 4.1, 4.10 |
| 7 | Pavement prioritization and explanations | C5 | `prioritized_pavement.csv`; `pavement_prioritization_summary.json` | 5 |
| 8 | Bridge validation-prediction emitter | C8 `emit_validation_predictions` | `validation_predictions_bridge.parquet`; `bridge_classification_metrics.json` — closes OQ-2 | 26.7, 26.8 |
| 9 | Model_Validator | C8, `configs/prioritization.yaml` `validation:` block | `model_validation_bridge.json`; `model_validation_pavement.json` | 26 |
| 10 | **Submission outputs** | C9 | `pavement_predictions.csv` at exactly 45,126 rows; `bridge_predictions.csv`; `submission_verification.json` with zero discrepancies | **7** |
| 11 | Dashboard pavement coverage | C15 pavement pages, `artifact_io`, `pavement_loader` | 9 registered pages; both pavement views render; every missing-file path shows the named message | 8 |
| 12 | Reproducible pipeline | C10, `requirements.lock.txt`, README, `.dockerignore` | `make pipeline` exits zero; `pipeline_run.json` records all 15 stages; R9.10 module table in README | 9 |

Step 10 is the one whose omission makes the submission incomplete rather than merely weaker. Steps 1–7 exist to make step 10 possible; step 9 exists to make it credible.

### P1 — rubric value

| # | Step | Components | Requirements |
| --- | --- | --- | --- |
| 13 | Model validation view | Register and extend `model_validation.py`; `render_chart` contract | 27, 12.4–12.8 |
| 14 | Executive summary | `executive_summary.py` | 10 |
| 15 | Bedrock narrative components | C11, C12, `configs/bedrock.yaml`, `configs/feature_labels.yaml`, `narrative_panel.py` | 13, 14, 15, 16, 17 |
| 16 | Responsible AI documentation | `docs/limitations.md`, `docs/tools_and_resources.md`, About page | 18, 29 |
| 17 | Cross-asset comparison | `cross_asset.py`, functional-class crosswalk | 11 (partial — see OQ-1) |
| 18 | Demo path and accessibility | `docs/demo_walkthrough.md`, `CB_SAFE_PALETTE` | 12 |
| 19 | Platform evolution and planner export | `docs/platform_evolution.md`, `export.py` | 19 |
| 20 | Deployment | C13, C14, `scripts/iac_deploy.sh`, `configs/deploy.yaml`, `docs/iac_deployment.md` | 20, 21, 22, 23 |
| 21 | Tests | All property, unit, infra, and integration suites; CI update | 24 |

Step 15 depends on step 14 only for placement, not for function, so it can start as soon as `prioritized_pavement.csv` exists. Step 20 is last because it depends on the container being able to read every artifact the earlier steps produce, and because its outcome is partly outside our control (OQ-6).

### P2 — designed, not built

Requirement 25 (CloudWatch token metrics, batch generation, monitoring alarms) and Requirement 28 (SageMaker Automatic Model Tuning). Both are specified above — `Metric_Namespace` grants are already in the Instance_Role, the alarm is already in the stack behind a denial check, `configs/tuning.yaml` ships with `enabled: false`, and the `sagemaker_training_create` preflight check already runs. Every model named in Requirements 3, 4, and 26 produces valid predictions with its configured default hyperparameters and no Tuning_Job (R28.7), so dropping P2 in full costs no challenge deliverable.
