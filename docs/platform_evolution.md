# Platform Evolution: Prototype to Statewide Asset-Health Platform

This document describes the phased pathway from the current predictive asset maintenance prototype to a production statewide capability serving DelDOT's inspection, maintenance, and capital-planning workflows.

## Phased Pathway

### Phase 1 — Current Prototype (Months 0–3)

The system as delivered: two trained models (bridge and pavement) producing priority-ranked work lists from historical NBI and HPMS data, served through a Streamlit dashboard on a single App Runner instance. Data is batch-loaded from CSV/Parquet artifacts stored in S3. AWS Bedrock generates narrative explanations on demand. Infrastructure is reproduced from a single CDK stack.

**Capability:** Offline prioritization for the next inspection cycle.
**Data sources:** NBI bridge inspections (biennial), HPMS pavement history (annual).
**AWS services:** App Runner, S3, Bedrock, ECR, CloudWatch.

### Phase 2 — Real-Time Integration (Months 3–12)

Connect the models to DelDOT's live data feeds. Bridge inspection records flow from the FHWA National Bridge Inventory portal as they are filed; pavement IRI measurements arrive from automated profiling vans within days of collection. An event-driven pipeline triggers re-scoring whenever new measurements land, and the dashboard reflects current risk within hours rather than months.

**Capability:** Continuous risk scoring tied to the inspection reporting cadence.
**Data sources:** Live NBI submissions via FHWA API, automated IRI profiler telemetry, DelDOT maintenance management system (MMS) work-order completions.
**AWS services:** EventBridge, Step Functions, Lambda (pipeline orchestration), RDS or DynamoDB (prediction store), CloudFront (dashboard CDN).

### Phase 3 — Statewide Deployment (Months 12–24)

Expand asset coverage to culverts, sign structures, and roadside hardware. Incorporate additional sensor data (strain gauges, traffic counters, weather stations). Federate access across all three DelDOT districts with role-based views. Publish a public transparency layer showing aggregate network health without exposing individual asset risk scores.

**Capability:** Enterprise asset-health platform covering all inspectable infrastructure classes.
**Data sources:** IoT sensor streams, GIS asset registry, weather and climate projections, work-order and budget actuals from the capital program.
**AWS services:** IoT Core, Kinesis Data Streams, SageMaker (managed retraining), QuickSight (public transparency portal), Cognito (federated access).

## Stakeholder Groups

| Stakeholder | Role | Platform Usage |
|---|---|---|
| Bridge maintenance engineers | Inspect and repair bridges on a biennial cycle | Consume the bridge priority list to sequence upcoming inspections by predicted risk, focusing field time on structures most likely to have deteriorated |
| Pavement management engineers | Plan resurfacing and rehabilitation projects | Use the pavement priority list and predicted IRI trajectories to identify segments approaching the Poor threshold before they cross it |
| District maintenance supervisors | Allocate crews and equipment across a geographic area | Filter the work list by district to match crew availability against predicted demand and defer low-risk assets to the next cycle |
| Capital programming / planning division | Set multi-year budgets and project selection criteria | Export prioritized lists into the Transportation Improvement Program (TIP) workflow to justify funding requests with quantified deterioration risk |
| Public transparency office | Report network health to legislature and public | View aggregate tier counts and trend charts without individual asset scores, supporting accountability reporting |

## Workflow Consumption Points

The model outputs enter DelDOT's existing processes at two specific points:

1. **Inspection scheduling.** At the start of each biennial bridge inspection cycle and each annual pavement survey campaign, district planners pull the current priority-ranked list. Segments and structures in the Critical and High tiers are scheduled first, ensuring that limited field-crew days target the assets most likely to have deteriorated since the last measurement. The ranked list does not replace the federal inspection mandate — every bridge is still inspected within the required interval — but it sequences inspections so that emerging problems are caught earlier rather than later in the cycle.

2. **Budget planning.** During the annual capital-programming process, the planning division exports the prioritized work list as a CSV and imports it into the existing project-scoring spreadsheet that feeds the TIP. The predicted deterioration probability and risk score columns provide a quantitative input alongside the current condition rating, supporting project-selection decisions that were previously based solely on last-observed condition.

## Adoption Barriers and Mitigations

| Barrier | Description | Mitigation |
|---|---|---|
| Data quality and latency | Pavement IRI data arrives annually; bridge inspections are biennial. Stale inputs reduce prediction relevance between measurement cycles. | Phase 2 introduces event-driven re-scoring. In the interim, the dashboard displays the data vintage alongside every prediction and flags assets whose last measurement is older than the expected cycle. |
| Trust in ML predictions | Field engineers may distrust model outputs that contradict their professional judgment or that they cannot explain. | Every prediction is accompanied by ranked contributing factors (SHAP), a prediction interval quantifying uncertainty, and a disclaimer that the output supports — but does not replace — engineering judgment. Pilot the system alongside existing processes for one full inspection cycle before using it to change scheduling. |
| Staff capacity and training | District offices have limited time for new tools; turnover means retraining is ongoing. | The dashboard is a browser link requiring no installation. A documented 5-minute demo walkthrough covers the primary workflow. Embed a 30-minute training module into the existing annual inspector orientation. |
| Procurement and IT governance | Deploying a new system through DelDOT IT requires security review, ATO, and budget approval. | The single-stack CDK deployment minimizes the operational surface. The least-privilege IAM roles and App Runner's managed patching reduce the security-review burden. Budget impact is minimal: one App Runner instance and pay-per-use Bedrock invocations. |
| Ongoing model monitoring | Model accuracy degrades as the built environment changes — resurfacing programs, new construction, climate shifts. | Implement the retraining cadence described below with automated drift alerts so degradation is detected before it affects decisions. |

## Retraining and Drift-Monitoring Cadence

- **Quarterly retraining.** Every three months, retrain both models on the latest available labeled data. Compare hold-out metrics (MAE, PR-AUC) against the previous quarter. If MAE increases by more than 10% relative or PR-AUC drops below 0.10, escalate to the data science team for investigation before promoting the new model.

- **Monthly drift checks.** Each month, compute prediction-distribution statistics (mean, standard deviation, tier-count distribution) on the current scoring run and compare against the baseline distribution from the most recent training run. Flag covariate drift (Kolmogorov–Smirnov statistic > 0.05 on any top-10 feature) or concept drift (observed deterioration rate in newly labeled data deviating from predicted rate by more than 2 percentage points).

- **Annual review.** Once per year, review feature importance rankings, the IRI threshold boundaries (Good/Fair/Poor), and the risk-score tier cutoffs with domain engineers. Adjust if Delaware's network composition or maintenance practices have shifted materially since the last calibration.
