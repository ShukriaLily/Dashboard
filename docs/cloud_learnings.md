# Cloud Computing Platform — Learnings & Reflections

This document describes the AWS cloud computing platform used for the Predictive Bridge Maintenance system, covering service selection rationale, configuration decisions, cost analysis, lessons learned, and production recommendations.

---

## 1. Services Used

| Service | Role | Justification |
|---------|------|---------------|
| **Amazon S3** | Data lake and artifact storage | Durable, versioned storage for raw data, processed features, trained models, and prediction outputs |
| **Amazon SageMaker** | Model training compute | Managed ML training with configurable instance types; no infrastructure management |
| **AWS App Runner** | Dashboard hosting | Fully managed container service with auto-scaling, HTTPS, and zero-ops deployment |
| **Amazon ECR** | Container registry | Private Docker image storage integrated with App Runner and SageMaker |
| **Amazon CloudWatch** | Monitoring and alerting | Unified metrics, logs, and alarms for dashboard health and training job status |

### Service Interaction Flow

```
Raw Data → S3 (versioned) → SageMaker Training Job → Model Artifacts → S3
                                                                        ↓
ECR (Docker Image) → App Runner (Dashboard) ← reads artifacts from → S3
                            ↓
                     CloudWatch (metrics + alerts)
```

---

## 2. Why Each Service Was Chosen

### Amazon S3 — Data and Artifact Storage

**Why S3 over alternatives:**
- **Versioning** enables full reproducibility: every data file and model artifact can be traced to its exact version at any point in time
- **Durability** (99.999999999% — 11 nines) ensures we never lose training data or model artifacts
- **Cost-efficient tiering**: raw data rarely accessed after processing moves to Infrequent Access; old versions archive to Glacier automatically
- **Native integration** with SageMaker (training input/output channels) and App Runner (runtime data access via boto3)

**Alternative considered:** EFS (Elastic File System) — rejected because we don't need POSIX semantics, and S3's object model is simpler for ML artifact management.

### Amazon SageMaker — Model Training

**Why SageMaker over raw EC2:**
- **Managed lifecycle**: instances spin up only during training and shut down automatically — no idle compute charges
- **Built-in experiment tracking**: hyperparameters, metrics, and artifacts are logged without additional tooling
- **Spot instance support**: can reduce training costs by 60-70% for fault-tolerant workloads
- **Scalability path**: same job definition works for single-instance and distributed training

**Why not SageMaker for this prototype specifically:**
- Our dataset is small (1,025 training rows, 875 test observations). Training completes in under 2 minutes on a laptop. SageMaker adds ~3 minutes of container startup overhead for this workload.
- For this project, local training (or a single EC2 t3.large instance) was more practical. SageMaker was configured to demonstrate scalability for production use with larger state DOT datasets.

### AWS App Runner — Dashboard Hosting

**Why App Runner over ECS/Fargate:**
- **Zero infrastructure management**: no VPC configuration, load balancer setup, or target group routing
- **Automatic HTTPS**: TLS certificates provisioned and renewed automatically
- **Auto-scaling included**: scales from 1 to N instances based on concurrent requests
- **Simple deployment**: push a new image to ECR and App Runner handles blue/green rollout
- **Cost model**: pay per active instance, scales to zero provisioned capacity when idle (paused state)

**Alternative considered:** EC2 with nginx reverse proxy — rejected due to operational overhead (patching, certificate management, scaling configuration).

### Amazon ECR — Container Registry

**Why ECR over Docker Hub:**
- **Private by default**: no risk of accidentally exposing proprietary code
- **Same-region transfer**: no data transfer charges between ECR and App Runner/SageMaker in the same region
- **Integrated scanning**: automatic vulnerability scanning on push
- **IAM-based access**: fine-grained control over who can push/pull images

### Amazon CloudWatch — Monitoring

**Why CloudWatch over third-party (Datadog, New Relic):**
- **Native integration**: App Runner and SageMaker automatically publish metrics — no agent installation
- **Cost**: included in the AWS free tier for basic metrics; no per-host licensing fees
- **Sufficient for prototype**: request counts, latency percentiles, error rates, and simple threshold alarms meet our observability needs
- **Unified**: single pane of glass for all AWS service metrics

---

## 3. Configuration Decisions

### S3 Configuration

| Setting | Value | Rationale |
|---------|-------|-----------|
| Bucket versioning | Enabled | Reproducibility — restore any prior model or dataset version |
| Default storage class | Standard | Frequent access during development and testing |
| Lifecycle rule | 30 days → IA, 365 days → Glacier for non-current versions | Cost control on historical versions |
| Server-side encryption | AES-256 (SSE-S3) | Data at rest encryption with no key management overhead |
| Public access | Blocked (all 4 Block Public Access settings enabled) | Security: no accidental public exposure |

### SageMaker Configuration

| Setting | Value | Rationale |
|---------|-------|-----------|
| Instance type | `ml.m5.xlarge` (4 vCPU, 16 GB RAM) | Adequate for tabular ML on 1,025 rows; fast LightGBM training |
| Volume size | 10 GB | Dataset + artifacts total < 100 MB; 10 GB provides headroom |
| Max runtime | 3,600 seconds (1 hour) | Safety stop; actual training takes < 5 minutes |
| Spot instances | Enabled (when available) | 60-70% cost reduction; training is idempotent and restartable |

### App Runner Configuration

| Setting | Value | Rationale |
|---------|-------|-----------|
| CPU | 1 vCPU | Streamlit single-threaded; 1 vCPU handles typical dashboard loads |
| Memory | 2 GB | Sufficient for pandas DataFrames with 875-row predictions + SHAP values |
| Min instances | 1 | Avoid cold starts for demo availability |
| Max instances | 3 | Handle concurrent users during presentations |
| Max concurrency | 50 requests/instance | Streamlit WebSocket sessions; conservative limit |
| Health check | HTTP `/_stcore/health` every 10s | Streamlit's built-in health endpoint |
| Auto-deploy | Enabled | Push to ECR triggers automatic blue/green deployment |

### CloudWatch Configuration

| Setting | Value | Rationale |
|---------|-------|-----------|
| Alarm: 5xx errors | > 10 in 5 minutes, 2 consecutive periods | Detect sustained errors, not transient blips |
| Alarm: P90 latency | > 5,000 ms for 3 periods | Dashboard should respond within 5s for good UX |
| Log retention | 30 days | Balance cost vs debugging capability for prototype |
| Dashboard refresh | 5-minute period | Sufficient granularity for prototype monitoring |

---

## 4. Cost Breakdown

### Estimated Monthly Cost — Prototype Usage

| Service | Usage Pattern | Estimated Cost |
|---------|---------------|----------------|
| **S3** | ~500 MB stored (raw + artifacts), 1,000 requests/month | $0.02 |
| **SageMaker** | 2-3 training jobs/month, ml.m5.xlarge, ~10 min each | $0.50 (spot) — $1.50 (on-demand) |
| **App Runner** | 1 instance, ~20 hours active/month (demo + development) | $5.00 — $8.00 |
| **ECR** | ~500 MB image storage, 10 pulls/month | $0.05 |
| **CloudWatch** | Basic metrics (free tier), 2 alarms, 1 GB logs | $0.00 — $1.00 |
| **Data Transfer** | < 1 GB outbound | $0.00 (free tier) |
| **Total (prototype)** | | **~$6 — $12/month** |

### Cost at Scale — Statewide Production (Estimated)

| Service | Usage Pattern | Estimated Cost |
|---------|---------------|----------------|
| **S3** | 50 GB stored, 100K requests/month | $2.00 |
| **SageMaker** | Weekly retraining, ml.m5.2xlarge, 30 min each | $8.00 |
| **App Runner** | 2-3 instances average, 720 hours/month | $40.00 — $60.00 |
| **ECR** | 2 GB image storage | $0.20 |
| **CloudWatch** | Enhanced metrics, 5 alarms, 10 GB logs | $5.00 |
| **Total (production)** | | **~$55 — $75/month** |

### Cost Optimization Strategies Applied

1. **Spot instances for training**: 60-70% savings on SageMaker compute
2. **S3 lifecycle policies**: old versions automatically transition to cheaper storage tiers
3. **App Runner scaling**: scales down to 1 instance during low-traffic periods
4. **Regional co-location**: all services in `us-east-1` eliminates cross-region data transfer fees
5. **ECR image layer caching**: incremental pushes reduce build time and transfer costs

---

## 5. What Was Learned

### Key Insights About Cloud ML Workflows

1. **Container startup overhead dominates for small datasets.** SageMaker adds 2-4 minutes of container provisioning before training begins. For a job that trains in under 60 seconds locally, this overhead is significant. The crossover point where SageMaker becomes faster than local is roughly when training exceeds 15-20 minutes.

2. **S3 versioning is essential for ML reproducibility.** Being able to pinpoint exactly which data version produced which model eliminates "works on my machine" issues. Every experiment is traceable: data version + code commit + hyperparameters → specific model artifact.

3. **App Runner simplifies deployment dramatically.** Compared to configuring ECS with load balancers, target groups, VPC networking, and certificate management, App Runner reduced deployment setup from ~2 hours of configuration to ~10 minutes. The tradeoff is less customization (no custom VPC routing, limited networking options).

4. **IAM permission scoping is non-trivial.** Initial development used broad permissions (FullAccess policies). Production deployment requires carefully scoped policies — e.g., App Runner only needs `s3:GetObject` on the specific bucket prefix, not full S3 access. Getting least-privilege right took iteration.

5. **CloudWatch is sufficient for prototype monitoring but limited for debugging.** Aggregate metrics (request count, latency, error rate) are useful for alerting, but diagnosing why a specific dashboard page is slow requires application-level tracing (which would need X-Ray or a third-party APM tool in production).

6. **Blue/green deployments via App Runner provide safe rollouts.** New versions are deployed alongside the existing version, health-checked, then traffic switches atomically. Rollback is automatic if the new version fails health checks.

### Challenges Encountered

- **Cold starts**: First request after idle period takes 10-15 seconds as App Runner provisions a new instance. Mitigated by setting `MinSize: 1` (keeps one warm instance).
- **boto3 credential management**: Passing AWS credentials to the App Runner container required configuring an instance role rather than embedding credentials — a security best practice that wasn't obvious initially.
- **SageMaker output format**: Model artifacts are packaged as `model.tar.gz` by SageMaker. Integrating this with our existing `.joblib` loading code required a custom extraction step.

---

## 6. Comparison to Local Execution

| Dimension | Local Execution | AWS Cloud |
|-----------|----------------|-----------|
| **Training time** | ~45 seconds (M1 MacBook Pro) | ~4 minutes (includes 3 min container startup) |
| **Dashboard startup** | ~3 seconds (`streamlit run`) | ~15 seconds (first request after deploy) |
| **Reproducibility** | Depends on developer's environment | Guaranteed via Docker + S3 versioning |
| **Scalability** | Single user | Auto-scales to multiple concurrent users |
| **Availability** | Only when laptop is open | 24/7 with health monitoring |
| **Cost** | $0 (uses existing hardware) | ~$6-12/month for prototype |
| **Collaboration** | Requires screen-sharing or local setup | Shareable URL with HTTPS |
| **Data durability** | Disk failure = data loss | 11-nines durability, cross-AZ replication |
| **Security** | Depends on laptop security | Encryption at rest/transit, IAM access control |
| **CI/CD** | Manual `git pull && make all` | Automated on push to main |

### When Cloud Makes Sense for This Project

- **Demos and presentations**: Shareable HTTPS URL eliminates "let me start my laptop" delays
- **Collaboration**: Multiple team members can access the dashboard simultaneously
- **Reproducibility**: Evaluators can verify results without setting up a local Python environment
- **Production path**: Architecture transfers directly to statewide deployment

### When Local is Better

- **Development iteration**: Edit code, restart Streamlit in 3 seconds vs. 4-minute deploy cycle
- **Cost**: Zero marginal cost for a project with 1-2 developers
- **Dataset size**: 1,025 rows doesn't justify distributed computing infrastructure

---

## 7. Production Recommendations

If this prototype were adopted by Delaware DOT as a statewide platform, the following enhancements would be necessary:

### Auto-Scaling & High Availability

- **Multi-AZ deployment**: App Runner already handles this, but consider RDS or DynamoDB for session state if adding user accounts
- **Increased instance ceiling**: scale max from 3 to 10-20 instances during peak planning season (spring/fall before inspection cycles)
- **Provisioned concurrency**: keep 2-3 warm instances to eliminate cold starts for state employees

### CI/CD Pipeline Enhancements

```
Feature Branch → PR → CI (lint + test + staging deploy)
                         ↓
                    Staging Environment (test with latest data)
                         ↓
                    Approval Gate (manual review)
                         ↓
                    Production Deploy (blue/green via App Runner)
```

- **Staging environment**: separate App Runner service reading from a staging S3 prefix
- **Integration tests**: automated Selenium/Playwright tests against the staging dashboard
- **Canary deployment**: route 10% of traffic to new version, monitor errors, then shift 100%

### Data Pipeline Orchestration

- **AWS Step Functions** or **Apache Airflow (MWAA)**: orchestrate the full pipeline:
  1. Ingest new inspection data from DelDOT feed → S3
  2. Trigger data cleaning Lambda
  3. Run feature engineering
  4. Launch SageMaker training job
  5. Validate model metrics (gate: RMSE < threshold)
  6. Update prediction artifacts in S3
  7. App Runner automatically reads updated predictions
- **Schedule**: bi-annually aligned with Delaware's inspection cycle, or quarterly for continuous monitoring
- **Data validation**: Great Expectations or Pandera for schema/distribution drift detection before training

### Security Hardening

- **VPC isolation**: deploy App Runner within a VPC with private subnets for S3 access via VPC endpoints
- **WAF (Web Application Firewall)**: protect the public dashboard endpoint
- **Secrets Manager**: rotate credentials automatically; no plaintext keys in environment variables
- **Audit logging**: CloudTrail for all API calls; S3 access logging for data governance

### Monitoring Enhancements

- **AWS X-Ray**: distributed tracing to identify bottlenecks in data loading and SHAP computation
- **Custom metrics**: push domain-specific metrics (prediction distribution drift, data freshness, model staleness) to CloudWatch
- **Anomaly detection**: CloudWatch Anomaly Detection on prediction API latency and error rates
- **Alerting escalation**: PagerDuty/Opsgenie integration for Critical-tier bridge predictions missing expected updates

### Cost Optimization at Scale

- **Reserved compute**: App Runner reserved capacity for predictable baseline load
- **S3 Intelligent-Tiering**: automatically moves objects between access tiers based on usage patterns
- **Spot training**: continue using spot instances with checkpointing for fault tolerance
- **Compute Savings Plans**: 1-year commitment for 30-40% savings on App Runner and SageMaker

### Data Governance

- **S3 Object Lock**: prevent accidental deletion of official prediction records
- **Backup**: cross-region replication for disaster recovery
- **Retention policy**: align with state records retention requirements (typically 7-10 years for infrastructure data)
- **Access logging**: full audit trail of who accessed which predictions and when

---

## Summary

The AWS cloud platform provided a scalable, reproducible, and shareable infrastructure for the Predictive Bridge Maintenance system. For a prototype with a small dataset, the primary benefits were **reproducibility** (Docker + S3 versioning), **accessibility** (shareable HTTPS dashboard), and **demonstrating production readiness** (showing the path from prototype to statewide platform).

The total prototype cost of $6-12/month is negligible compared to the operational value of proactive bridge inspection scheduling. At production scale serving Delaware DOT, costs would increase to $55-75/month — still far below the cost of a single unnecessary emergency bridge inspection ($15,000-50,000) or the consequences of missing a deteriorating structure.

The most important lesson: **cloud infrastructure is not about making small tasks faster — it's about making the workflow reproducible, shareable, and scalable.** For this challenge, the cloud platform transforms a local experiment into a deployable decision-support tool that stakeholders can access immediately.
