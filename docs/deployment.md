# Deployment Guide — Predictive Bridge Maintenance System

This document provides step-by-step instructions for deploying the Predictive Bridge Maintenance system on AWS. The architecture uses S3 for data storage, SageMaker for model training, ECR for container images, App Runner for hosting the Streamlit dashboard, and CloudWatch for monitoring.

---

## Prerequisites

### AWS Account & Permissions

- Active AWS account with billing enabled
- IAM user or role with the following managed policies:
  - `AmazonS3FullAccess`
  - `AmazonSageMakerFullAccess`
  - `AmazonEC2ContainerRegistryFullAccess`
  - `AWSAppRunnerFullAccess`
  - `CloudWatchFullAccess`
- For production: create a scoped IAM policy instead of full-access policies

### Local Tools

| Tool | Version | Purpose |
|------|---------|---------|
| AWS CLI | >= 2.15 | Interact with AWS services |
| Docker | >= 24.0 | Build and push container images |
| Python | >= 3.10 | Local development and testing |
| Git | >= 2.40 | Version control |
| Make | any | Task runner |

### Initial Setup

```bash
# Install and configure AWS CLI
aws configure
# Enter: AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, region (us-east-1), output (json)

# Copy environment template
cp .env.example .env
# Edit .env with your actual AWS credentials and S3 bucket name

# Verify AWS access
aws sts get-caller-identity
```

---

## Step 1: Push Docker Image to ECR

Amazon Elastic Container Registry (ECR) stores our Docker image, which contains the full pipeline and dashboard.

### 1.1 Create ECR Repository

```bash
aws ecr create-repository \
    --repository-name predictive-bridge-maintenance \
    --region us-east-1 \
    --image-scanning-configuration scanOnPush=true \
    --encryption-configuration encryptionType=AES256
```

### 1.2 Authenticate Docker to ECR

```bash
aws ecr get-login-password --region us-east-1 | \
    docker login --username AWS --password-stdin \
    <ACCOUNT_ID>.dkr.ecr.us-east-1.amazonaws.com
```

### 1.3 Build and Tag the Image

```bash
# Build the image locally
make docker-build

# Tag for ECR
docker tag predictive-asset-maintenance:latest \
    <ACCOUNT_ID>.dkr.ecr.us-east-1.amazonaws.com/predictive-bridge-maintenance:latest

# Also tag with version for traceability
docker tag predictive-asset-maintenance:latest \
    <ACCOUNT_ID>.dkr.ecr.us-east-1.amazonaws.com/predictive-bridge-maintenance:v0.1.0
```

### 1.4 Push to ECR

```bash
docker push <ACCOUNT_ID>.dkr.ecr.us-east-1.amazonaws.com/predictive-bridge-maintenance:latest
docker push <ACCOUNT_ID>.dkr.ecr.us-east-1.amazonaws.com/predictive-bridge-maintenance:v0.1.0
```

### 1.5 Verify

```bash
aws ecr describe-images \
    --repository-name predictive-bridge-maintenance \
    --region us-east-1
```

---

## Step 2: Upload Data to S3

S3 stores raw data, processed artifacts, and model outputs with versioning for reproducibility.

### 2.1 Create S3 Bucket with Versioning

```bash
# Create bucket
aws s3 mb s3://predictive-bridge-maintenance --region us-east-1

# Enable versioning for reproducibility
aws s3api put-bucket-versioning \
    --bucket predictive-bridge-maintenance \
    --versioning-configuration Status=Enabled
```

### 2.2 Define Bucket Structure

```
s3://predictive-bridge-maintenance/
├── raw/                          # Original CSV data (immutable)
│   ├── bridge_inspection_history.csv
│   ├── bridge_inventory.csv
│   ├── bridge_training_labels.csv
│   └── bridge_test_observations.csv
├── artifacts/                    # Cleaned data, features, trained models
│   ├── cleaned_train.parquet
│   ├── cleaned_test.parquet
│   ├── features.parquet
│   ├── regression_lgb.joblib
│   ├── regression_xgb.joblib
│   ├── classification_lgb.joblib
│   ├── classification_xgb.joblib
│   └── survival_model.joblib
├── predictions/                  # Model outputs
│   ├── bridge_predictions.csv
│   └── prioritized_bridges.csv
└── reports/                      # Quality reports and metrics
    ├── quality_report.json
    ├── training_report.json
    └── feature_importance.json
```

### 2.3 Upload Data

```bash
# Upload raw data
aws s3 sync bridge_track/ s3://predictive-bridge-maintenance/raw/ \
    --exclude "*.xlsx" \
    --storage-class STANDARD_IA

# Upload processed artifacts
aws s3 sync outputs/artifacts/ s3://predictive-bridge-maintenance/artifacts/

# Upload predictions
aws s3 sync outputs/predictions/ s3://predictive-bridge-maintenance/predictions/

# Upload reports
aws s3 sync outputs/reports/ s3://predictive-bridge-maintenance/reports/
```

### 2.4 Set Lifecycle Policies

```bash
# Apply lifecycle policy for cost optimization
aws s3api put-bucket-lifecycle-configuration \
    --bucket predictive-bridge-maintenance \
    --lifecycle-configuration '{
        "Rules": [
            {
                "ID": "TransitionOldVersions",
                "Status": "Enabled",
                "NoncurrentVersionTransition": {
                    "NoncurrentDays": 30,
                    "StorageClass": "GLACIER"
                },
                "NoncurrentVersionExpiration": {
                    "NoncurrentDays": 365
                },
                "Filter": {"Prefix": ""}
            }
        ]
    }'
```

---

## Step 3: Train Models on SageMaker

SageMaker provides managed training infrastructure with GPU/multi-CPU support for model training.

### 3.1 Create SageMaker Training Script

The training entry point (`src/models/regression.py` and `src/models/classification.py`) is already configured to read data from a configurable path. For SageMaker, environment variables map to input/output channels:

```python
# SageMaker injects these environment variables:
# SM_CHANNEL_TRAINING → /opt/ml/input/data/training/
# SM_MODEL_DIR → /opt/ml/model/
# SM_OUTPUT_DATA_DIR → /opt/ml/output/data/
```

### 3.2 Create a SageMaker Training Job

```bash
aws sagemaker create-training-job \
    --training-job-name bridge-model-$(date +%Y%m%d-%H%M%S) \
    --algorithm-specification \
        TrainingImage=<ACCOUNT_ID>.dkr.ecr.us-east-1.amazonaws.com/predictive-bridge-maintenance:latest,TrainingInputMode=File \
    --role-arn arn:aws:iam::<ACCOUNT_ID>:role/SageMakerExecutionRole \
    --input-data-config '[{
        "ChannelName": "training",
        "DataSource": {
            "S3DataSource": {
                "S3DataType": "S3Prefix",
                "S3Uri": "s3://predictive-bridge-maintenance/artifacts/",
                "S3DataDistributionType": "FullyReplicated"
            }
        }
    }]' \
    --output-data-config \
        S3OutputPath=s3://predictive-bridge-maintenance/model-output/ \
    --resource-config \
        InstanceType=ml.m5.xlarge,InstanceCount=1,VolumeSizeInGB=10 \
    --stopping-condition MaxRuntimeInSeconds=3600 \
    --hyperparameters '{
        "n_estimators": "500",
        "learning_rate": "0.05",
        "max_depth": "6",
        "subsample": "0.8"
    }'
```

### 3.3 Alternative: Local Training with EC2

For this prototype-scale dataset (1,025 training rows), an EC2 instance is sufficient:

```bash
# Launch an EC2 instance (t3.large is adequate for this dataset)
# SSH into the instance and run:
git clone <repo-url>
cd Predictive_Asset_Maintenance
make setup
make all  # Runs full pipeline: data → features → train → predict → evaluate
```

### 3.4 Monitor Training

```bash
# Check training job status
aws sagemaker describe-training-job \
    --training-job-name <job-name> \
    --query 'TrainingJobStatus'

# View CloudWatch logs during training
aws logs get-log-events \
    --log-group-name /aws/sagemaker/TrainingJobs \
    --log-stream-name <job-name>/algo-1-<timestamp>
```

### 3.5 Download Trained Model Artifacts

```bash
# After training completes, download model artifacts
aws s3 sync s3://predictive-bridge-maintenance/model-output/ outputs/artifacts/
```

---

## Step 4: Deploy Dashboard on AWS App Runner

App Runner provides a fully managed container hosting service with HTTPS, auto-scaling, and load balancing.

### 4.1 Create App Runner Service

```bash
aws apprunner create-service \
    --service-name bridge-dashboard \
    --source-configuration '{
        "AuthenticationConfiguration": {
            "AccessRoleArn": "arn:aws:iam::<ACCOUNT_ID>:role/AppRunnerECRAccessRole"
        },
        "AutoDeploymentsEnabled": true,
        "ImageRepository": {
            "ImageIdentifier": "<ACCOUNT_ID>.dkr.ecr.us-east-1.amazonaws.com/predictive-bridge-maintenance:latest",
            "ImageRepositoryType": "ECR",
            "ImageConfiguration": {
                "Port": "8501",
                "RuntimeEnvironmentVariables": {
                    "S3_BUCKET": "predictive-bridge-maintenance",
                    "AWS_DEFAULT_REGION": "us-east-1"
                }
            }
        }
    }' \
    --instance-configuration '{
        "Cpu": "1 vCPU",
        "Memory": "2 GB"
    }' \
    --health-check-configuration '{
        "Protocol": "HTTP",
        "Path": "/_stcore/health",
        "Interval": 10,
        "Timeout": 5,
        "HealthyThreshold": 1,
        "UnhealthyThreshold": 5
    }'
```

### 4.2 HTTPS Configuration

App Runner provides HTTPS automatically with an AWS-managed certificate on the `*.awsapprunner.com` domain. For a custom domain:

```bash
aws apprunner associate-custom-domain \
    --service-arn <service-arn> \
    --domain-name bridge-dashboard.example.com \
    --enable-www-subdomain
```

After running this command, create the DNS validation records in your domain's DNS provider, then App Runner will provision and manage the TLS certificate automatically.

### 4.3 Configure Auto-Scaling

```bash
aws apprunner create-auto-scaling-configuration \
    --auto-scaling-configuration-name bridge-dashboard-scaling \
    --max-concurrency 50 \
    --min-size 1 \
    --max-size 3
```

### 4.4 Verify Deployment

```bash
# Get the service URL
aws apprunner describe-service \
    --service-arn <service-arn> \
    --query 'Service.ServiceUrl'

# Test the endpoint
curl -s https://<service-url>/_stcore/health
```

---

## Step 5: Set Up CloudWatch Monitoring

CloudWatch provides observability into dashboard health, request latency, and error rates.

### 5.1 App Runner Metrics (Automatic)

App Runner automatically publishes these metrics to CloudWatch:
- `Requests` — total request count
- `2xxStatusResponses`, `4xxStatusResponses`, `5xxStatusResponses` — response codes
- `RequestLatency` — P50, P90, P99 latency
- `ActiveInstances` — current instance count

### 5.2 Create CloudWatch Alarms

```bash
# Alarm: High error rate (>5% of requests return 5xx)
aws cloudwatch put-metric-alarm \
    --alarm-name bridge-dashboard-5xx-alarm \
    --metric-name 5xxStatusResponses \
    --namespace AWS/AppRunner \
    --statistic Sum \
    --period 300 \
    --threshold 10 \
    --comparison-operator GreaterThanThreshold \
    --evaluation-periods 2 \
    --alarm-actions arn:aws:sns:us-east-1:<ACCOUNT_ID>:bridge-alerts \
    --dimensions Name=ServiceName,Value=bridge-dashboard

# Alarm: High latency (P90 > 5 seconds)
aws cloudwatch put-metric-alarm \
    --alarm-name bridge-dashboard-latency-alarm \
    --metric-name RequestLatency \
    --namespace AWS/AppRunner \
    --statistic p90 \
    --period 300 \
    --threshold 5000 \
    --comparison-operator GreaterThanThreshold \
    --evaluation-periods 3 \
    --alarm-actions arn:aws:sns:us-east-1:<ACCOUNT_ID>:bridge-alerts \
    --dimensions Name=ServiceName,Value=bridge-dashboard
```

### 5.3 Create Dashboard in CloudWatch

```bash
aws cloudwatch put-dashboard \
    --dashboard-name BridgeDashboardHealth \
    --dashboard-body '{
        "widgets": [
            {
                "type": "metric",
                "properties": {
                    "title": "Request Count",
                    "metrics": [
                        ["AWS/AppRunner", "Requests", "ServiceName", "bridge-dashboard"]
                    ],
                    "period": 300,
                    "stat": "Sum"
                }
            },
            {
                "type": "metric",
                "properties": {
                    "title": "Latency (P50 / P90)",
                    "metrics": [
                        ["AWS/AppRunner", "RequestLatency", "ServiceName", "bridge-dashboard", {"stat": "p50"}],
                        ["AWS/AppRunner", "RequestLatency", "ServiceName", "bridge-dashboard", {"stat": "p90"}]
                    ],
                    "period": 300
                }
            },
            {
                "type": "metric",
                "properties": {
                    "title": "Error Rate",
                    "metrics": [
                        ["AWS/AppRunner", "5xxStatusResponses", "ServiceName", "bridge-dashboard"],
                        ["AWS/AppRunner", "4xxStatusResponses", "ServiceName", "bridge-dashboard"]
                    ],
                    "period": 300,
                    "stat": "Sum"
                }
            }
        ]
    }'
```

### 5.4 Set Up Log Groups

```bash
# App Runner logs are available at:
# /aws/apprunner/bridge-dashboard/<instance-id>/application

# Set retention to control costs
aws logs put-retention-policy \
    --log-group-name /aws/apprunner/bridge-dashboard \
    --retention-in-days 30
```

---

## Step 6: CI/CD Integration with GitHub Actions

The existing `.github/workflows/ci.yml` handles linting, type-checking, and testing. We extend it with a deployment workflow.

### 6.1 Add AWS Secrets to GitHub

In the GitHub repository settings, add these secrets:
- `AWS_ACCESS_KEY_ID`
- `AWS_SECRET_ACCESS_KEY`
- `AWS_ACCOUNT_ID`

### 6.2 Create Deployment Workflow

Create `.github/workflows/deploy.yml`:

```yaml
name: Deploy to AWS

on:
  push:
    branches: [main]
    paths-ignore:
      - 'docs/**'
      - '*.md'

jobs:
  deploy:
    runs-on: ubuntu-latest
    if: github.ref == 'refs/heads/main'
    
    steps:
      - name: Checkout
        uses: actions/checkout@v4

      - name: Configure AWS credentials
        uses: aws-actions/configure-aws-credentials@v4
        with:
          aws-access-key-id: ${{ secrets.AWS_ACCESS_KEY_ID }}
          aws-secret-access-key: ${{ secrets.AWS_SECRET_ACCESS_KEY }}
          aws-region: us-east-1

      - name: Login to ECR
        id: ecr-login
        uses: aws-actions/amazon-ecr-login@v2

      - name: Build and push Docker image
        env:
          ECR_REGISTRY: ${{ steps.ecr-login.outputs.registry }}
          IMAGE_TAG: ${{ github.sha }}
        run: |
          docker build -t $ECR_REGISTRY/predictive-bridge-maintenance:$IMAGE_TAG .
          docker tag $ECR_REGISTRY/predictive-bridge-maintenance:$IMAGE_TAG \
              $ECR_REGISTRY/predictive-bridge-maintenance:latest
          docker push $ECR_REGISTRY/predictive-bridge-maintenance:$IMAGE_TAG
          docker push $ECR_REGISTRY/predictive-bridge-maintenance:latest

      - name: Deploy to App Runner
        run: |
          aws apprunner start-deployment \
            --service-arn arn:aws:apprunner:us-east-1:${{ secrets.AWS_ACCOUNT_ID }}:service/bridge-dashboard
```

### 6.3 Deployment Flow

```
Push to main → CI (lint + test) → Build Docker → Push to ECR → App Runner auto-deploys
```

App Runner's `AutoDeploymentsEnabled: true` detects new images in ECR and automatically rolls out updates with zero-downtime blue/green deployment.

---

## Quick Reference

### Common Commands

| Action | Command |
|--------|---------|
| Run full pipeline locally | `make all` |
| Build Docker image | `make docker-build` |
| Run dashboard locally | `make dashboard` |
| Run tests | `make test` |
| Push image to ECR | See Step 1.4 above |
| Sync artifacts to S3 | `aws s3 sync outputs/ s3://predictive-bridge-maintenance/` |
| Check App Runner status | `aws apprunner describe-service --service-arn <arn>` |
| View dashboard logs | `aws logs tail /aws/apprunner/bridge-dashboard --follow` |

### Environment Variables

| Variable | Description | Example |
|----------|-------------|---------|
| `AWS_ACCESS_KEY_ID` | IAM access key | `AKIA...` |
| `AWS_SECRET_ACCESS_KEY` | IAM secret key | `wJalr...` |
| `AWS_DEFAULT_REGION` | AWS region | `us-east-1` |
| `S3_BUCKET` | S3 bucket for data/artifacts | `predictive-bridge-maintenance` |

### Troubleshooting

| Issue | Resolution |
|-------|-----------|
| ECR login expired | Re-run `aws ecr get-login-password` (token valid for 12 hours) |
| App Runner deploy stuck | Check CloudWatch logs for container startup errors |
| SageMaker training failed | Check `/aws/sagemaker/TrainingJobs` log group |
| Dashboard not loading | Verify S3 artifacts exist and IAM role has `s3:GetObject` permission |
| High latency | Scale up App Runner instance (2 vCPU / 4 GB) or check data loading |

---

## Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────┐
│                         GitHub Actions                            │
│  ┌──────────┐    ┌──────────┐    ┌──────────┐    ┌───────────┐ │
│  │   Lint   │───▶│   Test   │───▶│  Build   │───▶│  Push ECR │ │
│  └──────────┘    └──────────┘    └──────────┘    └───────────┘ │
└─────────────────────────────────────────────────────────────────┘
                                                          │
                                                          ▼
┌─────────────┐       ┌─────────────┐       ┌─────────────────────┐
│   AWS ECR   │◀─────▶│  App Runner │──────▶│  CloudWatch Metrics │
│  (Images)   │       │ (Dashboard) │       │  (Alarms + Logs)    │
└─────────────┘       └──────┬──────┘       └─────────────────────┘
                             │
                             ▼
┌─────────────┐       ┌─────────────┐       ┌─────────────────────┐
│  SageMaker  │──────▶│    AWS S3   │◀──────│  Training Artifacts │
│ (Training)  │       │ (Data Store)│       │  + Predictions      │
└─────────────┘       └─────────────┘       └─────────────────────┘
```
