# IaC Deployment Guide

## Overview

The Predictive Asset Maintenance dashboard is deployed to AWS using **AWS CDK (TypeScript)**. The infrastructure is defined declaratively under `infra/` and provisions an App Runner service, an ECR repository, two IAM roles, an S3 artifact bucket, and a CloudWatch log group.

### Design Deviation: Build Ownership

**R20.11 attributes the container image build to the IaC_Stack.** This implementation deviates: `scripts/iac_deploy.sh` owns the Docker build and ECR push, then invokes `cdk deploy -c imageTag=<sha7>`. The CDK stack consumes the image tag but does not build the image.

**Rationale (Decision D9):** CDK's `DockerImageAsset` publishes to the CDK bootstrap assets repository, not our dedicated ECR repo. A shell step gives exact control over tag format (sha7 + latest), platform (`linux/amd64`), the 1800-second timeout, and exit-code semantics on failure. This is an AI-generated infrastructure definition, not hand-written CloudFormation.

## Prerequisites

- **Node.js** >= 20.0.0
- **Docker** daemon running
- **AWS CLI** configured with the `default` profile
- **Account**: `700587405264`
- **Region**: `us-east-1`
- Clean checkout (no `infra/cdk.out/`, no `infra/node_modules/`)

## Resource Table

| Resource | Purpose | IAM Actions Required to Create |
|----------|---------|-------------------------------|
| ECR Repository | Store dashboard container images | `ecr:CreateRepository` |
| App Runner Service | Host Streamlit dashboard on port 8501 | `apprunner:CreateService` |
| Instance Role | Runtime permissions (S3, Bedrock, CloudWatch) | `iam:CreateRole`, `iam:PutRolePolicy` |
| Access Role | ECR image pull for App Runner | `iam:CreateRole`, `iam:PutRolePolicy` |
| S3 Bucket | Store model artifacts for dashboard reads | `s3:CreateBucket` |
| CloudWatch Log Group | Application logging (30-day retention) | `logs:CreateLogGroup` |

## Lifecycle Commands

### 1. Bootstrap (install CDK CLI locally)

```bash
AWS_PROFILE=default make iac-bootstrap
```

Installs `aws-cdk`, `aws-cdk-lib`, and `constructs` into `infra/node_modules/`. Completes in under 600 seconds. Expected: exit 0, `infra/node_modules/.bin/cdk` exists.

### 2. Preflight (verify identity and permissions)

```bash
AWS_PROFILE=default make iac-preflight
```

Runs 9 named checks against the target account. Writes `outputs/reports/iac_preflight.json`. Expected: exit 0 with all checks `pass` or `unavailable`. Only identity/region mismatch exits non-zero.

### 3. Synthesize (produce CloudFormation template)

```bash
AWS_PROFILE=default make iac-synth
```

Produces `infra/cdk.out/` with the CloudFormation template. Expected: exit 0, no AWS credentials required for synthesis.

### 4. Diff (show pending changes)

```bash
AWS_PROFILE=default make iac-diff
```

Shows what would change relative to the deployed stack. Expected: resource diff output on stdout.

### 5. Deploy (build, push, and provision)

```bash
AWS_PROFILE=default make iac-deploy
```

Executes `scripts/iac_deploy.sh` which: (1) builds the Docker image for `linux/amd64`, (2) tags with git SHA[:7] and `latest`, (3) pushes to ECR, (4) runs `cdk deploy -c imageTag=<sha7>`. Expected: stack outputs including the service URL.

### 6. Teardown (remove all resources)

```bash
AWS_PROFILE=default make iac-destroy
```

Deletes all ECR images, empties the S3 bucket (if CDK-created), destroys the CloudFormation stack. Expected: all resources removed within 30 minutes.

## Stack Outputs (after successful deploy)

| Output | Description |
|--------|-------------|
| `ServiceUrl` | HTTPS URL of the App Runner service (publicly accessible) |
| `EcrRepositoryUri` | ECR repository URI for image pushes |
| `DeployedImageTag` | The sha7 tag of the running image |
| `InstanceRoleArn` | ARN of the runtime IAM role |
| `BedrockAvailability` | `available` or `unavailable` |

## Fallback: Local Run Path

If App Runner service creation is denied for the Deploy_Profile:

### From repository

```bash
pip install -e .
streamlit run src/dashboard/app.py --server.port=8501
```

### From container

```bash
docker build -t predictive-asset-maintenance .
docker run -p 8501:8501 \
  -e AWS_DEFAULT_REGION=us-east-1 \
  -e S3_BUCKET=predictive-asset-maintenance-artifacts \
  -e BEDROCK_ENABLED=false \
  predictive-asset-maintenance
```

Open `http://localhost:8501` in your browser.

## CDK Technology Choice

AWS CDK TypeScript was selected over:

- **Terraform** — not installed on the host, would add a second IaC toolchain.
- **AWS SAM** — designed for Lambda; App Runner is not a SAM resource type.
- **Raw CloudFormation** — verbose and lacks the type safety CDK provides.

The CDK stack uses the **L1 `CfnService`** construct (not the alpha L2) because R20.14 specifies health-check interval, timeout, thresholds, and autoscaling configuration that L1 exposes directly.
