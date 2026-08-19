#!/usr/bin/env bash
# iac_deploy.sh — Build, push, and deploy the dashboard container via CDK.
#
# This script owns the image build and ECR push, then delegates infrastructure
# provisioning to `cdk deploy`. This is a documented deviation from R20.11's
# attribution of the build to the IaC_Stack; see docs/iac_deployment.md.
#
# Usage:
#   ./scripts/iac_deploy.sh [--skip-build] [--dry-run]
#
# Prerequisites:
#   - Docker daemon running
#   - AWS credentials configured (default profile)
#   - CDK bootstrapped (run `make iac-bootstrap` first)
#   - Node.js >= 20.0.0

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
INFRA_DIR="${PROJECT_ROOT}/infra"
CDK_BIN="${INFRA_DIR}/node_modules/.bin/cdk"

# Configuration
AWS_REGION="${AWS_DEFAULT_REGION:-us-east-1}"
AWS_ACCOUNT="${AWS_ACCOUNT_ID:-700587405264}"
ECR_REPO="predictive-asset-maintenance"
IMAGE_NAME="${ECR_REPO}"
PLATFORM="linux/amd64"
BUILD_TIMEOUT=1800

# Parse arguments
SKIP_BUILD=false
DRY_RUN=false
for arg in "$@"; do
    case "$arg" in
        --skip-build) SKIP_BUILD=true ;;
        --dry-run) DRY_RUN=true ;;
        *) echo "Unknown argument: $arg"; exit 1 ;;
    esac
done

# Resolve image tag from git SHA (first 7 hex characters, lowercase)
IMAGE_TAG=$(git -C "${PROJECT_ROOT}" rev-parse --short=7 HEAD | tr '[:upper:]' '[:lower:]')
ECR_URI="${AWS_ACCOUNT}.dkr.ecr.${AWS_REGION}.amazonaws.com/${ECR_REPO}"

echo "╔═══════════════════════════════════════════════════════╗"
echo "║   Predictive Asset Maintenance — IaC Deploy          ║"
echo "╠═══════════════════════════════════════════════════════╣"
echo "║  Region:     ${AWS_REGION}                           "
echo "║  Account:    ${AWS_ACCOUNT}                          "
echo "║  ECR Repo:   ${ECR_REPO}                             "
echo "║  Image Tag:  ${IMAGE_TAG}                            "
echo "║  Platform:   ${PLATFORM}                             "
echo "╚═══════════════════════════════════════════════════════╝"
echo ""

# ─── Step 1: Docker Build ───────────────────────────────────────────
if [ "$SKIP_BUILD" = false ]; then
    echo "→ Step 1: Building container image..."

    # Check Docker daemon
    if ! docker info >/dev/null 2>&1; then
        echo "ERROR: Docker daemon not responding within 10 seconds."
        exit 1
    fi

    # Build with timeout
    if [ "$DRY_RUN" = true ]; then
        echo "  [DRY RUN] Would build: ${IMAGE_NAME}:${IMAGE_TAG}"
    else
        timeout "${BUILD_TIMEOUT}" docker buildx build \
            --platform "${PLATFORM}" \
            --tag "${IMAGE_NAME}:${IMAGE_TAG}" \
            --tag "${IMAGE_NAME}:latest" \
            --file "${PROJECT_ROOT}/Dockerfile" \
            "${PROJECT_ROOT}" \
            || { echo "ERROR: Docker build failed or timed out (${BUILD_TIMEOUT}s ceiling)."; exit 1; }
        echo "  ✓ Image built: ${IMAGE_NAME}:${IMAGE_TAG}"
    fi
else
    echo "→ Step 1: Skipping build (--skip-build)"
fi

# ─── Step 2: ECR Login and Push ────────────────────────────────────
echo ""
echo "→ Step 2: Pushing to ECR..."

if [ "$DRY_RUN" = true ]; then
    echo "  [DRY RUN] Would push: ${ECR_URI}:${IMAGE_TAG} and ${ECR_URI}:latest"
else
    # Login to ECR
    aws ecr get-login-password --region "${AWS_REGION}" \
        | docker login --username AWS --password-stdin "${AWS_ACCOUNT}.dkr.ecr.${AWS_REGION}.amazonaws.com" \
        || { echo "ERROR: ECR login failed."; exit 1; }

    # Tag for ECR
    docker tag "${IMAGE_NAME}:${IMAGE_TAG}" "${ECR_URI}:${IMAGE_TAG}"
    docker tag "${IMAGE_NAME}:latest" "${ECR_URI}:latest"

    # Push both tags (same digest)
    docker push "${ECR_URI}:${IMAGE_TAG}" \
        || { echo "ERROR: Failed to push ${ECR_URI}:${IMAGE_TAG}. No image tag published."; exit 1; }
    docker push "${ECR_URI}:latest" \
        || { echo "ERROR: Failed to push ${ECR_URI}:latest."; exit 1; }

    echo "  ✓ Pushed: ${ECR_URI}:${IMAGE_TAG}"
    echo "  ✓ Pushed: ${ECR_URI}:latest"
fi

# ─── Step 3: CDK Deploy ────────────────────────────────────────────
echo ""
echo "→ Step 3: Running cdk deploy..."

if [ ! -x "${CDK_BIN}" ]; then
    echo "ERROR: CDK CLI not found at ${CDK_BIN}. Run 'make iac-bootstrap' first."
    exit 1
fi

if [ "$DRY_RUN" = true ]; then
    echo "  [DRY RUN] Would run: cdk deploy -c imageTag=${IMAGE_TAG}"
else
    cd "${INFRA_DIR}"
    "${CDK_BIN}" deploy \
        --require-approval never \
        -c "imageTag=${IMAGE_TAG}" \
        || { echo "ERROR: cdk deploy failed."; exit 1; }
    echo "  ✓ CDK deploy completed with imageTag=${IMAGE_TAG}"
fi

echo ""
echo "═══════════════════════════════════════════════════════════"
echo "  Deploy complete. Image tag: ${IMAGE_TAG}"
echo "═══════════════════════════════════════════════════════════"
