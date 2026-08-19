"""Preflight checks for IaC deployment.

Nine named checks verify identity, region, required services, and permissions
before a CDK deployment is attempted. Each check returns a structured result
with pass/fail/unavailable outcome vocabulary.

Only an identity or region mismatch exits non-zero. Every permission is
runtime-discovered per OQ-6.
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

# Outcome vocabulary
Outcome = Literal["pass", "fail", "degraded", "unavailable", "skipped"]

EXPECTED_ACCOUNT = "700587405264"
EXPECTED_REGION = "us-east-1"


@dataclass
class CheckResult:
    """Structured result for a single preflight check."""

    name: str
    outcome: Outcome
    message: str
    elapsed_seconds: float = 0.0


@dataclass
class PreflightReport:
    """Full preflight report with all check results."""

    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    checks: list[CheckResult] = field(default_factory=list)
    exit_code: int = 0


def _get_boto3_client(service: str, region: str = EXPECTED_REGION):
    """Lazily import boto3 and create a client."""
    import boto3

    return boto3.client(service, region_name=region)


def ecr_repository_exists() -> CheckResult:
    """Check if the ECR repository exists."""
    start = time.time()
    try:
        ecr = _get_boto3_client("ecr")
        ecr.describe_repositories(
            repositoryNames=["predictive-asset-maintenance"]
        )
        return CheckResult(
            name="ecr_repository_exists",
            outcome="pass",
            message="ECR repository 'predictive-asset-maintenance' exists.",
            elapsed_seconds=time.time() - start,
        )
    except Exception as exc:
        from botocore.exceptions import ClientError

        if isinstance(exc, ClientError):
            error_code = exc.response["Error"]["Code"]
            if error_code == "RepositoryNotFoundException":
                return CheckResult(
                    name="ecr_repository_exists",
                    outcome="unavailable",
                    message="ECR repository not found. It will be created by the CDK stack.",
                    elapsed_seconds=time.time() - start,
                )
            if error_code in ("AccessDeniedException", "UnauthorizedOperation"):
                return CheckResult(
                    name="ecr_repository_exists",
                    outcome="unavailable",
                    message=f"ECR access denied: {error_code}",
                    elapsed_seconds=time.time() - start,
                )
        return CheckResult(
            name="ecr_repository_exists",
            outcome="unavailable",
            message=f"ECR check error: {exc}",
            elapsed_seconds=time.time() - start,
        )


def s3_bucket_exists() -> CheckResult:
    """Check if the artifact bucket exists."""
    start = time.time()
    try:
        import yaml

        deploy_cfg_path = Path("configs/deploy.yaml")
        bucket_name = "predictive-asset-maintenance-artifacts"
        if deploy_cfg_path.exists():
            with open(deploy_cfg_path) as f:
                cfg = yaml.safe_load(f)
            bucket_name = cfg.get("bucket_name", bucket_name)

        s3 = _get_boto3_client("s3")
        s3.head_bucket(Bucket=bucket_name)
        return CheckResult(
            name="s3_bucket_exists",
            outcome="pass",
            message=f"S3 bucket '{bucket_name}' exists and is accessible.",
            elapsed_seconds=time.time() - start,
        )
    except Exception as exc:
        from botocore.exceptions import ClientError

        if isinstance(exc, ClientError):
            error_code = exc.response["Error"]["Code"]
            if error_code in ("404", "NoSuchBucket"):
                return CheckResult(
                    name="s3_bucket_exists",
                    outcome="unavailable",
                    message="Artifact bucket not found. It will be created by the CDK stack.",
                    elapsed_seconds=time.time() - start,
                )
            if error_code in ("403", "AccessDenied"):
                return CheckResult(
                    name="s3_bucket_exists",
                    outcome="unavailable",
                    message="S3 bucket access denied.",
                    elapsed_seconds=time.time() - start,
                )
        return CheckResult(
            name="s3_bucket_exists",
            outcome="unavailable",
            message=f"S3 check error: {exc}",
            elapsed_seconds=time.time() - start,
        )


def bedrock_model_access() -> CheckResult:
    """Check if Bedrock model access is granted."""
    start = time.time()
    try:
        bedrock = _get_boto3_client("bedrock")
        response = bedrock.list_foundation_models()
        model_ids = [m["modelId"] for m in response.get("modelSummaries", [])]

        primary = "anthropic.claude-haiku-4-5-20251001-v1:0"
        fallback = "anthropic.claude-3-haiku-20240307-v1:0"

        found_primary = primary in model_ids
        found_fallback = fallback in model_ids

        if found_primary and found_fallback:
            return CheckResult(
                name="bedrock_model_access",
                outcome="pass",
                message=f"Both models accessible: {primary}, {fallback}",
                elapsed_seconds=time.time() - start,
            )
        missing = []
        if not found_primary:
            missing.append(primary)
        if not found_fallback:
            missing.append(fallback)
        return CheckResult(
            name="bedrock_model_access",
            outcome="unavailable",
            message=f"Models not found in listing: {', '.join(missing)}",
            elapsed_seconds=time.time() - start,
        )
    except Exception as exc:
        return CheckResult(
            name="bedrock_model_access",
            outcome="unavailable",
            message=f"Bedrock access check failed: {exc}",
            elapsed_seconds=time.time() - start,
        )


def app_runner_service_exists() -> CheckResult:
    """Check if App Runner service exists."""
    start = time.time()
    try:
        apprunner = _get_boto3_client("apprunner")
        response = apprunner.list_services()
        services = response.get("ServiceSummaryList", [])
        for svc in services:
            if "predictive-asset" in svc.get("ServiceName", "").lower():
                return CheckResult(
                    name="app_runner_service_exists",
                    outcome="pass",
                    message=f"App Runner service found: {svc['ServiceName']}",
                    elapsed_seconds=time.time() - start,
                )
        return CheckResult(
            name="app_runner_service_exists",
            outcome="unavailable",
            message="No matching App Runner service found. It will be created by the CDK stack.",
            elapsed_seconds=time.time() - start,
        )
    except Exception as exc:
        from botocore.exceptions import ClientError

        if isinstance(exc, ClientError):
            error_code = exc.response["Error"]["Code"]
            if error_code in ("AccessDeniedException", "UnauthorizedOperation"):
                return CheckResult(
                    name="app_runner_service_exists",
                    outcome="unavailable",
                    message=f"App Runner access denied: {error_code}. Service creation will be attempted during deploy.",
                    elapsed_seconds=time.time() - start,
                )
        return CheckResult(
            name="app_runner_service_exists",
            outcome="unavailable",
            message=f"App Runner check error: {exc}",
            elapsed_seconds=time.time() - start,
        )


def iam_role_exists() -> CheckResult:
    """Check if instance and task roles exist."""
    start = time.time()
    try:
        iam = _get_boto3_client("iam")
        roles_found = []
        roles_missing = []

        for role_name in [
            "DashboardInstanceRole",
            "DashboardAccessRole",
        ]:
            try:
                iam.get_role(RoleName=role_name)
                roles_found.append(role_name)
            except Exception:
                roles_missing.append(role_name)

        if roles_found and not roles_missing:
            return CheckResult(
                name="iam_role_exists",
                outcome="pass",
                message=f"IAM roles found: {', '.join(roles_found)}",
                elapsed_seconds=time.time() - start,
            )
        return CheckResult(
            name="iam_role_exists",
            outcome="unavailable",
            message=f"IAM roles will be created by CDK. Missing: {', '.join(roles_missing)}",
            elapsed_seconds=time.time() - start,
        )
    except Exception as exc:
        return CheckResult(
            name="iam_role_exists",
            outcome="unavailable",
            message=f"IAM role check error: {exc}",
            elapsed_seconds=time.time() - start,
        )


def cloudwatch_log_group() -> CheckResult:
    """Check if CloudWatch log group exists."""
    start = time.time()
    try:
        logs = _get_boto3_client("logs")
        response = logs.describe_log_groups(
            logGroupNamePrefix="/aws/apprunner/predictive-asset-maintenance"
        )
        groups = response.get("logGroups", [])
        if groups:
            return CheckResult(
                name="cloudwatch_log_group",
                outcome="pass",
                message=f"Log group found: {groups[0]['logGroupName']}",
                elapsed_seconds=time.time() - start,
            )
        return CheckResult(
            name="cloudwatch_log_group",
            outcome="unavailable",
            message="Log group not found. It will be created by the CDK stack.",
            elapsed_seconds=time.time() - start,
        )
    except Exception as exc:
        return CheckResult(
            name="cloudwatch_log_group",
            outcome="unavailable",
            message=f"CloudWatch log check error: {exc}",
            elapsed_seconds=time.time() - start,
        )


def vpc_connectivity() -> CheckResult:
    """Check VPC/networking. Always pass for App Runner (managed networking)."""
    start = time.time()
    return CheckResult(
        name="vpc_connectivity",
        outcome="pass",
        message="App Runner uses AWS-managed networking. No VPC configuration required.",
        elapsed_seconds=time.time() - start,
    )


def container_image_exists() -> CheckResult:
    """Check if the Docker image is in ECR."""
    start = time.time()
    try:
        ecr = _get_boto3_client("ecr")
        response = ecr.list_images(
            repositoryName="predictive-asset-maintenance",
            filter={"tagStatus": "TAGGED"},
        )
        images = response.get("imageIds", [])
        if images:
            tags = [img.get("imageTag", "untagged") for img in images[:5]]
            return CheckResult(
                name="container_image_exists",
                outcome="pass",
                message=f"Container images found in ECR. Tags: {', '.join(tags)}",
                elapsed_seconds=time.time() - start,
            )
        return CheckResult(
            name="container_image_exists",
            outcome="unavailable",
            message="No tagged images in ECR. Image will be built and pushed during deploy.",
            elapsed_seconds=time.time() - start,
        )
    except Exception as exc:
        return CheckResult(
            name="container_image_exists",
            outcome="unavailable",
            message=f"ECR image check error: {exc}",
            elapsed_seconds=time.time() - start,
        )


def sagemaker_training_create() -> CheckResult:
    """Check SageMaker permissions. Records unavailable on denial."""
    start = time.time()
    try:
        sm = _get_boto3_client("sagemaker")
        # Attempt a dry-run-like check by listing training jobs
        sm.list_training_jobs(MaxResults=1)
        return CheckResult(
            name="sagemaker_training_create",
            outcome="pass",
            message="SageMaker training job list accessible.",
            elapsed_seconds=time.time() - start,
        )
    except Exception as exc:
        from botocore.exceptions import ClientError

        if isinstance(exc, ClientError):
            error_code = exc.response["Error"]["Code"]
            if error_code in ("AccessDeniedException", "UnauthorizedOperation"):
                return CheckResult(
                    name="sagemaker_training_create",
                    outcome="unavailable",
                    message=f"SageMaker access denied: {error_code}. Tuning jobs will not be available.",
                    elapsed_seconds=time.time() - start,
                )
        return CheckResult(
            name="sagemaker_training_create",
            outcome="unavailable",
            message=f"SageMaker check error: {exc}",
            elapsed_seconds=time.time() - start,
        )


def _check_identity() -> tuple[str | None, str | None, str | None]:
    """Verify caller identity and region via STS."""
    try:
        sts = _get_boto3_client("sts")
        identity = sts.get_caller_identity()
        account = identity.get("Account")
        arn = identity.get("Arn")
        # Resolve the region from the client's meta
        region = sts.meta.region_name
        return account, region, arn
    except Exception:
        return None, None, None


def run_preflight() -> PreflightReport:
    """Execute all 9 preflight checks and produce the report.

    Identity and region mismatches exit non-zero.
    All other failures record 'unavailable' and exit zero.
    """
    report = PreflightReport()

    # --- Identity and region gate (hard failure) ---
    account, region, arn = _check_identity()

    if account is None:
        report.checks.append(
            CheckResult(
                name="identity_verification",
                outcome="fail",
                message="Unable to resolve AWS identity. Check credentials.",
            )
        )
        report.exit_code = 1
        _write_report(report)
        return report

    if account != EXPECTED_ACCOUNT:
        report.checks.append(
            CheckResult(
                name="identity_verification",
                outcome="fail",
                message=f"Account mismatch: resolved {account}, expected {EXPECTED_ACCOUNT}",
            )
        )
        report.exit_code = 1
        _write_report(report)
        return report

    if region != EXPECTED_REGION:
        report.checks.append(
            CheckResult(
                name="identity_verification",
                outcome="fail",
                message=f"Region mismatch: resolved {region}, expected {EXPECTED_REGION}",
            )
        )
        report.exit_code = 1
        _write_report(report)
        return report

    report.checks.append(
        CheckResult(
            name="identity_verification",
            outcome="pass",
            message=f"Identity verified: {arn} in {account}/{region}",
        )
    )

    # --- 9 named checks (soft failures → unavailable) ---
    checks = [
        ecr_repository_exists,
        s3_bucket_exists,
        bedrock_model_access,
        app_runner_service_exists,
        iam_role_exists,
        cloudwatch_log_group,
        vpc_connectivity,
        container_image_exists,
        sagemaker_training_create,
    ]

    for check_fn in checks:
        result = check_fn()
        report.checks.append(result)

    _write_report(report)
    return report


def _write_report(report: PreflightReport) -> Path:
    """Write the preflight report to outputs/reports/iac_preflight.json."""
    output_dir = Path("outputs/reports")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "iac_preflight.json"

    data = {
        "timestamp": report.timestamp,
        "exit_code": report.exit_code,
        "checks": [asdict(c) for c in report.checks],
    }
    with open(output_path, "w") as f:
        json.dump(data, f, indent=2)

    return output_path


def main() -> None:
    """CLI entry point for preflight checks."""
    print("Running IaC preflight checks...")
    print(f"Expected account: {EXPECTED_ACCOUNT}")
    print(f"Expected region:  {EXPECTED_REGION}")
    print()

    report = run_preflight()

    for check in report.checks:
        status_icon = {"pass": "✓", "fail": "✗", "unavailable": "○"}.get(
            check.outcome, "?"
        )
        print(f"  [{status_icon}] {check.name}: {check.outcome} — {check.message}")

    print()
    output_path = Path("outputs/reports/iac_preflight.json")
    print(f"Report written to: {output_path}")

    if report.exit_code != 0:
        print("\nPreflight FAILED. Fix identity/region issues before deploying.")
        sys.exit(report.exit_code)
    else:
        print("\nPreflight complete. All checks passed or recorded as unavailable.")


if __name__ == "__main__":
    main()
