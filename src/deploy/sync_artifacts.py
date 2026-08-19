"""Sync local outputs/ to S3 bucket for the dashboard to read.

Uploads artifacts, predictions, submission, and reports prefixes to the
configured S3 bucket. Reports file count and total bytes per prefix.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import yaml


def _load_bucket_name() -> str:
    """Resolve the S3 bucket name from env or deploy config."""
    bucket = os.environ.get("S3_BUCKET", "").strip()
    if bucket:
        return bucket

    deploy_cfg_path = Path("configs/deploy.yaml")
    if deploy_cfg_path.exists():
        with open(deploy_cfg_path) as f:
            cfg = yaml.safe_load(f)
        return cfg.get("bucket_name", "predictive-asset-maintenance-artifacts")

    return "predictive-asset-maintenance-artifacts"


PREFIXES = ["artifacts", "predictions", "submission", "reports"]


def sync_artifacts(bucket_name: str | None = None, dry_run: bool = False) -> dict:
    """Upload outputs/ subdirectories to matching S3 prefixes.

    Parameters
    ----------
    bucket_name : str | None
        Target S3 bucket. Resolved from config if not provided.
    dry_run : bool
        If True, list files without uploading.

    Returns
    -------
    dict with per-prefix file_count and total_bytes.
    """
    if bucket_name is None:
        bucket_name = _load_bucket_name()

    import boto3

    s3 = boto3.client("s3", region_name=os.environ.get("AWS_DEFAULT_REGION", "us-east-1"))

    results: dict[str, dict] = {}
    outputs_root = Path("outputs")

    for prefix in PREFIXES:
        source_dir = outputs_root / prefix
        if not source_dir.exists() or not any(source_dir.iterdir()):
            print(f"  ERROR: {source_dir} is absent or empty.", file=sys.stderr)
            sys.exit(1)

        file_count = 0
        total_bytes = 0

        for file_path in sorted(source_dir.rglob("*")):
            if file_path.is_file():
                relative = file_path.relative_to(outputs_root)
                s3_key = str(relative)
                file_size = file_path.stat().st_size

                if not dry_run:
                    s3.upload_file(str(file_path), bucket_name, s3_key)

                file_count += 1
                total_bytes += file_size

        results[prefix] = {
            "file_count": file_count,
            "total_bytes": total_bytes,
        }
        action = "Would upload" if dry_run else "Uploaded"
        print(f"  {action} {prefix}/: {file_count} files, {total_bytes:,} bytes")

    return results


def main() -> None:
    """CLI entry point for artifact sync."""
    import argparse

    parser = argparse.ArgumentParser(description="Sync outputs/ to S3 bucket")
    parser.add_argument("--bucket", help="Target S3 bucket name")
    parser.add_argument("--dry-run", action="store_true", help="List files without uploading")
    args = parser.parse_args()

    print(f"Syncing artifacts to S3...")
    bucket = args.bucket or _load_bucket_name()
    print(f"  Bucket: {bucket}")
    print()

    sync_artifacts(bucket_name=bucket, dry_run=args.dry_run)
    print("\nSync complete.")


if __name__ == "__main__":
    main()
