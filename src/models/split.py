"""Train/Validation split utilities for bridge deterioration prediction.

Implements GroupShuffleSplit-based data splitting that ensures no bridge
(challenge_bridge_id) appears in both the training and validation sets,
preventing information leakage from the same bridge's earlier inspections.
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

logger = logging.getLogger(__name__)

# Columns that must never be used as model features.
_ID_COLUMNS = frozenset(
    [
        "inspection_observation_id",
        "challenge_bridge_id",
    ]
)

_TARGET_COLUMNS = frozenset(
    [
        "next_lowest_applicable_rating",
        "deteriorated_next_inspection",
        "class_worsened_next_inspection",
        "next_condition_class",
        "rating_change",
        "months_to_next_inspection",
    ]
)

_METADATA_COLUMNS = frozenset(
    [
        "condition_class",
        "has_invalid_rating",
        "feature_intersected",
    ]
)

# Columns ending with these suffixes are decoded categorical labels — not features.
_LABEL_SUFFIX = "_label"

# ---------------------------------------------------------------------------
# Pavement-specific column sets (additive — D6 shared abstraction)
# ---------------------------------------------------------------------------

_PAVEMENT_ID_COLUMNS = frozenset(
    [
        "pavement_observation_id",
        "challenge_segment_id",
    ]
)

_PAVEMENT_TARGET_COLUMNS = frozenset(
    [
        "next_iri",
        "next_iri_class",
        "iri_change",
        "iri_increase_ge_10",
        "iri_class_worsened",
        "months_to_next_measurement",
    ]
)

_PAVEMENT_METADATA_COLUMNS = frozenset(
    [
        "is_labeled",
        "asset_class",
        "current_condition",
        "iri_class",
        "iri_value_type",
    ]
)

# The single R6.4 label-derived exclusion list for both asset classes.
LABEL_DERIVED_COLUMNS = _TARGET_COLUMNS | _PAVEMENT_TARGET_COLUMNS

# Group and sequence columns per asset class.
GROUP_COLUMN: dict[str, str] = {
    "bridge": "challenge_bridge_id",
    "pavement": "challenge_segment_id",
}

SEQUENCE_COLUMN: dict[str, str] = {
    "bridge": "inspection_sequence",
    "pavement": "measurement_sequence",
}


def get_feature_columns(df: pd.DataFrame, asset_class: str = "bridge") -> list[str]:
    """Return list of columns suitable for model training.

    Excludes:
    - ID columns (inspection_observation_id, challenge_bridge_id)
    - Target columns (next_lowest_applicable_rating, deteriorated_next_inspection, etc.)
    - Metadata columns (condition_class, has_invalid_rating, feature_intersected)
    - Columns ending with '_label' (decoded categorical labels)
    - Non-numeric columns (object/string/category dtypes)

    When asset_class is "pavement", also excludes pavement-specific ID,
    target, and metadata columns.

    Args:
        df: DataFrame with all columns from the cleaned/engineered dataset.
        asset_class: Either "bridge" (default) or "pavement". Controls which
            exclusion sets are applied.

    Returns:
        Sorted list of column names suitable as model features.
    """
    exclude = _ID_COLUMNS | _TARGET_COLUMNS | _METADATA_COLUMNS

    if asset_class == "pavement":
        exclude = exclude | _PAVEMENT_ID_COLUMNS | _PAVEMENT_TARGET_COLUMNS | _PAVEMENT_METADATA_COLUMNS

    feature_cols: list[str] = []
    for col in df.columns:
        # Skip explicitly excluded columns
        if col in exclude:
            continue
        # Skip label-suffix columns (decoded categoricals)
        if col.endswith(_LABEL_SUFFIX):
            continue
        # Only keep numeric columns
        if pd.api.types.is_numeric_dtype(df[col]):
            feature_cols.append(col)

    feature_cols.sort()
    logger.info("Selected %d feature columns from %d total columns", len(feature_cols), len(df.columns))
    return feature_cols


def create_train_val_split(
    df: pd.DataFrame,
    target_col: str,
    group_col: str = "challenge_bridge_id",
    val_fraction: float = 0.3,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series, pd.Series]:
    """Split data into train/validation sets ensuring no group (bridge) appears in both.

    Uses sklearn's GroupShuffleSplit to produce an approximate 70/30 split
    where all observations from a given bridge are in the same set. This
    prevents information leakage from a bridge's earlier inspections being
    in training while later ones are in validation.

    Args:
        df: Full training DataFrame with features and target.
        target_col: Name of the target column (e.g., 'next_lowest_applicable_rating'
            or 'deteriorated_next_inspection').
        group_col: Column containing bridge identifiers for grouping.
        val_fraction: Fraction of data to use for validation (default 0.3).
        random_state: Random seed for reproducibility.

    Returns:
        Tuple of (X_train, X_val, y_train, y_val, groups_train, groups_val)
        where X contains only feature columns.

    Raises:
        ValueError: If target_col or group_col not found in df.
        ValueError: If val_fraction not in (0, 1).
    """
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in DataFrame")
    if group_col not in df.columns:
        raise ValueError(f"Group column '{group_col}' not found in DataFrame")
    if not 0 < val_fraction < 1:
        raise ValueError(f"val_fraction must be in (0, 1), got {val_fraction}")

    feature_cols = get_feature_columns(df)
    X = df[feature_cols]
    y = df[target_col]
    groups = df[group_col]

    # GroupShuffleSplit provides a single random split respecting groups
    gss = GroupShuffleSplit(n_splits=1, test_size=val_fraction, random_state=random_state)
    train_idx, val_idx = next(gss.split(X, y, groups=groups))

    X_train = X.iloc[train_idx].reset_index(drop=True)
    X_val = X.iloc[val_idx].reset_index(drop=True)
    y_train = y.iloc[train_idx].reset_index(drop=True)
    y_val = y.iloc[val_idx].reset_index(drop=True)
    groups_train = groups.iloc[train_idx].reset_index(drop=True)
    groups_val = groups.iloc[val_idx].reset_index(drop=True)

    # Log split statistics
    n_train_bridges = groups_train.nunique()
    n_val_bridges = groups_val.nunique()
    logger.info(
        "Split: %d train rows (%d bridges), %d val rows (%d bridges)",
        len(X_train),
        n_train_bridges,
        len(X_val),
        n_val_bridges,
    )

    return X_train, X_val, y_train, y_val, groups_train, groups_val


def write_split_manifest(
    asset_class: str,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    label_cols: list[str],
    random_seed: int,
    reports_dir: str = "outputs/reports",
) -> Path:
    """Write a split manifest recording partition statistics and label prevalence.

    The manifest captures observation counts, asset counts, label prevalence
    per partition, and the random seed used for reproducibility verification.

    Args:
        asset_class: Either "bridge" or "pavement".
        train_df: Training partition DataFrame (must include the group column
            and all label columns).
        val_df: Validation partition DataFrame (same schema as train_df).
        label_cols: List of label column names whose prevalence should be
            recorded per partition.
        random_seed: The random seed used for the split.
        reports_dir: Directory in which to write the manifest file.

    Returns:
        Path to the written manifest JSON file.
    """
    group_col = GROUP_COLUMN[asset_class]

    def _partition_stats(df: pd.DataFrame, name: str) -> dict:
        stats: dict = {
            "name": name,
            "observation_count": len(df),
            "asset_count": int(df[group_col].nunique()),
            "label_prevalence": {},
        }
        for col in label_cols:
            if col in df.columns:
                non_null = df[col].dropna()
                if len(non_null) > 0:
                    # For binary columns, prevalence is the mean
                    if set(non_null.unique()).issubset({0, 1, 0.0, 1.0, True, False}):
                        stats["label_prevalence"][col] = {
                            "positive": int(non_null.sum()),
                            "negative": int(len(non_null) - non_null.sum()),
                            "rate": round(float(non_null.mean()), 6),
                        }
                    else:
                        # For continuous targets, record basic statistics
                        stats["label_prevalence"][col] = {
                            "count": int(len(non_null)),
                            "mean": round(float(non_null.mean()), 4),
                            "std": round(float(non_null.std()), 4),
                            "min": round(float(non_null.min()), 4),
                            "max": round(float(non_null.max()), 4),
                        }
            else:
                stats["label_prevalence"][col] = None
        return stats

    manifest = {
        "asset_class": asset_class,
        "random_seed": random_seed,
        "partitions": {
            "train": _partition_stats(train_df, "train"),
            "val": _partition_stats(val_df, "val"),
        },
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    output_dir = Path(reports_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"split_manifest_{asset_class}.json"
    output_path.write_text(json.dumps(manifest, indent=2))

    logger.info("Split manifest written to %s", output_path)
    return output_path


def assert_no_partition_overlap(
    asset_class: str,
    train_ids: pd.Series,
    val_ids: pd.Series,
) -> None:
    """Assert that no asset identifier appears in both train and validation sets.

    If any overlap is detected, exits with status code 1 and names up to
    20 of the offending identifiers.

    Args:
        asset_class: Either "bridge" or "pavement" (used in error messages).
        train_ids: Series of asset identifiers in the training partition.
        val_ids: Series of asset identifiers in the validation partition.

    Raises:
        SystemExit: If any identifier appears in both partitions.
    """
    train_set = set(train_ids.unique())
    val_set = set(val_ids.unique())
    overlap = train_set & val_set

    if overlap:
        n_overlap = len(overlap)
        sample = sorted(overlap)[:20]
        msg = (
            f"PARTITION OVERLAP DETECTED for {asset_class}: "
            f"{n_overlap} asset identifier(s) appear in both train and val. "
            f"Offending identifiers (up to 20): {sample}"
        )
        logger.error(msg)
        print(msg, file=sys.stderr)
        raise SystemExit(1)

    logger.info(
        "Partition overlap check passed for %s: 0 shared identifiers "
        "between %d train assets and %d val assets",
        asset_class,
        len(train_set),
        len(val_set),
    )
