"""Train/Validation split utilities for bridge deterioration prediction.

Implements GroupShuffleSplit-based data splitting that ensures no bridge
(challenge_bridge_id) appears in both the training and validation sets,
preventing information leakage from the same bridge's earlier inspections.
"""

from __future__ import annotations

import logging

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


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """Return list of columns suitable for model training.

    Excludes:
    - ID columns (inspection_observation_id, challenge_bridge_id)
    - Target columns (next_lowest_applicable_rating, deteriorated_next_inspection, etc.)
    - Metadata columns (condition_class, has_invalid_rating, feature_intersected)
    - Columns ending with '_label' (decoded categorical labels)
    - Non-numeric columns (object/string/category dtypes)

    Args:
        df: DataFrame with all columns from the cleaned/engineered dataset.

    Returns:
        Sorted list of column names suitable as model features.
    """
    exclude = _ID_COLUMNS | _TARGET_COLUMNS | _METADATA_COLUMNS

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
