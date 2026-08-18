"""Unit tests for src/models/split module.

Verifies:
- No bridge overlap between train and validation sets
- Approximate 70/30 split ratio
- Deterministic output (same seed produces same split)
- All target/ID columns excluded from features
"""

import numpy as np
import pandas as pd
import pytest

from src.models.split import create_train_val_split, get_feature_columns


# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def sample_df() -> pd.DataFrame:
    """Create a sample DataFrame mimicking cleaned_train.parquet structure.

    Contains 100 rows across 20 bridges (5 observations each).
    """
    rng = np.random.default_rng(42)
    n_bridges = 20
    obs_per_bridge = 5
    n_rows = n_bridges * obs_per_bridge

    bridge_ids = [f"BR-{i:04d}" for i in range(n_bridges)]
    rows = []
    for bridge_id in bridge_ids:
        for seq in range(1, obs_per_bridge + 1):
            rows.append(
                {
                    "challenge_bridge_id": bridge_id,
                    "inspection_observation_id": f"{bridge_id}_obs_{seq}",
                    "inspection_sequence": seq,
                    "deck_condition": rng.integers(3, 9),
                    "superstructure_condition": rng.integers(3, 9),
                    "substructure_condition": rng.integers(3, 9),
                    "culvert_condition": float("nan"),
                    "aadt": rng.integers(100, 50000),
                    "operating_rating": rng.uniform(10, 80),
                    "inventory_rating": rng.uniform(10, 60),
                    "bridge_age": rng.integers(5, 100),
                    "lowest_applicable_rating": rng.integers(3, 9),
                    "months_since_previous_inspection": 24.0 if seq > 1 else 24.0,
                    "months_since_first_inspection": (seq - 1) * 24.0,
                    "snapshot_year": 2020 + seq,
                    "year_built": rng.integers(1940, 2010),
                    "bridge_year_built": rng.integers(1940, 2010),
                    # Target columns
                    "next_lowest_applicable_rating": rng.integers(3, 9),
                    "deteriorated_next_inspection": float(rng.choice([0, 1])),
                    "class_worsened_next_inspection": float(rng.choice([0, 1])),
                    "rating_change": rng.uniform(-2, 1),
                    "months_to_next_inspection": rng.uniform(18, 30),
                    "next_condition_class": rng.choice(["Good", "Fair", "Poor"]),
                    # Metadata columns
                    "condition_class": rng.choice(["Good", "Fair", "Poor"]),
                    "has_invalid_rating": False,
                    "feature_intersected": "some_feature",
                    # Non-numeric columns (categoricals)
                    "county": rng.choice(["Kent", "Sussex", "New Castle"]),
                    "owner": rng.choice(["01", "02", "03"]),
                    "owner_label": rng.choice(["State", "County", "City"]),
                    "structure_type_main": "01",
                    "structure_type_main_label": "Concrete",
                    "maintenance_responsibility": "01",
                    "maintenance_responsibility_label": "State Highway Agency",
                    # Boolean (numeric)
                    "is_culvert": False,
                }
            )

    df = pd.DataFrame(rows)
    return df


# =============================================================================
# Tests for get_feature_columns
# =============================================================================


class TestGetFeatureColumns:
    """Tests for the get_feature_columns function."""

    def test_excludes_id_columns(self, sample_df: pd.DataFrame) -> None:
        """ID columns must never appear in features."""
        features = get_feature_columns(sample_df)
        assert "inspection_observation_id" not in features
        assert "challenge_bridge_id" not in features

    def test_excludes_target_columns(self, sample_df: pd.DataFrame) -> None:
        """Target columns must never appear in features."""
        features = get_feature_columns(sample_df)
        assert "next_lowest_applicable_rating" not in features
        assert "deteriorated_next_inspection" not in features
        assert "class_worsened_next_inspection" not in features
        assert "rating_change" not in features
        assert "months_to_next_inspection" not in features
        assert "next_condition_class" not in features

    def test_excludes_metadata_columns(self, sample_df: pd.DataFrame) -> None:
        """Metadata columns must not appear in features."""
        features = get_feature_columns(sample_df)
        assert "condition_class" not in features
        assert "has_invalid_rating" not in features
        assert "feature_intersected" not in features

    def test_excludes_label_suffix_columns(self, sample_df: pd.DataFrame) -> None:
        """Columns ending with '_label' must not appear in features."""
        features = get_feature_columns(sample_df)
        label_cols = [c for c in features if c.endswith("_label")]
        assert label_cols == [], f"Label columns found in features: {label_cols}"

    def test_excludes_non_numeric_columns(self, sample_df: pd.DataFrame) -> None:
        """Object/string columns must not appear in features."""
        features = get_feature_columns(sample_df)
        for col in features:
            assert pd.api.types.is_numeric_dtype(
                sample_df[col]
            ), f"Non-numeric column '{col}' in features"

    def test_includes_numeric_features(self, sample_df: pd.DataFrame) -> None:
        """Expected numeric feature columns should be included."""
        features = get_feature_columns(sample_df)
        expected_present = [
            "deck_condition",
            "superstructure_condition",
            "substructure_condition",
            "aadt",
            "operating_rating",
            "inventory_rating",
            "bridge_age",
            "lowest_applicable_rating",
            "inspection_sequence",
        ]
        for col in expected_present:
            assert col in features, f"Expected feature '{col}' not found"

    def test_returns_sorted_list(self, sample_df: pd.DataFrame) -> None:
        """Feature columns should be returned in sorted order."""
        features = get_feature_columns(sample_df)
        assert features == sorted(features)

    def test_returns_non_empty(self, sample_df: pd.DataFrame) -> None:
        """Must return at least one feature column."""
        features = get_feature_columns(sample_df)
        assert len(features) > 0


# =============================================================================
# Tests for create_train_val_split
# =============================================================================


class TestCreateTrainValSplit:
    """Tests for the create_train_val_split function."""

    def test_no_bridge_overlap(self, sample_df: pd.DataFrame) -> None:
        """No bridge should appear in both train and validation sets."""
        _, _, _, _, groups_train, groups_val = create_train_val_split(
            sample_df, target_col="next_lowest_applicable_rating"
        )
        train_bridges = set(groups_train.unique())
        val_bridges = set(groups_val.unique())
        overlap = train_bridges & val_bridges
        assert overlap == set(), f"Bridge overlap found: {overlap}"

    def test_approximate_70_30_split(self, sample_df: pd.DataFrame) -> None:
        """Split should be approximately 70/30 (within tolerance)."""
        X_train, X_val, _, _, _, _ = create_train_val_split(
            sample_df, target_col="next_lowest_applicable_rating"
        )
        total = len(X_train) + len(X_val)
        val_ratio = len(X_val) / total
        # Allow tolerance because GroupShuffleSplit splits by groups
        assert 0.2 <= val_ratio <= 0.4, f"Val ratio {val_ratio:.2f} outside [0.2, 0.4]"

    def test_deterministic_output(self, sample_df: pd.DataFrame) -> None:
        """Same random_state should produce identical splits."""
        result1 = create_train_val_split(
            sample_df, target_col="next_lowest_applicable_rating", random_state=42
        )
        result2 = create_train_val_split(
            sample_df, target_col="next_lowest_applicable_rating", random_state=42
        )
        # Compare X_train values
        pd.testing.assert_frame_equal(result1[0], result2[0])
        pd.testing.assert_frame_equal(result1[1], result2[1])
        pd.testing.assert_series_equal(result1[2], result2[2])
        pd.testing.assert_series_equal(result1[3], result2[3])

    def test_different_seeds_produce_different_splits(self, sample_df: pd.DataFrame) -> None:
        """Different random_state values should produce different splits."""
        _, _, _, _, groups1_train, _ = create_train_val_split(
            sample_df, target_col="next_lowest_applicable_rating", random_state=42
        )
        _, _, _, _, groups2_train, _ = create_train_val_split(
            sample_df, target_col="next_lowest_applicable_rating", random_state=99
        )
        # At least one bridge should differ between the two splits
        assert set(groups1_train.unique()) != set(groups2_train.unique())

    def test_all_rows_accounted_for(self, sample_df: pd.DataFrame) -> None:
        """Train + Val rows should equal total input rows."""
        X_train, X_val, _, _, _, _ = create_train_val_split(
            sample_df, target_col="next_lowest_applicable_rating"
        )
        assert len(X_train) + len(X_val) == len(sample_df)

    def test_features_exclude_target(self, sample_df: pd.DataFrame) -> None:
        """X_train and X_val should not contain the target column."""
        X_train, X_val, _, _, _, _ = create_train_val_split(
            sample_df, target_col="next_lowest_applicable_rating"
        )
        assert "next_lowest_applicable_rating" not in X_train.columns
        assert "next_lowest_applicable_rating" not in X_val.columns

    def test_features_exclude_id_columns(self, sample_df: pd.DataFrame) -> None:
        """X_train and X_val should not contain ID columns."""
        X_train, X_val, _, _, _, _ = create_train_val_split(
            sample_df, target_col="next_lowest_applicable_rating"
        )
        assert "challenge_bridge_id" not in X_train.columns
        assert "inspection_observation_id" not in X_train.columns
        assert "challenge_bridge_id" not in X_val.columns
        assert "inspection_observation_id" not in X_val.columns

    def test_works_with_classification_target(self, sample_df: pd.DataFrame) -> None:
        """Should work equally well with binary classification target."""
        X_train, X_val, y_train, y_val, _, _ = create_train_val_split(
            sample_df, target_col="deteriorated_next_inspection"
        )
        assert len(X_train) > 0
        assert len(X_val) > 0
        # Classification target should be 0 or 1
        assert set(y_train.unique()).issubset({0.0, 1.0})
        assert set(y_val.unique()).issubset({0.0, 1.0})

    def test_raises_on_missing_target(self, sample_df: pd.DataFrame) -> None:
        """Should raise ValueError if target column doesn't exist."""
        with pytest.raises(ValueError, match="Target column"):
            create_train_val_split(sample_df, target_col="nonexistent_column")

    def test_raises_on_missing_group_col(self, sample_df: pd.DataFrame) -> None:
        """Should raise ValueError if group column doesn't exist."""
        with pytest.raises(ValueError, match="Group column"):
            create_train_val_split(
                sample_df, target_col="next_lowest_applicable_rating", group_col="missing"
            )

    def test_raises_on_invalid_val_fraction(self, sample_df: pd.DataFrame) -> None:
        """Should raise ValueError for val_fraction outside (0, 1)."""
        with pytest.raises(ValueError, match="val_fraction"):
            create_train_val_split(
                sample_df, target_col="next_lowest_applicable_rating", val_fraction=0.0
            )
        with pytest.raises(ValueError, match="val_fraction"):
            create_train_val_split(
                sample_df, target_col="next_lowest_applicable_rating", val_fraction=1.0
            )

    def test_with_real_data_shape(self) -> None:
        """Test with the actual cleaned_train.parquet if available."""
        try:
            df = pd.read_parquet(
                "outputs/artifacts/cleaned_train.parquet"
            )
        except FileNotFoundError:
            pytest.skip("cleaned_train.parquet not available")

        X_train, X_val, y_train, y_val, groups_train, groups_val = create_train_val_split(
            df, target_col="next_lowest_applicable_rating"
        )

        # Verify no bridge overlap
        overlap = set(groups_train.unique()) & set(groups_val.unique())
        assert overlap == set(), f"Bridge overlap: {overlap}"

        # Verify approximate split ratio (allow wider tolerance for group-based split)
        total = len(X_train) + len(X_val)
        val_ratio = len(X_val) / total
        assert 0.2 <= val_ratio <= 0.4, f"Val ratio {val_ratio:.2f} outside tolerance"

        # Verify total matches expected (1025 rows)
        assert total == 1025

        # Verify approximate row counts
        assert 600 <= len(X_train) <= 820, f"Train rows {len(X_train)} outside expected range"
        assert 200 <= len(X_val) <= 425, f"Val rows {len(X_val)} outside expected range"
