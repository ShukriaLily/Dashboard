"""Unit tests for FeatureEngine.compute_interaction_features().

Tests cover:
- Basic interaction computation (product of two columns)
- All four configured interactions: condition_x_age, condition_x_traffic,
  age_x_structure_type, scour_x_age
- NaN in either source column produces NaN in product
- Missing source column skips that interaction with a warning
- Automatic label encoding of structure_type_main when
  structure_type_main_encoded is absent
- Preserves original columns and row count
- Empty DataFrame handled gracefully
"""

import numpy as np
import pandas as pd
import pytest

from src.feature_engine import FeatureConfig, FeatureEngine, InteractionFeatureDef


@pytest.fixture
def default_config() -> FeatureConfig:
    """Create a default FeatureConfig loaded with standard interaction defs."""
    return FeatureConfig(
        interaction_features=[
            InteractionFeatureDef(
                name="condition_x_age",
                col_a="lowest_applicable_rating",
                col_b="bridge_age",
            ),
            InteractionFeatureDef(
                name="condition_x_traffic",
                col_a="lowest_applicable_rating",
                col_b="aadt",
            ),
            InteractionFeatureDef(
                name="age_x_structure_type",
                col_a="bridge_age",
                col_b="structure_type_main_encoded",
            ),
            InteractionFeatureDef(
                name="scour_x_age",
                col_a="scour_risk_score",
                col_b="bridge_age",
            ),
        ]
    )


@pytest.fixture
def engine(default_config: FeatureConfig) -> FeatureEngine:
    """Create a FeatureEngine with default config."""
    return FeatureEngine(default_config)


class TestComputeInteractionFeatures:
    """Tests for FeatureEngine.compute_interaction_features()."""

    def test_basic_condition_x_age(self, engine: FeatureEngine):
        """condition_x_age should be lowest_applicable_rating * bridge_age."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001", "BR-002", "BR-003"],
                "lowest_applicable_rating": [5.0, 7.0, 3.0],
                "bridge_age": [40.0, 20.0, 60.0],
                "aadt": [5000.0, 10000.0, 2000.0],
                "structure_type_main_encoded": [1.0, 2.0, 3.0],
                "scour_risk_score": [3.0, 1.0, 5.0],
            }
        )

        result = engine.compute_interaction_features(df)

        assert "condition_x_age" in result.columns
        assert result["condition_x_age"].iloc[0] == pytest.approx(200.0)
        assert result["condition_x_age"].iloc[1] == pytest.approx(140.0)
        assert result["condition_x_age"].iloc[2] == pytest.approx(180.0)

    def test_basic_condition_x_traffic(self, engine: FeatureEngine):
        """condition_x_traffic should be lowest_applicable_rating * aadt."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001", "BR-002"],
                "lowest_applicable_rating": [5.0, 7.0],
                "bridge_age": [40.0, 20.0],
                "aadt": [5000.0, 10000.0],
                "structure_type_main_encoded": [1.0, 2.0],
                "scour_risk_score": [3.0, 1.0],
            }
        )

        result = engine.compute_interaction_features(df)

        assert "condition_x_traffic" in result.columns
        assert result["condition_x_traffic"].iloc[0] == pytest.approx(25000.0)
        assert result["condition_x_traffic"].iloc[1] == pytest.approx(70000.0)

    def test_basic_age_x_structure_type(self, engine: FeatureEngine):
        """age_x_structure_type should be bridge_age * structure_type_main_encoded."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001", "BR-002"],
                "lowest_applicable_rating": [5.0, 7.0],
                "bridge_age": [40.0, 20.0],
                "aadt": [5000.0, 10000.0],
                "structure_type_main_encoded": [3.0, 5.0],
                "scour_risk_score": [3.0, 1.0],
            }
        )

        result = engine.compute_interaction_features(df)

        assert "age_x_structure_type" in result.columns
        assert result["age_x_structure_type"].iloc[0] == pytest.approx(120.0)
        assert result["age_x_structure_type"].iloc[1] == pytest.approx(100.0)

    def test_basic_scour_x_age(self, engine: FeatureEngine):
        """scour_x_age should be scour_risk_score * bridge_age."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001", "BR-002"],
                "lowest_applicable_rating": [5.0, 7.0],
                "bridge_age": [40.0, 20.0],
                "aadt": [5000.0, 10000.0],
                "structure_type_main_encoded": [1.0, 2.0],
                "scour_risk_score": [3.0, 5.0],
            }
        )

        result = engine.compute_interaction_features(df)

        assert "scour_x_age" in result.columns
        assert result["scour_x_age"].iloc[0] == pytest.approx(120.0)
        assert result["scour_x_age"].iloc[1] == pytest.approx(100.0)

    def test_nan_in_col_a_produces_nan(self, engine: FeatureEngine):
        """NaN in the first source column should produce NaN in the product."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001", "BR-002"],
                "lowest_applicable_rating": [np.nan, 7.0],
                "bridge_age": [40.0, 20.0],
                "aadt": [5000.0, 10000.0],
                "structure_type_main_encoded": [1.0, 2.0],
                "scour_risk_score": [3.0, 1.0],
            }
        )

        result = engine.compute_interaction_features(df)

        assert pd.isna(result["condition_x_age"].iloc[0])
        assert result["condition_x_age"].iloc[1] == pytest.approx(140.0)

    def test_nan_in_col_b_produces_nan(self, engine: FeatureEngine):
        """NaN in the second source column should produce NaN in the product."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001", "BR-002"],
                "lowest_applicable_rating": [5.0, 7.0],
                "bridge_age": [np.nan, 20.0],
                "aadt": [5000.0, 10000.0],
                "structure_type_main_encoded": [1.0, 2.0],
                "scour_risk_score": [3.0, 1.0],
            }
        )

        result = engine.compute_interaction_features(df)

        assert pd.isna(result["condition_x_age"].iloc[0])
        assert result["condition_x_age"].iloc[1] == pytest.approx(140.0)

    def test_both_nan_produces_nan(self, engine: FeatureEngine):
        """NaN in both source columns should produce NaN."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001"],
                "lowest_applicable_rating": [np.nan],
                "bridge_age": [np.nan],
                "aadt": [5000.0],
                "structure_type_main_encoded": [1.0],
                "scour_risk_score": [3.0],
            }
        )

        result = engine.compute_interaction_features(df)

        assert pd.isna(result["condition_x_age"].iloc[0])

    def test_missing_source_column_skips_interaction(self, engine: FeatureEngine):
        """If a source column is missing, that interaction is skipped."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001", "BR-002"],
                "lowest_applicable_rating": [5.0, 7.0],
                "bridge_age": [40.0, 20.0],
                # aadt is missing — condition_x_traffic should be skipped
                "structure_type_main_encoded": [1.0, 2.0],
                "scour_risk_score": [3.0, 1.0],
            }
        )

        result = engine.compute_interaction_features(df)

        # condition_x_age should be computed
        assert "condition_x_age" in result.columns
        # condition_x_traffic should NOT be computed (aadt missing)
        assert "condition_x_traffic" not in result.columns
        # age_x_structure_type should be computed
        assert "age_x_structure_type" in result.columns
        # scour_x_age should be computed
        assert "scour_x_age" in result.columns

    def test_missing_col_a_skips_interaction(self, engine: FeatureEngine):
        """If col_a is missing from DataFrame, the interaction is skipped."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001"],
                # lowest_applicable_rating is missing
                "bridge_age": [40.0],
                "aadt": [5000.0],
                "structure_type_main_encoded": [1.0],
                "scour_risk_score": [3.0],
            }
        )

        result = engine.compute_interaction_features(df)

        # Both condition_x_age and condition_x_traffic should be skipped
        assert "condition_x_age" not in result.columns
        assert "condition_x_traffic" not in result.columns
        # Other interactions should still work
        assert "age_x_structure_type" in result.columns
        assert "scour_x_age" in result.columns

    def test_auto_encode_structure_type_main(self, engine: FeatureEngine):
        """If structure_type_main_encoded missing but structure_type_main present,
        auto-create via label encoding."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001", "BR-002", "BR-003"],
                "lowest_applicable_rating": [5.0, 7.0, 3.0],
                "bridge_age": [40.0, 20.0, 60.0],
                "aadt": [5000.0, 10000.0, 2000.0],
                "structure_type_main": ["Steel", "Concrete", "Steel"],
                "scour_risk_score": [3.0, 1.0, 5.0],
            }
        )

        result = engine.compute_interaction_features(df)

        # structure_type_main_encoded should have been created
        assert "structure_type_main_encoded" in result.columns
        # age_x_structure_type should be computed
        assert "age_x_structure_type" in result.columns
        # Same structure types get same codes
        assert (
            result["structure_type_main_encoded"].iloc[0]
            == result["structure_type_main_encoded"].iloc[2]
        )
        # Different structure types get different codes
        assert (
            result["structure_type_main_encoded"].iloc[0]
            != result["structure_type_main_encoded"].iloc[1]
        )

    def test_auto_encode_structure_type_nan_handling(self, engine: FeatureEngine):
        """Label encoding should map NaN structure_type_main to NaN in encoded."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001", "BR-002", "BR-003"],
                "lowest_applicable_rating": [5.0, 7.0, 3.0],
                "bridge_age": [40.0, 20.0, 60.0],
                "aadt": [5000.0, 10000.0, 2000.0],
                "structure_type_main": ["Steel", None, "Concrete"],
                "scour_risk_score": [3.0, 1.0, 5.0],
            }
        )

        result = engine.compute_interaction_features(df)

        assert "structure_type_main_encoded" in result.columns
        # NaN in structure_type_main → NaN in encoded
        assert pd.isna(result["structure_type_main_encoded"].iloc[1])
        # NaN encoded → NaN in the interaction product
        assert pd.isna(result["age_x_structure_type"].iloc[1])

    def test_preserves_original_columns(self, engine: FeatureEngine):
        """compute_interaction_features should not remove any original columns."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001"],
                "lowest_applicable_rating": [5.0],
                "bridge_age": [40.0],
                "aadt": [5000.0],
                "structure_type_main_encoded": [1.0],
                "scour_risk_score": [3.0],
                "extra_column": ["test"],
                "another_col": [123],
            }
        )

        result = engine.compute_interaction_features(df)

        for col in df.columns:
            assert col in result.columns, f"Original column '{col}' should be preserved"

    def test_preserves_row_count(self, engine: FeatureEngine):
        """Output should have the same number of rows as input."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001", "BR-002", "BR-003", "BR-004"],
                "lowest_applicable_rating": [5.0, 7.0, 3.0, 8.0],
                "bridge_age": [40.0, 20.0, 60.0, 10.0],
                "aadt": [5000.0, 10000.0, 2000.0, 15000.0],
                "structure_type_main_encoded": [1.0, 2.0, 3.0, 1.0],
                "scour_risk_score": [3.0, 1.0, 5.0, 2.0],
            }
        )

        result = engine.compute_interaction_features(df)

        assert len(result) == len(df)

    def test_empty_dataframe(self, engine: FeatureEngine):
        """Should handle empty DataFrame gracefully."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": pd.Series([], dtype=str),
                "lowest_applicable_rating": pd.Series([], dtype=float),
                "bridge_age": pd.Series([], dtype=float),
                "aadt": pd.Series([], dtype=float),
                "structure_type_main_encoded": pd.Series([], dtype=float),
                "scour_risk_score": pd.Series([], dtype=float),
            }
        )

        result = engine.compute_interaction_features(df)

        assert len(result) == 0
        assert "condition_x_age" in result.columns
        assert "condition_x_traffic" in result.columns
        assert "age_x_structure_type" in result.columns
        assert "scour_x_age" in result.columns

    def test_no_interaction_features_configured(self):
        """If no interaction features are configured, method returns df unchanged."""
        config = FeatureConfig(interaction_features=[])
        engine = FeatureEngine(config)

        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001"],
                "lowest_applicable_rating": [5.0],
                "bridge_age": [40.0],
            }
        )

        result = engine.compute_interaction_features(df)

        # Only original columns should be present
        assert set(result.columns) == set(df.columns)
        assert len(result) == 1

    def test_zero_values_produce_zero_product(self, engine: FeatureEngine):
        """Zero in a source column produces zero in the product (not NaN)."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001"],
                "lowest_applicable_rating": [0.0],
                "bridge_age": [40.0],
                "aadt": [0.0],
                "structure_type_main_encoded": [1.0],
                "scour_risk_score": [0.0],
            }
        )

        result = engine.compute_interaction_features(df)

        assert result["condition_x_age"].iloc[0] == pytest.approx(0.0)
        assert result["condition_x_traffic"].iloc[0] == pytest.approx(0.0)
        assert result["scour_x_age"].iloc[0] == pytest.approx(0.0)

    def test_all_source_columns_missing(self, engine: FeatureEngine):
        """If all source columns are missing, no interactions computed."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001", "BR-002"],
                "some_unrelated_column": [1.0, 2.0],
            }
        )

        result = engine.compute_interaction_features(df)

        # No interaction columns should be added
        assert "condition_x_age" not in result.columns
        assert "condition_x_traffic" not in result.columns
        assert "age_x_structure_type" not in result.columns
        assert "scour_x_age" not in result.columns
        # Original columns preserved
        assert "challenge_bridge_id" in result.columns
        assert "some_unrelated_column" in result.columns
