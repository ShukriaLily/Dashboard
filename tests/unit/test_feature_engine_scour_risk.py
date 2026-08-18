"""Unit tests for FeatureEngine.compute_scour_risk().

Tests cover:
- Mapping raw NBI codes to numeric risk scores
- Mapping decoded labels to numeric risk scores
- NaN scour_critical → NaN risk score
- Bridges not over waterways (code "N" or "9") → score 0
- Missing scour_critical column → all NaN with warning
- Risk scores are monotonically increasing with vulnerability
- Preserves original columns and row count
- Empty DataFrame handling
"""

import numpy as np
import pandas as pd
import pytest

from src.feature_engine import FeatureConfig, FeatureEngine


@pytest.fixture
def default_config() -> FeatureConfig:
    """Create a default FeatureConfig for testing."""
    return FeatureConfig()


@pytest.fixture
def engine(default_config: FeatureConfig) -> FeatureEngine:
    """Create a FeatureEngine with default config."""
    return FeatureEngine(default_config)


class TestComputeScourRisk:
    """Tests for FeatureEngine.compute_scour_risk()."""

    def test_raw_code_mapping(self, engine: FeatureEngine):
        """Raw NBI codes should map to correct risk scores."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": [
                    "BR-001", "BR-002", "BR-003", "BR-004", "BR-005",
                    "BR-006", "BR-007", "BR-008", "BR-009", "BR-010",
                    "BR-011", "BR-012", "BR-013",
                ],
                "scour_critical": [
                    "N", "9", "8", "7", "6", "5", "4", "3", "2", "1", "0", "U", "T"
                ],
            }
        )

        result = engine.compute_scour_risk(df)

        assert "scour_risk_score" in result.columns
        expected = [0.0, 0.0, 1.0, 2.0, 2.0, 3.0, 4.0, 7.0, 8.0, 9.0, 10.0, 5.0, 5.0]
        for i, exp_val in enumerate(expected):
            assert result["scour_risk_score"].iloc[i] == pytest.approx(exp_val), (
                f"Code '{df['scour_critical'].iloc[i]}' should map to {exp_val}, "
                f"got {result['scour_risk_score'].iloc[i]}"
            )

    def test_decoded_label_mapping(self, engine: FeatureEngine):
        """Decoded labels (from decode_categoricals) should map to correct scores."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": [
                    "BR-001", "BR-002", "BR-003", "BR-004", "BR-005",
                    "BR-006", "BR-007", "BR-008", "BR-009", "BR-010",
                    "BR-011", "BR-012", "BR-013",
                ],
                "scour_critical": [
                    "Bridge Not Over Waterway",
                    "Foundations on Dry Land",
                    "Stable (Foundations Above Scour)",
                    "Countermeasures Installed (Stable)",
                    "Low Risk (Scour Within Limits)",
                    "Low Risk (Stable, Within Limits)",
                    "Moderate (Countermeasures Installed)",
                    "Serious (Unstable, Action Required)",
                    "Critical (Unstable Countermeasures)",
                    "Imminent Failure (Scour Critical)",
                    "Bridge Has Failed",
                    "Unknown Foundation (Countermeasures Required)",
                    "Over Tidal Waterway (Not Yet Evaluated)",
                ],
            }
        )

        result = engine.compute_scour_risk(df)

        expected = [0.0, 0.0, 1.0, 2.0, 2.0, 3.0, 4.0, 7.0, 8.0, 9.0, 10.0, 5.0, 5.0]
        for i, exp_val in enumerate(expected):
            assert result["scour_risk_score"].iloc[i] == pytest.approx(exp_val), (
                f"Label '{df['scour_critical'].iloc[i]}' should map to {exp_val}, "
                f"got {result['scour_risk_score'].iloc[i]}"
            )

    def test_nan_scour_critical_produces_nan_risk(self, engine: FeatureEngine):
        """NaN scour_critical values should produce NaN risk scores."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001", "BR-002", "BR-003"],
                "scour_critical": ["8", np.nan, "5"],
            }
        )

        result = engine.compute_scour_risk(df)

        assert result["scour_risk_score"].iloc[0] == pytest.approx(1.0)
        assert pd.isna(result["scour_risk_score"].iloc[1])
        assert result["scour_risk_score"].iloc[2] == pytest.approx(3.0)

    def test_not_over_waterway_score_zero(self, engine: FeatureEngine):
        """Bridges not over waterways (code N or 9) should have risk score 0."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001", "BR-002", "BR-003", "BR-004"],
                "scour_critical": [
                    "N",
                    "9",
                    "Bridge Not Over Waterway",
                    "Foundations on Dry Land",
                ],
            }
        )

        result = engine.compute_scour_risk(df)

        assert (result["scour_risk_score"] == 0.0).all()

    def test_missing_scour_critical_column(self, engine: FeatureEngine):
        """If scour_critical column is missing, risk score should be all NaN."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001", "BR-002", "BR-003"],
                "deck_condition": [7, 6, 5],
            }
        )

        result = engine.compute_scour_risk(df)

        assert "scour_risk_score" in result.columns
        assert result["scour_risk_score"].isna().all()

    def test_preserves_original_columns(self, engine: FeatureEngine):
        """compute_scour_risk should not remove any original columns."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001"],
                "scour_critical": ["8"],
                "extra_column": ["test"],
                "another_col": [123],
            }
        )

        result = engine.compute_scour_risk(df)

        for col in df.columns:
            assert col in result.columns, f"Original column '{col}' should be preserved"

    def test_preserves_row_count(self, engine: FeatureEngine):
        """Output should have the same number of rows as input."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001", "BR-002", "BR-003", "BR-004"],
                "scour_critical": ["N", "8", "5", "2"],
            }
        )

        result = engine.compute_scour_risk(df)
        assert len(result) == len(df)

    def test_empty_dataframe(self, engine: FeatureEngine):
        """Should handle empty DataFrame gracefully."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": pd.Series([], dtype=str),
                "scour_critical": pd.Series([], dtype=str),
            }
        )

        result = engine.compute_scour_risk(df)

        assert len(result) == 0
        assert "scour_risk_score" in result.columns

    def test_risk_score_dtype_is_float64(self, engine: FeatureEngine):
        """scour_risk_score should be float64 dtype."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001", "BR-002"],
                "scour_critical": ["8", "5"],
            }
        )

        result = engine.compute_scour_risk(df)

        assert result["scour_risk_score"].dtype == np.float64

    def test_higher_vulnerability_has_higher_score(self, engine: FeatureEngine):
        """Risk scores should increase with vulnerability severity."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": [
                    "BR-001", "BR-002", "BR-003", "BR-004", "BR-005",
                ],
                # Ordered from least to most vulnerable
                "scour_critical": ["N", "8", "5", "3", "0"],
            }
        )

        result = engine.compute_scour_risk(df)

        scores = result["scour_risk_score"].tolist()
        # Each subsequent score should be >= previous
        for i in range(1, len(scores)):
            assert scores[i] >= scores[i - 1], (
                f"Score at index {i} ({scores[i]}) should be >= "
                f"score at index {i-1} ({scores[i-1]})"
            )

    def test_unknown_code_produces_nan(self, engine: FeatureEngine):
        """Unrecognized scour_critical values should produce NaN."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001", "BR-002", "BR-003"],
                "scour_critical": ["8", "INVALID_CODE", "5"],
            }
        )

        result = engine.compute_scour_risk(df)

        assert result["scour_risk_score"].iloc[0] == pytest.approx(1.0)
        assert pd.isna(result["scour_risk_score"].iloc[1])
        assert result["scour_risk_score"].iloc[2] == pytest.approx(3.0)

    def test_all_nan_scour_critical(self, engine: FeatureEngine):
        """If all scour_critical values are NaN, all risk scores should be NaN."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001", "BR-002", "BR-003"],
                "scour_critical": [np.nan, np.nan, np.nan],
            }
        )

        result = engine.compute_scour_risk(df)

        assert result["scour_risk_score"].isna().all()

    def test_mixed_codes_and_labels(self, engine: FeatureEngine):
        """Should handle a mix of raw codes and decoded labels in the same column."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001", "BR-002", "BR-003", "BR-004"],
                "scour_critical": [
                    "N",
                    "Stable (Foundations Above Scour)",
                    "5",
                    "Bridge Has Failed",
                ],
            }
        )

        result = engine.compute_scour_risk(df)

        assert result["scour_risk_score"].iloc[0] == pytest.approx(0.0)
        assert result["scour_risk_score"].iloc[1] == pytest.approx(1.0)
        assert result["scour_risk_score"].iloc[2] == pytest.approx(3.0)
        assert result["scour_risk_score"].iloc[3] == pytest.approx(10.0)
