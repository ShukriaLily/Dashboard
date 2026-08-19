# Implementation Plan: Pavement Asset Class, Submission Outputs, Bedrock Narratives, and IaC Deployment

## Overview

**P0 is the deliverable.** Tasks 1–12 follow the design's Build Sequence steps 1–12 exactly, because that order respects the data dependencies: nothing downstream can be built before the artifact it consumes exists. Every P0 task names the file to create or modify, the functions and classes to implement with their signatures from the design, the requirements it satisfies, and a concrete completion check. A developer or agent should be able to execute a P0 task without re-reading the design.

Tasks 13–21 are P1, one per Build Sequence step 13–21, deliberately left coarse. They exist so nothing is lost, not to be executed yet. Task 22 is P2, designed and not built.

Implementation language is **Python 3.10** with `from __future__ import annotations`, matching every existing module. Infrastructure (P1 task 20) is **AWS CDK TypeScript**. No new Python dependency is required by P0.

**Settled design decisions carried into these tasks. Do not re-litigate them.**

- **D1** — pavement regression is a single LightGBM `LGBMRegressor`, not an ensemble.
- **D2** — trend features are computed per R2.5 and left as NaN for LightGBM's learned default branch; `n_prior_measurements` is added as an explicit regime feature. 93.7% of labeled rows are first-measurement, so trend columns are mostly NA by construction. No imputation.
- **D3** — `scale_pos_weight = n_neg/n_pos ≈ 28.7`; reuse `src/models/classification.py::_compute_scale_pos_weight` and `optimize_threshold` unchanged; PR-AUC is the primary threshold-free metric; threshold = argmax F1; metrics reported as mean ± std over 5-fold `StratifiedGroupKFold` grouped by `challenge_segment_id`.
- **D4** — `objective="huber"`, `alpha=25.0` for the IRI extremes. No exclusion, no winsorization, no target transform.
- **D5** — prediction intervals from LightGBM quantile regression at alpha 0.05 and 0.95, nominal 90% coverage; post-process so lower ≤ upper and lower is clipped at 0.
- **D6** — **import unchanged**: `src/models/model_io.py`, `src/explainer.py::ModelExplainer`, `src/models/classification.py::{DeteriorationClassifier, _compute_scale_pos_weight, optimize_threshold}`, `src/prioritization.py::_min_max_normalize`, all `src/dashboard/components/*`. **Extend additively**: `src/models/split.py`, `src/dashboard/data_loader.py`, `src/dashboard/app.py`. **Duplicate deliberately**: loader, feature engine, regressor, prioritizer. **No restructuring of working bridge modules.**
- **D10** — one `src/dashboard/artifact_io.py` chokepoint switching on `S3_BUCKET`. No loader touches `Path` or `boto3` directly.
- **D11** — pavement risk score is 0–100 with tier boundaries 80/60/35. Bridge stays 0–1 with 0.80/0.60/0.35.
- **D13** — `dashboard_decision` DROP governs display and raw-model-input, not derivation. Record the `derivation_source_columns` allowlist in the manifest.

**Measured facts to encode as assertions or defaults.** 135,234 history rows across 27 columns, 0 duplicate ids, 0 null `iri`. 7,836 labeled rows; 45,126 test ids; 0 orphan ids in either direction; 0 train/test id overlap. `iri_increase_ge_10`: 264 positive / 7,572 negative = 3.37%. `iri_class_worsened`: 94 positive, so every metric it reports is low-confidence by R4.11. `iri` range 24.0–2977.0 with 2,893 rows above 400. Persistence baseline MAE 6.99, RMSE 44.19 — the bar the regressor must beat. 127,398 segments; `measurement_sequence` 1: 127,398 / 2: 7,342 / 3: 494. `months_to_next_measurement` median 12.0. IRI thresholds: Good < 95, Fair 95–170 inclusive, Poor > 170. The existing bridge submission columns are renamed on write: `predicted_next_rating` → `predicted_next_lowest_applicable_rating`, `deterioration_probability` → `prob_deteriorated_next_inspection`.

---

## Tasks

## P0 — the submission

- [x] 1. C1 Pavement_Loader — load, join, and govern the pavement table

  - [x] 1.1 Create the pavement package, load config, and the three readers
    - Create `src/pavement/__init__.py` (empty) and `src/pavement/data_loader.py`.
    - Create `configs/pavement.yaml` holding the paths and expected counts below.
    - Implement `@dataclass PavementLoadConfig` with defaults `history_path="pavement_track/hpms_pavement_history_2021_2024.csv"`, `labels_path="pavement_track/pavement_training_labels.csv"`, `test_path="pavement_track/pavement_test_observations.csv"`, `diagnostics_path="pavement_dashboard_diagnostics.csv"`, `schema_path="pavement_dashboard_schema.json"`, `expected_history_rows=135_234`, `expected_history_columns=27`, `expected_labeled_rows=7_836`, `expected_test_rows=45_126`, `output_parquet="outputs/artifacts/pavement_clean.parquet"`, `column_manifest="outputs/reports/pavement_column_manifest.json"`, plus `from_yaml(cls, path: str | Path) -> PavementLoadConfig`.
    - Implement `@dataclass ColumnDecision` with `column: str`, `dashboard_decision: str`, `role: str`, `retained: bool`.
    - Implement `PavementLoader.__init__(self, config: PavementLoadConfig)`, `read_history() -> pd.DataFrame` reading all 135,234 rows and all 27 columns before any selection, with `iri_value_type` at `dtype="string"` (mixed types in source) and `pavement_observation_id` / `challenge_segment_id` at `dtype="string"` so identifier fidelity holds through to the submission file, `read_labels() -> pd.DataFrame`, `read_test_observations() -> pd.DataFrame`, and `read_column_decisions() -> list[ColumnDecision]` that parses `pavement_dashboard_diagnostics.csv` and reads retention rather than recomputing it.
    - Follow `src/data_cleaner.py::DataCleaner`'s dataclass-config + `from_yaml` convention. Do not import or modify `DataCleaner`.
    - _Requirements: 1.1, 1.3, 1.4, 1.5_
    - Done when: `PavementLoader(cfg).read_history()` returns shape `(135234, 27)`, `read_column_decisions()` returns one `ColumnDecision` per pavement column, and `iri_value_type` has dtype `string`.

  - [x] 1.2 Implement the label join, the verification gate, and the CLI
    - In `src/pavement/data_loader.py`, implement `join_labels(self, history: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame` as a left join on `pavement_observation_id` retaining every history row and adding `is_labeled: bool`.
    - Implement `@dataclass PavementLoadReport` with `history_rows`, `history_columns`, `labeled_rows`, `test_rows`, `unlabeled_rows`, `duplicate_observation_ids`, `retained_columns: list[ColumnDecision]`, `dropped_columns: list[ColumnDecision]`, `derivation_source_columns: list[str]`, `verification_passed: bool`, `verification_failures: list[str]`.
    - Implement `verify(self, df) -> PavementLoadReport` asserting exactly 135,234 rows, every `pavement_observation_id` occurring exactly once, and exactly 7,836 rows carrying a `next_iri` label. Each failure string states measured and expected, e.g. `"history_rows: measured 135233, expected 135234"`.
    - Implement `load(self) -> tuple[pd.DataFrame, PavementLoadReport]` writing the **full joined table** — all 27 source columns plus the 6 non-key label columns plus `is_labeled` — to `outputs/artifacts/pavement_clean.parquet`, writing the manifest to `outputs/reports/pavement_column_manifest.json`, and raising `SystemExit(1)` with the measured-vs-expected text on any verification failure.
    - Set `derivation_source_columns` to the D13 allowlist: `iri`, `aadt`, `aadt_single_unit`, `aadt_combination`, `measurement_sequence`, `months_since_previous_measurement`, `year_last_construction`, `year_last_improvement`. Retain `iri_date_is_fallback` in the loaded table under R1.6's explicit override of its DROP row.
    - Implement `main() -> None` as `python -m src.pavement.data_loader [--config configs/pavement.yaml]`.
    - _Requirements: 1.2, 1.6, 1.7, 1.8_
    - Done when: `python -m src.pavement.data_loader` exits 0, `pavement_clean.parquet` holds 135,234 rows with 7,836 non-null `next_iri`, and the manifest records `verification_passed: true` with the 8-entry `derivation_source_columns` list.

  - [ ]* 1.3 Write property test for count verification
    - **Property 8: Count verification reports the measured value and fails loudly** — a loaded table whose row count, identifier uniqueness, or labeled-row count differs from expected exits non-zero with a message stating both measured and expected; a table matching all three exits zero.
    - Target file: `tests/property/test_property_pavement_loader.py`
    - **Validates: Requirements 1.8**

  - [ ]* 1.4 Write property test for the label join
    - **Property 9: The label join preserves every history row** — for any history frame and any subset of its identifiers carrying labels, the joined output holds exactly as many rows as the history frame and the labeled-marked row set equals exactly the supplied label identifier set.
    - Target file: `tests/property/test_property_pavement_loader.py`
    - **Validates: Requirements 1.2**

  - [ ]* 1.5 Write unit tests for the Pavement_Loader
    - Target file: `tests/unit/test_pavement_loader.py`. Assert DROP columns are excluded from the resolved modeling input set, the join retains every history row, `pavement_observation_id` is unique in the output, and the R1.8 gate exits non-zero and reports the measured value when the loaded or labeled row count differs.
    - _Requirements: 1.2, 1.3, 1.8, 24.1_

- [x] 2. C2 Pavement_Feature_Engine — longitudinal and cross-sectional features

  - [x] 2.1 Create the asset-class direction module
    - Create `src/pavement/direction.py` (~12 lines) with `ASSET_CLASS = "pavement"`, `WORSE_IS_HIGHER = True` (the bridge equivalent is `False`), `is_worsening(before: float, after: float) -> bool`, and `describe_condition_delta(before: float, after: float) -> str`.
    - Every pavement component that computes a condition direction, deterioration direction, or worsening comparison imports from here and writes `asset_class` into its output metadata.
    - _Requirements: 2.9, 2.10_
    - Done when: `is_worsening(100.0, 120.0)` is `True` and `is_worsening(120.0, 100.0)` is `False`.

  - [x] 2.2 Implement condition and trend features
    - Create `src/pavement/feature_engine.py`. Implement `@dataclass PavementFeatureConfig` with `iri_good_below=95.0`, `iri_poor_above=170.0`, `iri_extreme_low=0.0`, `iri_extreme_high=400.0`, `near_poor_window=15.0`, `feature_toggles` for `condition_class`/`trend_features`/`distress_features`/`context_features`/`interaction_features`, plus `from_yaml` and `from_schema(schema_path)` reading `iri_thresholds` from `pavement_dashboard_schema.json`.
    - Implement `compute_condition_features(self, df) -> pd.DataFrame` deriving `current_iri` from `iri`; `current_condition` as `Good` below 95, `Fair` 95 through 170 inclusive, `Poor` above 170; `current_condition_ord` 0/1/2; `distance_to_poor = 170 - current_iri`; `near_poor = 0 < distance_to_poor <= 15`; `iri_extreme_flag = current_iri` outside `[0, 400]`, retaining every flagged observation.
    - Implement `compute_trend_features(self, df) -> pd.DataFrame` sorting by `challenge_segment_id` ascending then `measurement_sequence` ascending, and deriving within each segment `iri_change_prev`, `iri_change_per_month` (`iri_change_prev / months_since_previous_measurement`), `iri_change_per_month_mean` (expanding mean over observed history), and `n_prior_measurements`. First observation of a segment: every trend feature is `pd.NA`, `n_prior_measurements = 0`. **Per D2, leave the NAs in place — no imputation.** Mirror `src/feature_engine.py::FeatureEngine.compute_rate_of_change`'s group-then-sort-then-diff mechanic.
    - _Requirements: 2.1, 2.2, 2.3, 2.4, 2.5, 2.6_
    - Done when: IRI 94 → `Good`, 95 → `Fair`, 170 → `Fair`, 171 → `Poor`; a two-row segment has `pd.NA` trend features and `n_prior_measurements = 0` on the sequence-1 row.

  - [x] 2.3 Implement distress, context, and interaction features
    - In `src/pavement/feature_engine.py`, implement `compute_distress_features(self, df)` producing `cracking_percent`, `rutting`, `faulting` each paired with a `*_present: bool` indicator that is true if and only if the measurement is non-null — so a recorded 0.0 yields `True` — plus `distress_measures_missing: int8` in 0–3 for R8.6.
    - Implement `compute_context_features(self, df)` producing `source_year`; `surface_type_cat`, `functional_system_cat`, `maintenance_operations_cat` as `pd.Categorical` with an explicit `"__missing__"` level; `aadt`, `aadt_log = log1p(aadt)`, `aadt_single_unit`, `aadt_combination`, `truck_share = (single_unit + combination) / aadt`; `pavement_age = source_year - year_last_construction` with `pavement_age_present`; `years_since_improvement` with `years_since_improvement_present`.
    - Implement `compute_interaction_features(self, df)` producing `iri_x_aadt_log = current_iri * aadt_log` and `iri_x_prior_count = current_iri * n_prior_measurements`.
    - Read `aadt`, `aadt_single_unit`, `aadt_combination` as derivation sources per D13 despite their DROP rows.
    - _Requirements: 2.7, 2.8_
    - Done when: a row with `faulting = 0.0` has `faulting_present = True`, a row with `faulting = NaN` has `faulting_present = False`, and a null `surface_type` lands in the `__missing__` category.

  - [x] 2.4 Implement `engineer()` and the feature manifest
    - In `src/pavement/feature_engine.py`, implement `engineer(self, df) -> tuple[pd.DataFrame, FeatureManifest]` running the five families in order, setting `asset_class = "pavement"` on every row, writing `outputs/artifacts/pavement_features.parquet` and `outputs/reports/pavement_feature_manifest.json`.
    - Implement `@dataclass FeatureManifest` with `asset_class`, `features: list[dict[str, str]]` of `{name, dtype, family, role}`, `feature_count`, `row_count`, `non_null_fraction: dict[str, float]` (this is what makes the D2 trend sparsity visible to a reviewer without running anything), `iri_thresholds`, `generated_at_utc`.
    - Add `main()` as `python -m src.pavement.feature_engine`.
    - _Requirements: 2.10, 2.11_
    - Done when: `pavement_features.parquet` holds 135,234 rows with roughly 28 model features, and the manifest's `non_null_fraction` for `iri_change_prev` is near 0.06.

  - [ ]* 2.5 Write property test for IRI condition derivation
    - **Property 1: IRI condition derivation is total, exclusive, and algebraically exact** — every finite non-negative IRI gets exactly one class agreeing with 95/170, `distance_to_poor` equals `170 - iri` exactly, and `near_poor` is true iff `0 < distance_to_poor <= 15`.
    - Target file: `tests/property/test_property_pavement_features.py`
    - **Validates: Requirements 2.1, 2.2, 2.3**

  - [ ]* 2.6 Write property test for extreme-value flagging
    - **Property 2: Extreme-value flagging never removes an observation** — output row count equals input row count, and `iri_extreme_flag` is true iff `current_iri` falls outside the inclusive range 0 to 400.
    - Target file: `tests/property/test_property_pavement_features.py`
    - **Validates: Requirements 2.4**

  - [ ]* 2.7 Write property test for trend feature ordering
    - **Property 3: Trend features are order-invariant and predecessor-correct** — computing on a row-permuted copy equals computing on the canonically sorted frame, and `iri_change_prev` equals the observation's IRI minus its immediate predecessor's IRI within the segment.
    - Target file: `tests/property/test_property_pavement_features.py`
    - **Validates: Requirements 2.5**

  - [ ]* 2.8 Write property test for first-measurement trend features
    - **Property 4: First measurements carry explicit missing trend features** — every observation holding the minimum `measurement_sequence` within its segment has an explicit missing value for each trend feature and a prior-measurement count of exactly 0.
    - Target file: `tests/property/test_property_pavement_features.py`
    - **Validates: Requirements 2.6**

  - [ ]* 2.9 Write property test for presence indicators and categorical encoding
    - **Property 5: Presence indicators distinguish a recorded zero from a missing measurement** — each `*_present` indicator is true iff the measurement is non-null, and every categorical encoding maps null inputs, and only null inputs, to the explicit missing category.
    - Target file: `tests/property/test_property_pavement_features.py`
    - **Validates: Requirements 2.7, 2.8**

  - [ ]* 2.10 Write unit tests for the Pavement_Feature_Engine
    - Target file: `tests/unit/test_pavement_feature_engine.py`. Assert IRI_Class at exactly 94, 95, 170, and 171, and that the first observation of a segment carries missing trend features with a prior-measurement count of 0.
    - _Requirements: 2.2, 2.6, 24.2_

- [x] 3. C7 Split contract extension — one label-exclusion list for both asset classes

  - [x] 3.1 Extend `src/models/split.py` additively with an `asset_class` parameter
    - Modify `src/models/split.py` only by addition. Leave `_ID_COLUMNS`, `_TARGET_COLUMNS`, `_METADATA_COLUMNS`, `_LABEL_SUFFIX`, and `create_train_val_split` unchanged.
    - Add `_PAVEMENT_ID_COLUMNS = frozenset({"pavement_observation_id", "challenge_segment_id"})`; `_PAVEMENT_TARGET_COLUMNS = frozenset({"next_iri", "next_iri_class", "iri_change", "iri_increase_ge_10", "iri_class_worsened", "months_to_next_measurement"})`; `_PAVEMENT_METADATA_COLUMNS = frozenset({"is_labeled", "asset_class", "current_condition", "iri_class", "iri_value_type"})`; `LABEL_DERIVED_COLUMNS = _TARGET_COLUMNS | _PAVEMENT_TARGET_COLUMNS` as the single R6.4 list; `GROUP_COLUMN = {"bridge": "challenge_bridge_id", "pavement": "challenge_segment_id"}`; `SEQUENCE_COLUMN = {"bridge": "inspection_sequence", "pavement": "measurement_sequence"}`.
    - Change `get_feature_columns(df: pd.DataFrame, asset_class: str = "bridge") -> list[str]`. The `"bridge"` default keeps every existing call site working with no edit.
    - This is the one place the design factors out a shared abstraction instead of duplicating (D6). Two copies of the exclusion list would drift, and drift here is silent leakage.
    - _Requirements: 6.1, 6.4_
    - Done when: `get_feature_columns(bridge_df)` returns the same list it returns today, and `get_feature_columns(pavement_df, "pavement")` excludes all six pavement label columns and both pavement identifier columns.

  - [x] 3.2 Add the split manifest writer and the overlap gate
    - In `src/models/split.py`, add `write_split_manifest(asset_class: str, train_df, val_df, label_cols: list[str], random_seed: int, reports_dir: str) -> Path` writing `outputs/reports/split_manifest_{asset_class}.json` with partition names, asset and observation counts per partition, label prevalence per partition, and the seed.
    - Add `assert_no_partition_overlap(asset_class: str, train_ids: pd.Series, val_ids: pd.Series) -> None` raising `SystemExit(1)` and naming up to 20 offending identifiers.
    - Pavement split shape: a single 70/30 `GroupShuffleSplit(random_state=42)` grouped by `challenge_segment_id` — the same mechanic and seed the bridge side uses — as the held-out partition for R3.3, R4.2, and R26. Where a segment has more than one measurement, later-sequence observations go to the evaluation partition.
    - _Requirements: 6.2, 6.5, 6.6, 6.7_
    - Done when: `split_manifest_pavement.json` and `split_manifest_bridge.json` both exist with prevalence recorded, an injected overlap exits non-zero naming the identifiers, and the existing bridge test suite is still green.

  - [ ]* 3.3 Write property test for temporal feature independence
    - **Property 6: Features never depend on future observations** — perturbing the source values of every strictly later observation leaves the computed feature vector at a given index unchanged.
    - Target file: `tests/property/test_property_pavement_leakage.py`
    - **Validates: Requirements 6.3**

  - [ ]* 3.4 Write property test for retention and label-exclusion boundaries
    - **Property 7: Retention decisions bound both the model and the display boundary** — the resolved model feature set and dashboard display field set each intersect the DROP set only within the recorded `derivation_source_columns` allowlist, every retained column carries its assigned role, and the resolved feature set intersects the label-derived column list nowhere for either asset class.
    - Target file: `tests/property/test_property_pavement_leakage.py`
    - **Validates: Requirements 1.3, 1.4, 6.4, 8.2**

  - [ ]* 3.5 Write property test for partition disjointness
    - **Property 18: Asset identifiers never span partitions** — group identifier sets are pairwise disjoint, partition row counts sum to the input row count, temporal splits keep the training maximum sequence at or below the evaluation minimum per asset, and an injected overlap exits non-zero naming exactly `min(20, overlap size)` identifiers that are genuinely in the overlap.
    - Target file: `tests/property/test_property_pavement_leakage.py`
    - **Validates: Requirements 6.1, 6.2, 6.6, 4.12, 7.6**

  - [ ]* 3.6 Write unit tests for the extended split contract
    - Target file: `tests/unit/test_split_asset_class.py`. Assert no identifier appears in two partitions for either asset class, and that existing bridge call sites behave identically with the new default parameter.
    - _Requirements: 6.1, 6.4, 24.4_

- [x] 4. C3 IRI_Regressor — next-IRI regression with huber and quantile intervals

  - [x] 4.1 Create the regression config and the point model
    - Create `src/pavement/models/__init__.py` and `src/pavement/models/regression.py`. Create `configs/model_pavement_regression.yaml`.
    - Declare `IRI_MODEL_NAME = "pavement_iri_regressor"`, `IRI_QUANTILE_LOWER, IRI_QUANTILE_UPPER = 0.05, 0.95`, and `DEFAULT_PARAMS = {"objective": "huber", "alpha": 25.0, "metric": "mae", "n_estimators": 1000, "learning_rate": 0.05, "num_leaves": 63, "max_depth": 6, "min_child_samples": 20, "subsample": 0.8, "colsample_bytree": 0.8, "reg_alpha": 0.1, "reg_lambda": 1.0, "verbose": -1, "random_state": 42}` per D4. **Huber is the R3.11 treatment. No exclusion, no winsorization, no target transform.**
    - Implement `IRIRegressor.__init__(self, params: dict | None = None, config_path: Path | None = None)` reading `configs/model_pavement_regression.yaml`, `train(self, X_train, y_train, X_val, y_val, early_stopping_rounds: int = 50) -> IRIRegressionMetrics` fitting on the 7,836 labeled observations only, and `predict(self, X) -> np.ndarray` returning `np.clip(raw, 0.0, None)`.
    - Parallel `src/models/regression.py::RatingRegressionModel`'s method shape. Do not modify that module. Note the divergences: `objective="huber"` in place of L2, and clip to `[0, ∞)` in place of `clip_predictions(0, 9)`.
    - _Requirements: 3.1, 3.2, 3.11_
    - Done when: a fitted model returns finite non-negative predictions for every row of the labeled frame, and `params["objective"] == "huber"` with `alpha == 25.0`.

  - [x] 4.2 Implement the quantile interval pair and artifact persistence
    - In `src/pavement/models/regression.py`, implement two extra fits at `alpha=0.05` and `alpha=0.95` and `predict_quantiles(self, X) -> tuple[np.ndarray, np.ndarray]` returning `(lower, upper)` element-wise sorted so lower ≤ upper, with lower clipped at 0, per D5. Mirror `RatingRegressionModel._train_quantile_model` / `predict_quantiles`.
    - Implement `save(self, output_dir: str = "outputs/artifacts/") -> Path` via `src.models.model_io.save_model` reused unchanged, with payload `{model, quantile_lower, quantile_upper, feature_names (ordered), params, library_versions: {lightgbm, sklearn, pandas, numpy}, random_seed, asset_class}`, and `load(cls, output_dir) -> IRIRegressor`.
    - _Requirements: 3.5, 3.8_
    - Done when: `predict_quantiles` satisfies `lower <= upper` and `lower >= 0` on every row, and a `save` / `load` round trip preserves the ordered feature list exactly.

  - [x] 4.3 Implement the persistence baseline, evaluation, and the metrics report
    - In `src/pavement/models/regression.py`, implement `persistence_baseline(current_iri: pd.Series) -> np.ndarray` predicting `next_iri = current_iri`. **Measured on all 7,836 labeled rows: RMSE 44.19, MAE 6.99 — record these as the baseline the model must beat.**
    - Implement `evaluate_regression(y_true, y_pred, y_lower, y_upper, current_iri, iri_extreme_flag, feature_count, random_seed) -> IRIRegressionMetrics` and serialize to `outputs/reports/pavement_regression_metrics.json` in the design's exact schema: `metrics.{rmse,mae}`; `baseline` block naming `persistence` with the definition, RMSE 44.188, MAE 6.993; `interval` block naming `lightgbm_quantile_regression`, quantiles `[0.05, 0.95]`, `nominal_coverage: 0.90`; `extreme_value_treatment` naming `robust_regression_objective`, `objective: "huber"`, `alpha: 25.0`, `excluded_observation_count: 0`; `iri_distribution` recording `measured_min: 24.0`, `measured_max: 2977.0`, `typical_value: 100`, `count_above_400: 2893`; and `stratified_metrics` as the labeled pair `all_evaluation_observations` and `iri_extreme_flag_false` with an observation count behind each.
    - Add `main()` as `python -m src.pavement.models.regression`.
    - _Requirements: 3.3, 3.4, 3.7, 3.9, 3.10, 3.12_
    - Done when: `pavement_regression_metrics.json` exists with both stratified metric pairs populated and MAE below the 6.99 persistence baseline.

  - [ ]* 4.4 Write unit tests for the IRI_Regressor
    - Target file: `tests/unit/test_pavement_regression.py`. Assert the huber objective is configured, quantile outputs are ordered, the `save`/`load` feature-order round trip holds, and the persistence baseline reproduces MAE 6.99 on the labeled frame.
    - _Requirements: 3.2, 3.4, 3.5, 3.8, 3.11_

- [x] 5. C4 IRI_Classifier — deterioration probability at 3.37% prevalence

  - [x] 5.1 Create the classification config and the imbalance-treated fit
    - Create `src/pavement/models/classification.py` and `configs/model_pavement_classification.yaml`.
    - Declare `PRIMARY_LABEL = "iri_increase_ge_10"` (264 positive / 7,572 negative, 3.37%), `SECONDARY_LABEL = "iri_class_worsened"` (94 positive), `CV_FOLDS = 5`, `THRESHOLD_CRITERION = "max_f1"`, `LOW_CONFIDENCE_MIN_POSITIVES = 30`.
    - Implement `IRIClassifier.__init__(self, params=None, config_path=None)` setting `scale_pos_weight` from the training partition via `src.models.classification._compute_scale_pos_weight` **imported unchanged** (D3, expected ≈ 28.7), and `train(self, X_train, y_train, X_val, y_val) -> IRIClassificationMetrics` that **reuses `src.models.classification.DeteriorationClassifier` unchanged** as the fitted estimator. `IRIClassifier` is a thin orchestrator. Do not modify `src/models/classification.py`.
    - _Requirements: 4.6_
    - Done when: the recorded treatment is `scaled_positive_class_objective_weight` with the parameter value near 28.68 and the computation string `"n_negative / n_positive on the training partition"`.

  - [x] 5.2 Implement probability output, the confidence flag, and threshold selection
    - In `src/pavement/models/classification.py`, implement `predict_proba(self, X) -> np.ndarray` returning positive-class probability in `[0.0, 1.0]`, and `predict_with_confidence(self, X) -> tuple[np.ndarray, np.ndarray]` returning `(probability, low_confidence_flag)` with the flag set when any model-required feature was missing and imputed for that row — always returning a probability, never raising.
    - Select the decision threshold with `src.models.classification.optimize_threshold` **imported unchanged**, criterion `max_f1` on the evaluation partition (D3), and record both the value and the criterion.
    - _Requirements: 4.1, 4.5, 4.10_
    - Done when: probabilities are within `[0, 1]` for every row including rows with injected missing features, those rows carry `low_confidence = True`, and the recorded threshold criterion is `max_f1`.

  - [x] 5.3 Implement cross-validated reporting, calibration, the secondary label, and the metrics report
    - In `src/pavement/models/classification.py`, implement `cross_validate(self, X, y, groups, folds: int = CV_FOLDS) -> CVMetrics` using `StratifiedGroupKFold` over the 7,836 labeled rows grouped by `challenge_segment_id` so R6.1 holds inside every fold, returning mean and std of AUC-ROC, PR-AUC, and F1 plus `per_fold_positive_counts` and `low_confidence` (true if any fold is below 30 positives).
    - Implement `calibration_summary(self, y_true, y_prob, deciles: int = 10) -> list[CalibrationBin]` with `@dataclass CalibrationBin(decile, lower_edge, upper_edge, n, mean_predicted, observed_rate)`, and `@dataclass CVMetrics(folds, auc_roc_mean, auc_roc_std, pr_auc_mean, pr_auc_std, f1_mean, f1_std, per_fold_positive_counts, low_confidence)`.
    - Fit the secondary `iri_class_worsened` classifier and report AUC-ROC, PR-AUC, and F1 for it. At 94 positives it yields roughly 19 per fold, below the 30-positive floor, so **every metric it reports is labeled low-confidence — that is expected, not a defect.**
    - Write `outputs/reports/pavement_classification_metrics.json` in the design's exact schema, including `prevalence.whole_label` at `{rate: 0.0337, positive: 264, negative: 7572, total: 7836}`, per-partition positive and negative counts, `single_split_metrics` with `primary_metric: "pr_auc"` and the `accuracy_note` stating accuracy is insufficient on its own because a negative-only predictor scores 96.6% here, `cross_validated_metrics` with `scheme: "StratifiedGroupKFold"` and `group_column: "challenge_segment_id"`, the calibration summary, and the `secondary_label` block with `low_confidence: true` and its reason.
    - Implement `save(self, output_dir)` and `main()` as `python -m src.pavement.models.classification`.
    - _Requirements: 4.2, 4.3, 4.4, 4.7, 4.8, 4.9, 4.11, 4.12_
    - Done when: the metrics file reports PR-AUC as primary with mean ± std over 5 folds, every fold's positive count is recorded, and the secondary label block is flagged low-confidence.

  - [ ]* 5.4 Write unit tests for the IRI_Classifier
    - Target file: `tests/unit/test_pavement_classification.py`. Assert the `scale_pos_weight` computation, that the threshold criterion is recorded, that calibration bins tile `[0, 1]` without gaps or overlap, and that the secondary-label metrics carry the low-confidence label.
    - _Requirements: 4.5, 4.6, 4.7, 4.8, 4.11_

- [x] 6. C6 Pavement prediction driver — score every required identifier

  - [x] 6.1 Implement feature resolution and the prediction writer
    - Create `src/pavement/predict.py`. Implement `resolve_inference_features(identifiers: pd.Series, features: pd.DataFrame, feature_names: list[str]) -> tuple[pd.DataFrame, pd.Index]` left-joining identifiers to `pavement_features.parquet` on `pavement_observation_id` and reindexing columns to `feature_names` in trained order, returning `(X, unresolved_index)`.
    - Implement `generate_pavement_predictions(features_path, artifacts_dir, predictions_dir, identifiers: pd.Series | None = None) -> pd.DataFrame` scoring every supplied id, defaulting to all 45,126 test ids plus the 7,836 labeled ids, and writing `outputs/predictions/pavement_predictions.csv` with columns `pavement_observation_id`, `challenge_segment_id`, `predicted_next_iri`, `predicted_next_iri_lower`, `predicted_next_iri_upper`, `interval_nominal_coverage` (0.90), `prob_iri_increase_ge_10`, `prob_iri_class_worsened`, `low_confidence`, `is_test_observation`, `asset_class`.
    - Rows with missing required features are imputed, still receive a probability, and carry `low_confidence = True`.
    - Parallel `src/predict.py::generate_predictions` minus its ensemble-weighting and survival-hazard branches. Do not modify `src/predict.py`.
    - _Requirements: 3.6, 4.1, 4.10_
    - Done when: `pavement_predictions.csv` holds 52,962 rows, every one of the 45,126 test ids appears exactly once, and no predicted cell is null.

  - [x] 6.2 Emit the pavement validation-prediction artifact
    - In `src/pavement/predict.py`, implement `emit_validation_predictions(...) -> Path` writing `outputs/artifacts/validation_predictions_pavement.parquet` — the uniform artifact `ModelValidator` consumes — with one row per held-out evaluation observation and columns `observation_id`, `asset_id`, `y_true`, `y_pred`, `pi_lower`, `pi_upper`, `nominal_coverage`, `y_true_class`, `y_prob`, `threshold`, `persistence_pred` (= `current_iri`), `disagg_county` (all null, see OQ-5), `disagg_functional_class`, `disagg_subtype` (= `surface_type`), `iri_extreme_flag`, `asset_class`.
    - Reproduce the held-out partition with `GroupShuffleSplit(test_size=0.3, random_state=42)`, identical to training, so the partition is the same one the metrics files report on.
    - Add `main()` as `python -m src.pavement.predict`.
    - _Requirements: 3.5, 3.6, 26.7_
    - Done when: `validation_predictions_pavement.parquet` exists with all 16 columns, `pi_lower <= pi_upper` on every row, and its row count equals the evaluation-partition row count recorded in `split_manifest_pavement.json`.

  - [ ]* 6.3 Write property test for predicted-value domains
    - **Property 10: Predicted values stay inside their declared domain at every stage** — for any feature frame, including frames with extreme, non-finite, and missing values, every predicted next-IRI is finite and at least 0, every probability is finite and within `[0, 1]`, every bridge rating written to a submission is within `[0, 9]`, and no written submission cell is null.
    - Target file: `tests/property/test_property_pavement_predictions.py`
    - **Validates: Requirements 3.2, 4.1, 7.7**

  - [ ]* 6.4 Write property test for prediction interval ordering
    - **Property 11: Prediction intervals are ordered and non-negative** — every produced interval satisfies lower ≤ upper, and every pavement lower bound is at least 0.
    - Target file: `tests/property/test_property_pavement_predictions.py`
    - **Validates: Requirements 3.5**

- [x] 7. C5 Pavement_Prioritizer and Pavement_Explainer — the actionable work list

  - [x] 7.1 Add the pavement block to the prioritization config
    - Modify `configs/prioritization.yaml` **additively**. Leave every existing bridge key untouched.
    - Add a `pavement:` block with `risk_weights` `{predicted_iri: 0.30, deterioration_prob: 0.35, condition_severity: 0.20, aadt: 0.15}` summing to 1.0; `tier_thresholds` `{Critical: 80.0, High: 60.0, Medium: 35.0}` on the **0–100 scale per D11**; and a `tiebreaker` entry. Add `review_thresholds:` with `interval_width_rating_points: 2.0` and `interval_width_iri: 40.0`.
    - Reuse the existing `scenario_simulator.cost_multiplier_per_cycle: 1.3` index for pavement with the cycle length changed from 24 months to the measured pavement median of 12 months. Any cost implication is a relative multiplier with its basis stated, never a dollar figure.
    - _Requirements: 5.1, 5.2, 5.8_
    - Done when: the bridge keys are byte-identical to before, and the pavement weights load and sum to 1.0.

  - [x] 7.2 Implement the Pavement_Explainer
    - Create `src/pavement/explain.py`. Implement `load_feature_label_map(path: str) -> dict[str, str]` where the path comes from the Bedrock_Config `feature_label_map_path` value rather than being hardcoded, `humanize(raw_name: str, label_map: dict[str, str]) -> str` returning the mapped label or `raw_name.replace("_", " ")`, and `top_contributing_factors(model, X, k: int = 5, label_map=None) -> list[list[ContributingFactor]]` returning the k factors of greatest absolute contribution with signed values, descending by absolute value.
    - Implement `@dataclass ContributingFactor(name, raw_name, contribution, method)`.
    - **Reuse `src/explainer.py::ModelExplainer` unchanged** for SHAP; fall back to permutation importance where SHAP is unavailable for the fitted model family and name the method in the output. Extend `src/dashboard/components/charts.py::format_feature_name` rather than reimplementing it.
    - Create `configs/feature_labels.yaml` holding the Feature_Label_Map for the pavement feature names.
    - _Requirements: 5.5, 5.6, 5.7_
    - Done when: `top_contributing_factors` returns 5 humanized factors with signed values for a fitted model, and `attribution_method` is recorded as `shap` or `permutation_importance`.

  - [x] 7.3 Implement the Pavement_Prioritizer
    - Create `src/pavement/prioritization.py`. Implement `@dataclass PavementRiskWeights(predicted_iri=0.30, deterioration_prob=0.35, condition_severity=0.20, aadt=0.15)`, `PAVEMENT_TIER_THRESHOLDS = {"Critical": 80.0, "High": 60.0, "Medium": 35.0}`, and `PAVEMENT_TIERS = ("Critical", "High", "Medium", "Low")` — the same vocabulary the bridge track uses, on a different scale (D11).
    - Implement `PavementRiskScorer.compute_risk_score(self, predictions) -> pd.Series` producing 0.0–100.0 inclusive from normalized predicted `next_iri`, `P(iri_increase_ge_10)`, condition severity (Poor 1.0 / Fair 0.5 / Good 0.0), and normalized `log1p(aadt)`; `assign_priority_tier(self, risk_scores) -> pd.Series`; and `rank_segments(self, predictions) -> pd.DataFrame` with the deterministic total order **risk_score desc, then aadt desc with NaN filled to -1.0, then `pavement_observation_id` asc as text** — the third key guarantees a total order, which is the precondition for byte-identical reruns.
    - Implement `export(self, ranked, predictions_dir, reports_dir) -> tuple[Path, Path]` writing `outputs/predictions/prioritized_pavement.csv` with the design's 21 columns including `rank`, `top_contributing_factors` as `"label:+0.42; label:-0.31; ..."`, `attribution_method`, `functional_system`, `iri_extreme_flag`, `iri_date_is_fallback`, `prediction_run_timestamp_utc`, and `asset_class`; and `outputs/reports/pavement_prioritization_summary.json` with per-tier counts and the applied weights.
    - **Import `src/prioritization.py::_min_max_normalize` unchanged.** Duplicate the scorer structure rather than sharing it: the bridge formula has a survival-hazard term and a geographic-cluster term that pavement has no input for.
    - Add `main()` as `python -m src.pavement.prioritization`.
    - _Requirements: 5.1, 5.2, 5.3, 5.4, 5.9_
    - Done when: every risk score is within `[0, 100]`, tier counts sum to the scored observation count, and two runs over identical inputs produce an identical identifier ordering.

  - [ ]* 7.4 Write property test for risk scoring, tiering, and ranking
    - **Property 15: Risk scoring, tiering, and ranking are bounded, monotone, and deterministic** — every score is finite and within `[0, 100]`; a higher score never receives a less severe tier; every tier is drawn from the configured vocabulary; per-tier counts sum to the scored count; and for any input permutation, including duplicate scores and duplicate AADT, the emitted ordering is identical with risk score non-increasing along it.
    - Target file: `tests/property/test_property_pavement_risk_score.py`
    - **Validates: Requirements 5.1, 5.2, 5.3, 5.9**

  - [ ]* 7.5 Write property test for top-k factor selection
    - **Property 16: Top-k contributing factors are the true top k by absolute magnitude** — the emitted list holds exactly `min(k, qualifying count)` entries, its absolute contributions are non-increasing, and no omitted qualifying factor has a larger absolute contribution than any included factor.
    - Target file: `tests/property/test_property_explain_labels.py`
    - **Validates: Requirements 5.5, 14.4**

  - [ ]* 7.6 Write property test for feature label substitution
    - **Property 17: Feature labels are substituted with no raw name surviving** — the emitted label is the mapped value when present and the space-separated rendering of the raw name otherwise, and no underscore-delimited raw feature name appears anywhere in a built prompt.
    - Target file: `tests/property/test_property_explain_labels.py`
    - **Validates: Requirements 5.7, 14.12**

  - [ ]* 7.7 Write unit tests for the Pavement_Prioritizer
    - Target file: `tests/unit/test_pavement_prioritization.py`. Assert the tier boundary values at exactly 80, 60, and 35, the tie-break with a duplicate score and a duplicate AADT, and that the summary counts sum to the scored row count.
    - _Requirements: 5.2, 5.3, 5.9_

- [x] 7C. Checkpoint — pavement models and prioritization complete
  - Run `python -m src.pavement.data_loader`, `feature_engine`, `models.regression`, `models.classification`, `predict`, `prioritization` in order. All six exit zero.
  - Verify the predictions look sane before building the downstream consumers: regression MAE is below the 6.99 persistence baseline, PR-AUC is above the 0.0337 prevalence line, `prioritized_pavement.csv` tier counts sum to the scored row count, and no `predicted_next_iri` is negative.
  - Ensure all tests pass, ask the user if questions arise.

- [x] 8. C8 Bridge validation-prediction emitter — close OQ-2

  - [x] 8.1 Create the uniform validation-prediction emitter for bridges
    - Create `src/models/validation_predictions.py`. Implement `emit_validation_predictions(asset_class: str) -> tuple[Path, Path]`.
    - Reproduce the held-out partition with `GroupShuffleSplit(test_size=0.3, random_state=42)` — identical to training and to the existing `src/dashboard/data_loader.py::load_validation_predictions` — score it with the saved artifacts, and write `outputs/artifacts/validation_predictions_bridge.parquet` in the same 16-column schema task 6.2 defines, with `disagg_subtype = is_culvert` and `disagg_functional_class = bridge_functional_class`.
    - This lifts the split-and-score logic already living inside the dashboard loader into a pipeline stage and adds the quantile intervals that function omits, which Interval_Coverage needs. **Additive only — do not modify the bridge training or prediction modules.**
    - _Requirements: 26.7_
    - Done when: `validation_predictions_bridge.parquet` exists with `pi_lower <= pi_upper` on every row and a row count matching `split_manifest_bridge.json`.

  - [x] 8.2 Write the bridge classification metrics file
    - In `src/models/validation_predictions.py`, recompute the bridge classification metrics once on the held-out partition and write `outputs/reports/bridge_classification_metrics.json` in the **same schema as `pavement_classification_metrics.json`** for the `deteriorated_next_inspection` label.
    - This closes OQ-2: `outputs/reports/training_report.json` records `auc_roc`, `auc_pr`, `f1`, `prevalence`, `threshold`, and `confusion_matrix` as `null` with the note "Metrics unavailable", so R26.8 has nothing to read until this file exists. `ModelValidator` then reads it rather than recomputing, preserving R26.8's single-source-of-truth intent.
    - Add `main()` as `python -m src.models.validation_predictions --asset bridge`.
    - _Requirements: 26.8_
    - Done when: `bridge_classification_metrics.json` exists with non-null AUC-ROC, PR-AUC, F1, threshold, prevalence, and confusion matrix.

  - [ ]* 8.3 Write unit tests for the emitter
    - Target file: `tests/unit/test_validation_predictions.py`. Assert the emitted parquet schema matches the pavement emitter's column set exactly, and that the reproduced partition is identical to the one the training split produced for the same seed.
    - _Requirements: 26.7, 26.8_

- [x] 9. C8 Model_Validator — the accuracy evidence

  - [x] 9.1 Add the validation config block and the validator scaffold
    - Modify `configs/prioritization.yaml` **additively** to add a `validation:` block with `mape_floor: {bridge: 3.0, pavement: 50.0}` and `iri_tolerance: 10.0`.
    - Create `src/models/validation_metrics.py`. Declare `VALIDATION_PREDICTIONS` and `METRICS_REPORT` path maps per asset class, `TOLERANCE = {"bridge": 1.0}` (NBI rating points, fixed by R26.6, with pavement reading `validation.iri_tolerance`), and `LOW_CONFIDENCE_MIN_ROWS = 30`.
    - Implement `@dataclass MetricValue(name, value: float | None, unit: str | None, evaluation_rows: int, available: bool = True, unavailable_reason: str | None = None, low_confidence: bool = False, plain_language: str | None = None)` and `ModelValidator.__init__(self, asset_class: str, config_path: str)`.
    - This module is asset-class-agnostic by construction: it reads one uniform artifact per asset class and **imports no pavement or bridge module**. Reuse `src/models/evaluation.py::{RegressionEvaluator, ClassificationEvaluator}` for the primitives they already implement.
    - _Requirements: 26.13, 26.16_
    - Done when: `ModelValidator("pavement", ...)` resolves `mape_floor` 50.0 and `iri_tolerance` 10.0, and the bridge keys in `configs/prioritization.yaml` are unchanged.

  - [x] 9.2 Implement the regression metrics
    - In `src/models/validation_metrics.py`, implement `r_squared(y_true, y_pred) -> MetricValue` reporting both the decimal and the percent of variance explained to 1 dp; `adjusted_r_squared(r2, n, p) -> MetricValue`; `read_rmse_mae() -> dict[str, MetricValue]` that **reads and never recomputes** — pavement from `outputs/reports/pavement_regression_metrics.json`, bridge from `outputs/reports/training_report.json` at `regression_lgb.metrics` (measured today: rmse 0.6195, mae 0.4059, r2 0.6023); `mape(y_true, y_pred, floor) -> MetricValue` excluding true values below the floor and reporting the floor, the excluded count, and the included count; `within_tolerance_pct(y_true, y_pred, tol) -> MetricValue`; and `interval_coverage(y_true, lower, upper, nominal) -> MetricValue` reporting empirical percent, nominal percent, and the signed difference so a nominal 90% interval covering 62% of actuals is visible as a finding.
    - _Requirements: 26.1, 26.2, 26.3, 26.4, 26.5, 26.6, 26.7_
    - Done when: every regression metric returns a `MetricValue` carrying its evaluation row count, and MAPE reports floor, excluded, and included counts that sum correctly.

  - [x] 9.3 Implement the classification metrics
    - In `src/models/validation_metrics.py`, implement `read_classification_headline() -> dict[str, MetricValue]` reading AUC-ROC, PR-AUC, and F1 from `pavement_classification_metrics.json` and `bridge_classification_metrics.json` (the file task 8.2 creates); `threshold_metrics(y_true, y_prob, threshold)` returning balanced accuracy, precision, recall, and specificity with the threshold recorded; `brier_score(y_true, y_prob)`; `confusion_matrix(y_true, y_prob, threshold) -> ConfusionMatrix` with counts plus row-normalized percentages to 1 dp; and `baseline_lift(model_value, baseline_value, baseline_name, metric_name) -> BaselineLift` for both the Majority_Class_Baseline and the Persistence_Baseline, reporting the model value, each baseline value, and each lift percent.
    - _Requirements: 26.8, 26.9, 26.10, 26.11, 26.12_
    - Done when: confusion matrix cells sum to the evaluation row count, each row's percentages sum to 100.0 within 0.1, and a zero baseline is reported unavailable rather than dividing.

  - [x] 9.4 Implement disaggregation, plain-language interpretation, and the report writer
    - In `src/models/validation_metrics.py`, implement `disaggregate(self, df, group_col) -> list[GroupMetrics]` — bridge groups `county`, `bridge_functional_class`, `is_culvert`; pavement groups `functional_system` and `surface_type`, with pavement `county` recorded unavailable and `Metric_Unavailable_Reason: "no county field present in HPMS pavement source"` per OQ-5 — applying the low-confidence label below 30 evaluation rows.
    - Implement `plain_language(self, metric, value) -> str` producing one sentence with no statistical vocabulary for R_Squared, Within_Tolerance_Percentage, and Interval_Coverage.
    - Implement `validate(self) -> MetricsReport` writing `outputs/reports/model_validation_{bridge,pavement}.json` in the design's exact schema, including the `unavailable_metrics` list, and `main()` as `python -m src.models.validation_metrics --asset {bridge|pavement}`.
    - _Requirements: 26.14, 26.15, 26.16, 26.17, 26.18_
    - Done when: both Metrics_Report files exist, every available metric carries a positive evaluation row count and a plain-language sentence where required, and the pavement county group is present and marked unavailable with its reason.

  - [ ]* 9.5 Write property test for regression metric identities
    - **Property 23: Regression metric identities hold and degenerate cases are marked unavailable** — R_Squared equals `1 - SSres/SStot`; Adjusted_R_Squared matches its closed form; MAPE excluded and included counts sum to the row count with no contribution below the floor; Within_Tolerance_Percentage equals the mean tolerance indicator and is non-decreasing in the tolerance; and fewer than 2 distinct true values, or every true value below the floor, marks the metric unavailable with a non-empty reason and no numeric value.
    - Target file: `tests/property/test_property_validation_metrics.py`
    - **Validates: Requirements 26.1, 26.2, 26.4, 26.5, 26.6, 26.16**

  - [ ]* 9.6 Write property test for classification metric identities and interval coverage
    - **Property 24: Classification metric identities hold and interval coverage counts boundaries as covered** — confusion cells sum to the row count, recall and specificity match their definitions, balanced accuracy is their mean, each row's percentages sum to 100.0 within 0.1, the Brier score equals the mean squared probability error, the selected threshold's F1 is at least every swept candidate's, lift matches its closed form with a zero baseline reported unavailable, and empirical coverage counts boundary equality as covered with the signed difference equal to empirical minus nominal.
    - Target file: `tests/property/test_property_validation_metrics.py`
    - **Validates: Requirements 4.5, 26.7, 26.9, 26.10, 26.11, 26.12**

  - [ ]* 9.7 Write property test for metric provenance and group partitioning
    - **Property 25: Every reported metric carries provenance, and every group partitions the data** — every available metric carries a positive integer evaluation row count, per-group row counts sum to the total, a group is labeled low-confidence iff its row count is below 30, and every plain-language interpretation is non-empty, states its numeric value, and contains no term from the statistical-jargon exclusion list.
    - Target file: `tests/property/test_property_validation_metrics.py`
    - **Validates: Requirements 26.13, 26.15, 26.17, 4.11, 18.7**

  - [ ]* 9.8 Write property test for prevalence and imbalance arithmetic
    - **Property 26: Class-imbalance and prevalence arithmetic is exact** — reported positive and negative counts sum to the vector length, prevalence equals positive over length, `scale_pos_weight` equals negative over positive, and a single-class vector applies the treatment without a division error while marking the affected metrics unavailable.
    - Target file: `tests/property/test_property_validation_metrics.py`
    - **Validates: Requirements 4.4, 4.6, 26.16**

  - [ ]* 9.9 Write unit tests for the Model_Validator
    - Target file: `tests/unit/test_validation_metrics.py`. Assert each metric formula against hand-computed fixtures and exercise every `Metric_Unavailable_Reason` branch: all truths below the MAPE floor, fewer than 2 distinct truths, no interval present, and a single outcome class.
    - _Requirements: 26.1, 26.4, 26.7, 26.16_

- [x] 10. C9 Submission_Builder — the identifier-keyed challenge outputs

  - [x] 10.1 Define the submission specs and the assembly path
    - Create `src/submission/__init__.py` and `src/submission/build.py`.
    - Implement `@dataclass(frozen=True) SubmissionSpec(asset_class, identifier_column, evaluation_file, output_file, columns, domains, source_column_map)`.
    - Declare `PAVEMENT_SPEC` keyed on `pavement_observation_id` from `pavement_track/pavement_test_observations.csv` to `outputs/submission/pavement_predictions.csv` with columns `("pavement_observation_id", "predicted_next_iri", "prob_iri_increase_ge_10")` and domains `predicted_next_iri: (0.0, inf)`, `prob_iri_increase_ge_10: (0.0, 1.0)`.
    - Declare `BRIDGE_SPEC` keyed on `inspection_observation_id` from `bridge_track/bridge_test_observations.csv` to `outputs/submission/bridge_predictions.csv` with columns `("inspection_observation_id", "predicted_next_lowest_applicable_rating", "prob_deteriorated_next_inspection")`, domains `(0.0, 9.0)` and `(0.0, 1.0)`, and **`source_column_map` performing the renames on write: `predicted_next_rating` → `predicted_next_lowest_applicable_rating` and `deterioration_probability` → `prob_deteriorated_next_inspection`. Leave `outputs/predictions/bridge_predictions.csv` untouched.**
    - Declare `FALLBACK` as the documented deterministic fallback: pavement `predicted_next_iri = current_iri` (persistence) and `prob_iri_increase_ge_10 = 0.0337` (measured prevalence); bridge persistence rating and training prevalence.
    - Implement `read_required_identifiers(self) -> pd.Series` at `dtype="string"` with **no numeric coercion anywhere in this class**, `assemble(self, predictions) -> tuple[pd.DataFrame, int]` left-joining required identifiers to predictions and returning `(frame, fallback_row_count)` with `is_fallback` set on unresolvable identifiers that stay present, and `clamp_domains(self, df) -> pd.DataFrame`.
    - _Requirements: 7.1, 7.2, 7.3, 7.7, 7.8, 7.9_
    - Done when: `assemble` on the real pavement test file returns exactly 45,126 rows, and the identifier column dtype is `string` with leading zeros intact.

  - [x] 10.2 Implement verification, deterministic writing, and the CLI
    - In `src/submission/build.py`, implement `verify(self, df) -> SubmissionVerification` asserting the row count equals the identifier count, the identifier set equals the evaluation file's set, and there are no duplicates; `write(self, df) -> Path` sorting by identifier ascending as text with `float_format="%.6f"`, `index=False`, `lineterminator="\n"`, and no timestamp column inside the file; and `build(self, predictions) -> SubmissionVerification` raising `SystemExit(1)` with per-class counts and up to 20 example identifiers per discrepancy class.
    - Implement `build_all(reports_dir: str = "outputs/reports") -> Path` running both specs and writing `outputs/reports/submission_verification.json` in the design's exact schema — per output the expected identifier count, written row count, missing count, unexpected count, duplicate count, fallback row count, and the three example lists — plus `verification_passed`.
    - Add the CLI `python -m src.submission.build`.
    - _Requirements: 7.4, 7.5, 7.6, 7.10_
    - Done when: `python -m src.submission.build` exits 0, `pavement_predictions.csv` holds exactly 45,126 rows, `submission_verification.json` reports zero discrepancies for both outputs, and two consecutive runs produce byte-identical files.

  - [x] 10.3 Write property test for identifier coverage
    - **Property 12: Identifier coverage is exact at every stage** — for any set of required identifiers and any subset for which features resolve, the output contains each required identifier exactly once and no other identifier, unresolvable identifiers remain present carrying a documented fallback, and the reported fallback row count equals the number of unresolvable identifiers.
    - Target file: `tests/property/test_property_submission.py`
    - **Validates: Requirements 3.6, 7.1, 7.3, 7.4, 7.9**
    - **Not optional.** This property guards Requirement 7, the one requirement whose omission makes the submission incomplete rather than merely weaker.

  - [x] 10.4 Write property test for identifier text fidelity
    - **Property 13: Identifier text survives the round trip** — for any identifier string, including leading zeros and long purely numeric strings, reading the evaluation file, building the submission, and reading it back yields byte-identical identifier text.
    - Target file: `tests/property/test_property_submission.py`
    - **Validates: Requirements 7.8**
    - **Not optional.** Same reason as 10.3: a silent dtype coercion here corrupts the deliverable without failing anything else.

  - [ ]* 10.5 Write property test for byte-identical reruns
    - **Property 14: Submission output is byte-identical across runs** — two runs over identical artifacts and configuration produce byte-identical files, including after the input row order is permuted and across the configured random seeds recorded for the run.
    - Target file: `tests/property/test_property_submission.py`
    - **Validates: Requirements 7.10, 9.3**

  - [ ]* 10.6 Write unit tests for the Submission_Builder against the real files
    - Target file: `tests/unit/test_submission_build.py`. Assert on the **real evaluation files** that every one of the 45,126 `pavement_observation_id` values and every `inspection_observation_id` appears exactly once in the corresponding output, and that every emitted value falls inside its declared domain.
    - _Requirements: 7.1, 7.3, 7.7, 24.3_

- [x] 10C. Checkpoint — submission outputs verified. This is the submittable milestone.
  - `outputs/submission/pavement_predictions.csv` holds exactly 45,126 rows with 3 columns. `outputs/submission/bridge_predictions.csv` holds one row per `inspection_observation_id` with the renamed columns.
  - `outputs/reports/submission_verification.json` reports 0 missing, 0 unexpected, and 0 duplicate identifiers for both outputs.
  - Re-run `python -m src.submission.build` and confirm both files are byte-identical to the previous run.
  - Ensure all tests pass, ask the user if questions arise.

- [x] 11. C15 Dashboard pavement coverage — one dashboard, both asset classes

  - [x] 11.1 Create the artifact I/O chokepoint
    - Create `src/dashboard/artifact_io.py` per D10. Declare `PROJECT_ROOT = Path(__file__).resolve().parents[2]` (matching today's `data_loader.py`), `PREFIXES = ("artifacts", "predictions", "submission", "reports")`, `S3_READ_TIMEOUT_S = 10`, `S3_MAX_ATTEMPTS = 3`.
    - Implement `artifact_exists(prefix, name) -> bool`, `read_csv_artifact(prefix, name, **kw) -> pd.DataFrame`, `read_parquet_artifact(prefix, name) -> pd.DataFrame`, `read_json_artifact(prefix, name) -> dict`, and `missing_artifact_message(prefix, name) -> str` producing the single message shape `"outputs/<prefix>/<name> not found. Produce it with: make <target>"`.
    - When `S3_BUCKET` is non-empty every read goes to `s3://$S3_BUCKET/<prefix>/<name>`; otherwise to `PROJECT_ROOT/outputs/<prefix>/<name>`, preserving today's local behavior bit for bit. On S3 failure or a read exceeding 10 seconds: 2 more attempts, then an error message naming the prefix and file, then an empty DataFrame — never a terminated process.
    - **This is the only module that touches `Path` or `boto3` for artifact reads.**
    - _Requirements: 8.9, 22.11, 22.12_
    - Done when: with `S3_BUCKET` unset every read resolves to the local path and the existing dashboard behaves identically; with it set reads resolve to the bucket prefix; and an absent artifact yields the named message rather than an exception.

  - [x] 11.2 Route the existing bridge data loader through `artifact_io`
    - Modify `src/dashboard/data_loader.py` **additively**: replace its direct path construction with `artifact_io` calls. Do not change any function signature, any `@st.cache_data` decoration, or any returned frame shape.
    - _Requirements: 8.8, 22.11_
    - Done when: every existing bridge page renders unchanged with `S3_BUCKET` unset, and no `Path` or `boto3` reference for artifact reads remains in `data_loader.py`.

  - [x] 11.3 Create the pavement dashboard loader
    - Create `src/dashboard/pavement_loader.py` mirroring `data_loader.py`'s `@st.cache_data` style. Implement `load_pavement_predictions()`, `load_prioritized_pavement()`, `load_pavement_features()`, `load_pavement_history(segment_id: str)` returning IRI history for one segment across ascending `measurement_sequence`, `load_pavement_schema()` reading `pavement_dashboard_schema.json`, `load_pavement_column_manifest()` returning KEEP/DROP plus role, and `load_metrics_report(asset_class: str)`.
    - The displayed field set derives from the schema plus the diagnostics manifest, never from an independently maintained list. Every function calls `artifact_io`.
    - _Requirements: 8.2, 8.3_
    - Done when: all seven loaders return populated objects against the task 7 outputs, and the schema groupings `identifiers`, `current_condition`, `asset_context`, `prediction_fields`, `data_quality` are read from the file.

  - [x] 11.4 Create the Pavement Explorer page
    - Create `src/dashboard/pages/pavement_explorer.py` with `render() -> None`, starting from `bridge_explorer.py` as the known-good template (D7).
    - Provide a `challenge_segment_id` selector; the IRI history of the selected segment across ascending `measurement_sequence`; the predicted `next_iri` with its interval bounds; the predicted deterioration probability; and the ranked top contributing factors. Group fields per the Pavement_Schema groupings. Show a data-quality panel with `iri_extreme_flag`, `iri_date_is_fallback`, and which requested distress measures are missing. Show every predicted value with its interval or probability plus a one-sentence plain-language confidence statement. Display a text label adjacent to any color conveying an IRI_Class or a priority tier.
    - Reuse `src/dashboard/components/*` unchanged.
    - _Requirements: 8.1, 8.2, 8.3, 8.5, 8.6, 8.7, 8.9_
    - Done when: selecting a segment renders history, prediction, interval, probability, factors, and the data-quality panel; and with `prioritized_pavement.csv` absent the page shows the named message while every other view renders without an error state.

  - [x] 11.5 Create the Pavement Priority page
    - Create `src/dashboard/pages/pavement_priority.py` with `render() -> None`, mirroring `priority_dashboard.py`.
    - Display the ranked segment list from `outputs/predictions/prioritized_pavement.csv` with filters for priority tier, IRI_Class, and `functional_system`, with a text label adjacent to any tier color.
    - _Requirements: 8.4, 8.5, 8.9_
    - Done when: all three filters narrow the list correctly, rank order is preserved under filtering, and an empty selection renders a message rather than an error.

  - [x] 11.6 Register the two pavement pages in the app navigation
    - Modify `src/dashboard/app.py` **additively** to append `Pavement Explorer` → `pavement_explorer` and `Pavement Priority` → `pavement_priority`, taking the P0 registry to **9 pages**.
    - Retain the existing seven pages, their labels, their order, their data displays and controls, and the existing `st.session_state["navigate_to"]` mechanism and sidebar radio behavior exactly.
    - _Requirements: 8.8_
    - Done when: the sidebar lists 9 pages with the original seven first in their original order, and every existing bridge page renders unchanged.

  - [ ]* 11.7 Write property test for artifact read resolution and degradation
    - **Property 28: Artifact reads resolve to one location and degrade without raising** — every read resolves to the bucket prefix when `S3_BUCKET` is non-empty and to the local path otherwise, never a mixture; the attempt count is `min(failures + 1, 3)`; on exhaustion an empty dataset is returned with a message naming the prefix and file and no exception reaching the caller; and an absent artifact's message names both the file path and the command that produces it.
    - Target file: `tests/property/test_property_artifact_io.py`
    - **Validates: Requirements 8.9, 10.7, 22.11, 22.12, 27.12**

  - [ ]* 11.8 Write unit tests for the page registry
    - Target file: `tests/unit/test_dashboard_registry.py`. Assert the existing seven pages are retained in order, that the registry holds 9 pages at P0, and that both pavement modules are importable and expose `render()`.
    - _Requirements: 8.8_

- [x] 12. C10 Pipeline_Command and repository organization

  - [x] 12.1 Implement the pipeline orchestrator
    - Create `configs/pipeline.yaml` holding the per-stage random seeds. Create `src/pipeline.py`.
    - Implement `@dataclass Stage(name, command: list[str], outputs: list[str], asset_class: str | None)` and the 15-entry `STAGES` list in the design's exact order: `bridge_clean`, `bridge_features`, `bridge_train`, `bridge_classify`, `bridge_predict`, `bridge_prioritize`, `pavement_load`, `pavement_features`, `pavement_train`, `pavement_classify`, `pavement_predict`, `pavement_prioritize`, `validate_bridge`, `validate_pavement`, `submission`.
    - Implement `run_pipeline(stages=STAGES, seeds_config="configs/pipeline.yaml") -> int` running sequentially, naming the failing stage and returning non-zero on any non-zero stage status, and `write_pipeline_run(stage_results, seeds) -> Path` writing `outputs/reports/pipeline_run.json` with each stage name, UTC start and end timestamps, exit status, files written, and the two Metrics_Report paths.
    - This is a new orchestrator **wrapping** the existing Makefile targets, not replacing them. `make all` keeps working.
    - _Requirements: 9.1, 9.2, 9.3, 9.4, 26.18_
    - Done when: `python -m src.pipeline` exits 0 from a clean checkout with dependencies installed, `pipeline_run.json` records all 15 stages with the seeds used, and an injected stage failure exits non-zero naming that stage.

  - [x] 12.2 Add the Makefile targets
    - Modify the root `Makefile` **additively**, leaving every existing target untouched. Add `pipeline`, `pavement-load`, `pavement-features`, `pavement-train`, `pavement-predict`, `pavement-prioritize`, `validate`, and `submission` with the command bodies the design specifies.
    - _Requirements: 9.1_
    - Done when: `make pipeline` and `make submission` both run and propagate a non-zero exit status on failure.

  - [x] 12.3 Pin the dependency set and add the locked setup target
    - Create `requirements.lock.txt` with exact `==` pins generated from the working `.venv`, targeting Python 3.10 to match `requires-python`, `ruff target-version`, `mypy python_version`, the `Dockerfile` base image, and CI. Add the `setup-locked` target to the `Makefile`.
    - Keep `pyproject.toml`'s ranges as they are per D12 — converting them to `==` would break editable installs on any other interpreter for no gain.
    - _Requirements: 9.7_
    - Done when: `make setup-locked` creates a working environment from the pinned versions in one command.

  - [x] 12.4 Write the README sections Requirement 9 demands
    - Modify `README.md` to state the project purpose in plain language, the environment setup steps, the Pipeline_Command, the Dashboard launch command, the directory each output category is written to, and the repository layout naming every top-level directory and what it contains. Document the command that produces both Submission_Outputs and the directory they land in.
    - State that `NotebookAPavement.ipynb` is exploratory reference material containing machine-specific absolute paths and that the reproducible pipeline runs from `src/`.
    - Record the R9.10 module resolution table: `model_validation.py` → **registered** at P1 (task 13); `network_overview.py` → **retained, superseded** by the Executive_Summary_View, which covers both asset classes where that page covers bridges only; `narrative.py` → **retained, superseded** by `docs/demo_walkthrough.md` plus the Executive_Summary_View, with the note that it predates and is unrelated to `src/bedrock/narrative.py` so a reviewer does not conflate them. For each superseded module state the module name, the superseding requirement, and the module carrying its behavior now.
    - _Requirements: 7.11, 9.5, 9.6, 9.9, 9.10, 9.11_
    - Done when: a reader can determine the status of every module under `src/dashboard/pages/`, and the submission command and output directory are both stated.

  - [x] 12.5 Add the container build-context exclusions
    - Create a root `.dockerignore` excluding `.venv/`, `.git/`, `outputs/`, `htmlcov/`, `.pytest_cache/`, `.ruff_cache/`, `.hypothesis/`, `.coverage`, `infra/node_modules/`, `infra/cdk.out/`, `notebooks/`, `*.ipynb`, and the one measured data file above 10 MB, `pavement_track/hpms_pavement_history_2021_2024.csv` (14 MB). `pavement_track/pavement_test_observations.csv` at 3.6 MB and `bridge_track/` under 1 MB stay in the image.
    - _Requirements: 20.12_
    - Done when: `.dockerignore` exists with all 13 entries and no data file above 10 MB reaches the build context.

  - [ ]* 12.6 Write the integration test for the full pipeline
    - Target file: `tests/integration/test_pipeline_both_assets.py`. Run the pipeline once on a reduced fixture and assert a zero exit, all 15 stages recorded in `pipeline_run.json`, and both Metrics_Report paths present.
    - _Requirements: 9.1, 9.4, 26.18_

- [x] 12C. Checkpoint — P0 complete, full pipeline runs
  - `make pipeline` exits zero from a clean checkout. `outputs/reports/pipeline_run.json` records all 15 stages with their seeds, timestamps, and written files.
  - Both submission files, both Metrics_Reports, `prioritized_pavement.csv`, and both split manifests are present. The dashboard launches with 9 registered pages and every view renders.
  - At this point the submission is complete against every challenge deliverable. Nothing below is required for it.
  - Ensure all tests pass, ask the user if questions arise.

---

## P1 — rubric value, present but not yet decomposed

These follow Build Sequence steps 13–21. They are deliberately coarse: one task per step, naming components and requirements without the P0 level of decomposition. Decompose a task here only when starting it.

- [~] 13. Model validation dashboard view (Build Sequence step 13)
  - Register the existing `src/dashboard/pages/model_validation.py` (490 lines, currently unregistered) and extend it to read both Metrics_Reports and add the pavement panel. Registry goes to 10 pages.
  - Add the `render_chart(fig, *, x_title, y_title, caption, record_count)` wrapper and `CB_SAFE_PALETTE` (Okabe-Ito) to `src/dashboard/components/charts.py`, extending it additively so no chart in the codebase can omit an axis title, a caption, or a record count.
  - Panels per asset class for regression and classification; predicted-versus-actual scatter with a reference diagonal; residual distribution; ROC and precision-recall curves with their baseline reference lines; calibration plot; Baseline_Lift_Percentage over the Persistence_Baseline; the Model_Validator's plain-language interpretations adjacent to R_Squared, Within_Tolerance_Percentage, and Interval_Coverage; unavailable metrics shown with their Metric_Unavailable_Reason.
  - See OQ-4 on R27.1's "seven to eight" page arithmetic — the actual registry is 9 at P0 and 12 at P0+P1.
  - _Requirements: 27.1–27.13, 12.4, 12.5, 12.6, 12.7, 12.8_

- [~] 14. Executive summary landing view (Build Sequence step 14)
  - Create `src/dashboard/pages/executive_summary.py`. At most 150 words of plain language; per-tier counts for both asset classes plus the combined count; the single most actionable finding as one sentence; the run timestamp, model identifiers, and per-class scored counts; the prioritization-not-safety statement; the source file named for every displayed number; graceful handling of an absent input file.
  - Compare tier counts, never raw scores — the two scales are 100× apart per D11.
  - _Requirements: 10.1–10.7_

- [~] 15. Bedrock narrative components (Build Sequence step 15)
  - C11 `src/bedrock/client.py` — the attempt ladder Primary → Inference_Profile → Fallback, retry with exponential backoff plus jitter, 20s read and 5s connect timeouts, the 90s total ceiling, never raising to the caller.
  - C12 `src/bedrock/narrative.py`, `validator.py`, `cache.py`, `config.py` — the six-value status vocabulary, the three-value source vocabulary, prompt construction with asset-class-specific instructions, the Forbidden_Claim scan with inflections and negation handling, the two-tier SHA-256 canonical cache, and the deterministic Fallback_Narrative.
  - `configs/bedrock.yaml` with every R22.1 key and the Permitted_Model_Set recorded adjacent to the Primary_Model; `configs/feature_labels.yaml`; `src/dashboard/components/narrative_panel.py`; Narrative_Panel integration on the Bridge Explorer, Pavement Explorer, and Model Confidence pages; the Network_Briefing.
  - Can start as soon as `prioritized_pavement.csv` exists — it depends on task 14 only for placement, not for function.
  - _Requirements: 13.1–13.11, 14.1–14.13, 15.1–15.11, 16.1–16.14, 17.1–17.11, 22.1, 22.3, 22.4, 22.5, 25.1, 25.2, 25.3_

- [~] 16. Responsible AI documentation (Build Sequence step 16)
  - `docs/limitations.md`, `docs/tools_and_resources.md`, `docs/assumptions.md`, and the About_Methodology_Page: the no-safety-determination statement, narrative limitations, the per-asset human-review conditions with their config keys and numeric values, the measured pavement missing-value fractions, the disaggregated-metrics statement, the leakage-prevention approach, the AI-tool disclosure, the foundation-model scope disclosure, and the Numeric_Precedence rule.
  - Record the D2 consequence honestly: cross-sectional features carry the pavement model because 93.7% of labeled rows are first-measurement. Do not claim a longitudinal model.
  - Record the D13 reading of the diagnostics DROP rows in `docs/assumptions.md` (OQ-3).
  - _Requirements: 18.1–18.11, 29.1–29.8, 2.9_

- [~] 17. Cross-asset network comparison (Build Sequence step 17)
  - Create `src/dashboard/pages/cross_asset.py`. Common percentile-rank normalization within each asset class with the method stated, the horizon stated as 12 months for pavement against 24 for bridges with the faster class named on a per-month basis, and the scale-inversion caveat.
  - Co-location uses **functional-class corridor** granularity with the NBI-to-HPMS crosswalk, not county or route — the pavement source has no county, route, latitude, or longitude column. This is a partial satisfaction of R11.3; state the county result as unavailable with its reason and report the 1,131 excluded bridge rows. See OQ-1.
  - _Requirements: 11.1–11.7 (11.3 partial)_

- [~] 18. Demo path and accessibility (Build Sequence step 18)
  - `docs/demo_walkthrough.md` with the ordered view sequence, the expected elapsed time within 10 minutes, the palette selection method, and the accuracy observation expected on the Model_Validation_View.
  - _Requirements: 12.1, 12.2, 12.3, 12.6, 27.13_

- [~] 19. Platform evolution and planner export (Build Sequence step 19)
  - `docs/platform_evolution.md` with the phased pathway, stakeholder groups, the two workflow consumption points, adoption barriers with mitigations, and the retraining and drift-monitoring cadence.
  - `src/dashboard/components/export.py` with the RFC 4180 export control on both prioritization views, restricted to the current filter selection with the applied filters recorded.
  - _Requirements: 19.1–19.8_

- [~] 20. Deployment (Build Sequence step 20)
  - C13 `src/deploy/preflight.py` with the 9 named checks and the outcome vocabulary, and `src/deploy/sync_artifacts.py`.
  - C14 `infra/` — CDK TypeScript with `aws-cdk` 2.1137.0, `aws-cdk-lib` 2.265.0, `constructs` 10.8.1 pinned exactly; the L1 `apprunner.CfnService` per D8; the ECR repository, the two least-privilege IAM roles, the artifact bucket in `create` or `reference` mode, and the 30-day log group.
  - `scripts/iac_deploy.sh` owning the build and push before `cdk deploy -c imageTag=<sha7>` per D9 — a documented deviation from R20.11's attribution, recorded in `docs/iac_deployment.md`.
  - `configs/deploy.yaml`, `.env.example`, `docs/iac_deployment.md`, and the `docs/deployment.md` / `docs/cloud_learnings.md` updates.
  - Every permission is runtime-discovered per OQ-6. Only an identity or region mismatch exits non-zero.
  - _Requirements: 20.1–20.17, 21.1–21.8, 22.2, 22.6–22.14, 23.1–23.11_

- [~] 21. Tests for the P1 surface, plus the remaining correctness properties (Build Sequence step 21)
  - Property tests for the four properties covering the Bedrock and configuration components, each in its own file per the design's property test map, at `@settings(max_examples=100)`:
    - **Property 19: Forbidden claims are detected under every configured variation, and only on whole words** — `tests/property/test_property_output_validator.py`. **Validates: Requirements 15.2, 15.3, 15.4**
    - **Property 20: The Fallback_Narrative is always safe, always complete, and always identical** — `tests/property/test_property_fallback_narrative.py`. **Validates: Requirements 16.10, 16.11, 16.12, 24.7**
    - **Property 21: Every degradation path yields a fallback-sourced result and the session latch holds** — `tests/property/test_property_narrative_degradation.py`. **Validates: Requirements 13.6, 13.10, 13.11, 14.11, 15.5, 15.7, 16.7, 16.8, 16.9, 25.2**
    - **Property 22: Cache keys are canonical, and a cached context invokes Bedrock exactly once** — `tests/property/test_property_narrative_cache.py`. **Validates: Requirements 16.1, 16.2, 16.3, 16.5, 24.8, 24.9**
    - **Property 27: Configuration resolution follows precedence and invalid values stay invalid** — `tests/property/test_property_config_resolution.py`. **Validates: Requirements 22.3, 22.4, 22.5, 14.10**
  - The shared `prediction_contexts()` generator in `tests/property/strategies.py`, with `identifier_strings()` generating leading zeros and long numeric strings and `contributing_factors()` generating names that are substrings of forbidden phrases, so the properties are adversarial rather than cooperative.
  - Unit tests: `test_bedrock_client.py`, `test_narrative_generator.py` (one case per status value), `test_output_validator.py`, `test_chart_contract.py`, `test_docs_content.py`.
  - Infrastructure tests: `infra/test/synth-iam.test.ts` (the wildcard scan) and `infra/test/synth-resources.test.ts`.
  - Integration tests: `test_bedrock_live.py` (skips, never fails, without credentials) and `test_preflight_outcomes.py`.
  - CI: add the Node 20 job steps for `npm ci`, `cdk synth`, and `npm test`, with no AWS credentials configured for the job.
  - _Requirements: 24.1–24.14, 9.8, 15.2–15.7, 16.1–16.13, 22.3–22.5_

---

## P2 — designed, not built

- [~] 22. Token budget, monitoring, and SageMaker tuning — designed, not built
  - **Requirement 25** (per-session token budget enforcement, batch narrative generation with cancel, CloudWatch metric publication under the Metric_Namespace, the 5xx alarm) and **Requirement 28** (SageMaker Automatic Model Tuning) are fully specified in the design and are intentionally not implemented.
  - The hooks are already in place from P1: the `Metric_Namespace` grant is in the Instance_Role, the alarm sits in the stack behind a denial check, `configs/tuning.yaml` ships with `enabled: false`, and the `sagemaker_training_create` preflight check already runs and records `unavailable` on denial.
  - **The pipeline is complete without them.** Every model named in Requirements 3, 4, and 26 produces valid predictions with its configured default hyperparameters and no Tuning_Job, so dropping P2 in full costs no challenge deliverable. A missing CloudWatch alarm costs nothing with the judges.
  - _Requirements: 25.1–25.12, 28.1–28.12_

---

## Notes

- Tasks marked with `*` are optional and can be skipped under time pressure. **Tasks 10.3 and 10.4 are deliberately not marked optional**: Properties 12 and 13 guard Requirement 7, the one requirement whose omission makes the submission incomplete rather than merely weaker, and both failure modes they catch are silent.
- Every task cites its requirement numbers and references its design component by C-number so a reader can jump to the design section.
- Tasks 1–12 follow the design's Build Sequence steps 1–12 exactly. That order is a data-dependency order, not a preference.
- Checkpoints `7C`, `10C`, and `12C` are verification gates, not code. `10C` is the submittable milestone.
- P1 tasks 13–21 map one-to-one onto Build Sequence steps 13–21 and are intentionally left coarse. The dependency graph below covers P0 leaf sub-tasks only; P1 and P2 are unscheduled until P0 lands.
- Property tests use Hypothesis, already declared in `pyproject.toml` dev extras and already used across ten bridge property suites, at a minimum of 100 generated examples per test. Each correctness property is one test, tagged with a `# Feature: bedrock-dashboard-iac, Property N: ...` comment line.
- No new Python dependency is required by P0. No AWS account, Bedrock access, or container is required by P0.

## Task Dependency Graph

```json
{
  "waves": [
    { "id": 0,  "tasks": ["1.1"] },
    { "id": 1,  "tasks": ["1.2"] },
    { "id": 2,  "tasks": ["1.3", "1.5", "2.1"] },
    { "id": 3,  "tasks": ["1.4", "2.2"] },
    { "id": 4,  "tasks": ["2.3"] },
    { "id": 5,  "tasks": ["2.4"] },
    { "id": 6,  "tasks": ["2.5", "2.10", "3.1"] },
    { "id": 7,  "tasks": ["2.6", "3.2"] },
    { "id": 8,  "tasks": ["2.7", "3.3", "3.6", "4.1", "5.1", "8.1"] },
    { "id": 9,  "tasks": ["2.8", "3.4", "4.2", "5.2", "8.2"] },
    { "id": 10, "tasks": ["2.9", "3.5", "4.3", "5.3", "8.3"] },
    { "id": 11, "tasks": ["4.4", "5.4", "6.1"] },
    { "id": 12, "tasks": ["6.2"] },
    { "id": 13, "tasks": ["6.3", "7.1", "7.2", "10.1"] },
    { "id": 14, "tasks": ["6.4", "7.3", "10.2"] },
    { "id": 15, "tasks": ["7.4", "7.5", "7.7", "9.1", "10.3", "10.6"] },
    { "id": 16, "tasks": ["7.6", "9.2", "10.4"] },
    { "id": 17, "tasks": ["9.3", "10.5"] },
    { "id": 18, "tasks": ["9.4"] },
    { "id": 19, "tasks": ["9.5", "9.9", "11.1"] },
    { "id": 20, "tasks": ["9.6", "11.2", "11.3"] },
    { "id": 21, "tasks": ["9.7", "11.4", "11.5", "11.6"] },
    { "id": 22, "tasks": ["9.8", "11.7", "11.8", "12.1", "12.2", "12.4", "12.5"] },
    { "id": 23, "tasks": ["12.3"] },
    { "id": 24, "tasks": ["12.6"] }
  ]
}
```
