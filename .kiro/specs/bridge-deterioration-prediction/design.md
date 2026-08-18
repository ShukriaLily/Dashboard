# Design Document — Bridge Deterioration Prediction

## Overview

This design describes a predictive bridge inspection maintenance system that ingests Delaware NBI-style bridge inspection data, engineers longitudinal deterioration features, trains an ensemble of models (gradient-boosted trees, ordinal regression, survival analysis) for rating regression and deterioration classification, produces SHAP-based explanations, computes composite risk scores with scenario simulation for inspection prioritization, and serves results through an interactive Streamlit dashboard deployed on AWS.

The system goes beyond standard prediction by including:
- A **Maintenance Scenario Simulator** (what-if analysis for deferred inspections)
- **Geographic cluster analysis** (identifying groups of deteriorating bridges for area-level action)
- **Survival analysis** (time-to-condition-class-change modeling)
- **Multi-model ensemble** for robust predictions with uncertainty quantification

### Key Design Decisions

| Decision | Choice | Rationale |
|----------|--------|-----------|
| Modeling framework | LightGBM (primary) + XGBoost + Survival Forest (ensemble) | Diverse model types improve robustness; ensemble reduces variance |
| Creativity differentiator | Scenario Simulator + Geographic Cluster Analysis | Goes beyond point predictions to actionable inspection planning |
| Explainability | SHAP (TreeExplainer) + Partial Dependence | Exact Shapley values for tree models; PDP for non-technical audiences |
| Dashboard | Streamlit with what-if capabilities | Rapid prototyping; interactive scenario exploration |
| Cloud platform | AWS (SageMaker + S3 + App Runner) | Scalable training, artifact storage, hosted dashboard |
| Data format | Parquet for intermediate artifacts | Columnar, type-preserving, fast I/O; CSV only for final submission |
| Uncertainty | Quantile regression + conformal prediction | Calibrated prediction intervals with coverage guarantees |
| Rating handling | Ordinal-aware loss + post-processing clip to [0,9] | NBI ratings are discrete ordinal; predictions must respect valid range |
| Orchestration | Makefile + CLI pipeline | Reproducible, CI-friendly, single-command execution |

## Architecture

```mermaid
flowchart TD
    subgraph Data Layer
        A[bridge_inspection_history.csv] --> B[Data_Cleaner]
        A2[bridge_inventory.csv] --> B
        C[bridge_training_labels.csv] --> D[Label Joiner]
        E[bridge_test_observations.csv] --> F[Test Joiner]
    end

    subgraph Feature Layer
        B --> G[Feature_Engine]
        G --> G2[Geographic Feature Engine]
        G --> H[Engineered Features Parquet]
        G2 --> H
    end

    subgraph Model Layer
        H --> D
        D --> I[Train/Validation Split - by bridge]
        I --> J[LightGBM Regressor]
        I --> K[XGBoost Regressor]
        I --> L[Survival Forest]
        I --> M[LightGBM Classifier]
        I --> N[XGBoost Classifier]
        J --> O[Ensemble Combiner]
        K --> O
        L --> O
        M --> P[Classification Ensemble]
        N --> P
    end

    subgraph Prediction Layer
        H --> F
        F --> Q[Test Features]
        O --> R[Rating Predictions + Intervals]
        P --> S[Deterioration Probabilities]
        Q --> R
        Q --> S
    end

    subgraph Explanation Layer
        R --> T[Explainer - SHAP]
        S --> T
        T --> U[SHAP Values + Feature Importance]
    end

    subgraph Prioritization Layer
        R --> V[Risk Scorer]
        S --> V
        U --> V
        V --> W[Prioritized Bridges CSV]
        V --> X[Scenario Simulator]
    end

    subgraph Presentation Layer
        W --> Y[Streamlit Dashboard]
        U --> Y
        R --> Y
        S --> Y
        X --> Y
    end

    subgraph Cloud Layer - AWS
        Z[S3 - Data & Artifacts]
        AA[SageMaker - Training]
        AB[App Runner - Dashboard Hosting]
    end
```

### Data Flow Summary

1. **Ingestion**: Raw CSVs (inspection history + inventory) parsed and joined by Data_Cleaner
2. **Cleaning**: Missing values imputed, coded fields decoded, non-applicable ratings handled (culverts vs bridges)
3. **Feature Engineering**: Longitudinal features, rate-of-change in component ratings, age features, structural capacity, geographic cluster features
4. **Training**: Features joined with labels; train/validation split by bridge (no leakage); multiple model types trained
5. **Ensemble**: Model predictions combined via weighted average
6. **Prediction**: Test observations scored by ensemble; uncertainty intervals computed
7. **Explanation**: SHAP values computed for all predictions
8. **Prioritization**: Composite risk score computed; scenario simulator generates what-if projections
9. **Dashboard**: Interactive Streamlit app with scenario exploration

## Data Split Strategy

### How the Challenge Data Is Structured

The challenge organizers already split the data temporally:

| Dataset | Rows | What It Contains |
|---------|------|------------------|
| `bridge_inspection_history.csv` | 1,915 | All inspection observations available to us (2020–2025) across 890 bridges |
| `bridge_training_labels.csv` | 1,025 | The *known outcome* — what happened at the NEXT inspection for 1,025 of those observations |
| `bridge_test_observations.csv` | 875 | The observations we must predict the next outcome for |

### Key Insight: Temporal Split, Not Bridge Split

The split is **temporal within each bridge**, not a bridge-level split:

- A bridge like BR-001893 has 3 inspections (sequences 1, 2, 3)
- Inspection pairs (1→2) and (2→3) can be training labels (we know what happened next)
- The **final observation** (sequence 3) becomes a test observation (we don't know what happens next)

This means:
- **711 bridges appear in both training and test** — earlier inspections are training, the latest is test
- **164 bridges appear only in test** — we have their inspection history but no prior labels (truly unseen)
- All test observations are at `inspection_sequence = 1` (relabeled as the "current" latest observation)

### Our Internal Validation Split

Since the challenge already defines train vs test, we need a **validation set** carved from the training data to tune hyperparameters and estimate performance:

```
bridge_training_labels.csv (1,025 rows)
├── Training Set (~70%): ~718 rows — used to fit models
└── Validation Set (~30%): ~307 rows — used to evaluate before submitting

Split strategy: GroupKFold by challenge_bridge_id
- Ensures no bridge appears in both train and validation within a fold
- This prevents information leakage from the same bridge's earlier inspections
```

### Handling Unseen Bridges (164 test-only bridges)

These bridges have inspection history (features are available) but no training labels. Our models must generalize to them through:
- Features computed from their inspection history (rate-of-change, age, condition)
- Geographic cluster features (how similar nearby bridges behave)
- The model learns patterns from the 711 overlapping bridges and applies them here

### Leakage Prevention Rules

1. **No future inspections in features**: When computing features for observation at time t, only use data from time <= t
2. **Validation split by bridge group**: No bridge in both train and validation within a fold
3. **No test labels used during training**: The 875 test outcomes are withheld and unknown
4. **No external NBI data**: Cannot fetch newer NBI records that might reveal test outcomes (Challenge Rule #7)

### Visual Summary

```
Timeline per bridge:
─────────────────────────────────────────────────────────────►
  Insp 1        Insp 2        Insp 3        Insp 4 (future?)
  (2020)        (2022)        (2024)         (unknown)
     │              │              │               │
     ▼              ▼              ▼               ▼
  Features      Features      Features        We predict
  + Label       + Label       (TEST OBS)      this outcome
  (training)    (training)    
```

## Components and Interfaces

### Component 1: Data_Cleaner

**Module**: `src/data_cleaner.py`

**Interface**:
```python
class DataCleaner:
    def __init__(self, config: CleaningConfig):
        """Initialize with cleaning configuration parameters."""

    def load_raw_data(self, inspection_path: str, inventory_path: str,
                      labels_path: str, test_path: str) -> RawDataBundle:
        """Parse CSVs into typed DataFrames."""

    def join_inventory(self, inspections: pd.DataFrame, inventory: pd.DataFrame) -> pd.DataFrame:
        """Join inspection history with inventory on challenge_bridge_id."""

    def impute_missing(self, df: pd.DataFrame) -> tuple[pd.DataFrame, ImputationReport]:
        """Apply imputation strategy. Returns cleaned df and report."""

    def handle_culverts(self, df: pd.DataFrame) -> pd.DataFrame:
        """Identify culvert-type structures; handle non-applicable deck/super/sub ratings."""

    def decode_categoricals(self, df: pd.DataFrame) -> pd.DataFrame:
        """Map coded values to interpretable labels using data dictionary."""

    def validate_ratings(self, df: pd.DataFrame) -> pd.DataFrame:
        """Flag and handle ratings outside valid 0-9 range."""

    def generate_quality_report(self, df: pd.DataFrame) -> DataQualityReport:
        """Produce summary of missingness, join rates, and imputation decisions."""

    def clean(self, inspection_path: str, inventory_path: str,
              labels_path: str, test_path: str) -> CleanedDataBundle:
        """Full cleaning pipeline."""
```

**Key Data Structures**:
```python
@dataclass
class CleaningConfig:
    imputation_strategy: str = "median"  # "median", "forward_fill", "mode"
    handle_culverts: str = "separate"  # "separate", "unified"
    invalid_rating_strategy: str = "flag"  # "flag", "exclude", "impute"

@dataclass
class DataQualityReport:
    missingness_rates: dict[str, float]
    invalid_value_counts: dict[str, int]
    join_match_rate: float
    culvert_proportion: float
    imputation_decisions: dict[str, str]
    total_observations: int
    total_bridges: int
```

### Component 2: Feature_Engine

**Module**: `src/feature_engine.py`

**Interface**:
```python
class FeatureEngine:
    def __init__(self, config: FeatureConfig):
        """Initialize with feature engineering parameters."""

    def compute_rate_of_change(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute rating deltas between consecutive inspections per bridge."""

    def compute_age_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Bridge age, time since first inspection."""

    def compute_structural_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Operating/inventory rating ratios, structural evaluation encoding."""

    def compute_inspection_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Inspection sequence, frequency, time gaps."""

    def compute_interaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Condition x age, condition x traffic, age x structural_type interactions."""

    def compute_multi_component_indicator(self, df: pd.DataFrame) -> pd.DataFrame:
        """Combined deterioration trend across all applicable component ratings."""

    def compute_scour_risk(self, df: pd.DataFrame) -> pd.DataFrame:
        """Encode scour_critical as risk factor for bridges over waterways."""

    def engineer(self, df: pd.DataFrame) -> pd.DataFrame:
        """Full pipeline returning all engineered features."""
```

**Geographic Feature Engineering** (creativity differentiator):
```python
class GeographicFeatureEngine:
    def identify_clusters(self, df: pd.DataFrame) -> pd.DataFrame:
        """Cluster bridges by county + functional class into geographic groups."""

    def compute_cluster_stats(self, df: pd.DataFrame) -> pd.DataFrame:
        """Mean rating, deterioration rate, and condition distribution per cluster."""

    def flag_deterioration_clusters(self, df: pd.DataFrame, threshold: int = 3) -> pd.DataFrame:
        """Flag geographic areas where >= threshold bridges are deteriorating."""
```

### Component 3: Model Ensemble

**Module**: `src/models/ensemble.py`

**Sub-modules**:
- `src/models/regression.py` — LightGBM + XGBoost regressors
- `src/models/classification.py` — LightGBM + XGBoost classifiers
- `src/models/survival.py` — Random Survival Forest

**Interface**:
```python
class EnsembleRegressor:
    def __init__(self, models: list, weights: list[float] = None):
        """Initialize with list of trained models and optional weights."""

    def train_all(self, X_train, y_train, X_val, y_val) -> EnsembleReport:
        """Train all component models. Auto-compute weights from validation performance."""

    def predict(self, X: pd.DataFrame) -> pd.DataFrame:
        """Return weighted ensemble prediction with prediction intervals, clipped to [0,9]."""

class RatingRegressionModel:
    """LightGBM regressor for next_lowest_applicable_rating prediction."""
    def train(self, X_train, y_train, X_val, y_val) -> TrainingReport: ...
    def predict(self, X) -> pd.DataFrame: ...
    def predict_quantiles(self, X, quantiles=(0.1, 0.9)) -> pd.DataFrame: ...

class SurvivalModel:
    """Random Survival Forest: time-to-condition-class-change."""
    def train(self, X_train, y_time, y_event) -> SurvivalReport: ...
    def predict_hazard(self, X) -> pd.Series: ...
    def predict_time_to_class_change(self, X) -> pd.Series: ...

class DeteriorationClassifier:
    """LightGBM classifier for deteriorated_next_inspection."""
    def train(self, X_train, y_train, X_val, y_val) -> ClassificationReport: ...
    def predict_proba(self, X) -> pd.Series: ...
    def calibrate(self, X_val, y_val) -> None: ...
```

**Key Data Structures**:
```python
@dataclass
class TrainingReport:
    rmse: float
    mae: float
    r2: float
    feature_importances: dict[str, float]

@dataclass
class ClassificationReport:
    auc_roc: float
    auc_pr: float
    f1_score: float
    positive_class_prevalence: float
    decision_threshold: float
    threshold_justification: str

@dataclass
class SurvivalReport:
    concordance_index: float
    median_time_to_change: float
    feature_importances: dict[str, float]
```

### Component 4: Explainer

**Module**: `src/explainer.py`

```python
class ModelExplainer:
    def compute_global_importance(self) -> GlobalImportance: ...
    def explain_prediction(self, observation, model_type) -> LocalExplanation: ...
    def explain_batch(self, X, model_type) -> pd.DataFrame: ...
    def get_top_features(self, observation, model_type, k=5) -> list[FeatureContribution]: ...
    def generate_partial_dependence(self, X, features) -> dict[str, PDPData]: ...
    def flag_unexpected_importance(self) -> list[str]: ...
```

### Component 5: Scenario Simulator (Creativity Differentiator)

**Module**: `src/scenario_simulator.py`

**Validates**: Requirement 9

```python
class ScenarioSimulator:
    """What-if analysis for deferred inspection decisions."""

    def __init__(self, regression_model, classification_model, feature_engine):
        """Initialize with trained models and feature computation."""

    def simulate_deferred_inspection(self, bridge_id: str, cycles_deferred: int) -> SimulationResult:
        """Project rating trajectory if inspection/maintenance is delayed by N inspection cycles.
        
        Must satisfy monotonicity: more cycles deferred → equal or worse rating (Req 9.2).
        Supports 1-5 cycles where each cycle is ~24 months.
        """

    def simulate_treatment_effect(self, bridge_id: str, treatment_type: str) -> SimulationResult:
        """Estimate condition improvement from a hypothetical rehabilitation."""

    def compare_scenarios(self, bridge_id: str, scenarios: list[Scenario]) -> ComparisonResult:
        """Compare multiple inspection timing scenarios for a bridge."""

    def compute_network_impact(self, deferred_bridges: list[str], cycles: int) -> NetworkImpact:
        """Estimate network-level deterioration if a group of bridges is deferred (Req 9.6).
        
        Returns: total bridges affected, bridges reaching Poor, average rating decrease,
        and estimated additional cost.
        """
```

**Key Data Structures**:
```python
@dataclass
class SimulationResult:
    bridge_id: str
    baseline_rating_trajectory: list[float]  # Predicted rating over next N cycles
    scenario_rating_trajectory: list[float]  # Rating under scenario
    inspection_cycles: list[int]
    cost_multiplier: float  # How much more expensive repair becomes with delay
    class_transition_cycle: int | None  # Cycle at which bridge transitions to worse class

@dataclass
class NetworkImpact:
    total_bridges_affected: int
    bridges_reaching_poor: int
    average_rating_decrease: float
    estimated_additional_cost_millions: float
```

### Component 6: Risk Scorer and Prioritization

**Module**: `src/prioritization.py`

```python
class RiskScorer:
    def compute_risk_score(self, predictions: pd.DataFrame) -> pd.Series:
        """Composite risk score incorporating multiple factors."""

    def assign_priority_tier(self, risk_scores: pd.Series) -> pd.Series:
        """Map to Critical/High/Medium/Low."""

    def rank_bridges(self, predictions: pd.DataFrame) -> pd.DataFrame:
        """Rank by risk with AADT tiebreaker."""

    def identify_priority_clusters(self, ranked: pd.DataFrame) -> pd.DataFrame:
        """Group geographically-adjacent high-risk bridges into cluster recommendations."""

    def export_prioritized_list(self, ranked: pd.DataFrame, output_path: str) -> None:
        """Export CSV with required columns."""
```

**Risk Score Formula**:
```
risk_score = (
    0.25 * normalize(9 - predicted_next_rating) +
    0.30 * deterioration_probability +
    0.15 * condition_severity_score(current_condition_class) +
    0.10 * normalize(log(aadt + 1)) +
    0.10 * survival_hazard_score +
    0.10 * geographic_cluster_factor
)
```

Where:
- `condition_severity_score`: Poor=1.0, Fair=0.5, Good=0.0
- Rating is inverted (lower rating = higher risk)

### Component 7: Dashboard

**Module**: `src/dashboard/app.py`

**Views**:
1. **Network Overview**: Distribution of bridges by priority tier, county map
2. **Bridge Explorer**: Drill into individual bridge predictions, confidence, SHAP
3. **Historical Trends**: Rating trajectory with predicted next value and uncertainty band
4. **Scenario Simulator**: Interactive what-if tool (slider: "defer inspection by N cycles"), network-level impact summary
5. **Geographic View**: Clustered deterioration groups for area-level planning
6. **Model Performance**: Validation metrics, calibration plots, limitations
7. **Narrative & Story**: Walkthrough page explaining problem context, approach, key findings, and actionable insights — designed for non-technical audiences and live demo presentations
8. **Disclaimer**: Decision-support notice, model limitations, data quality notes

**Validates**: Requirements 7.1–7.8, 9.5

## Delaware Impact & Adoption Pathway

**Validates**: Requirement 10

### Integration with DelDOT Workflow

1. **Biennial Bridge Inspection** → System ingests new NBI data each cycle
2. **Inspection Scheduling** → Prioritized list feeds into inspection planning
3. **Capital Planning** → Scenario simulator helps evaluate budget trade-offs
4. **Performance Reporting** → Dashboard tracks prediction accuracy over time

### Phased Adoption Roadmap

| Phase | Scope | Timeline |
|-------|-------|----------|
| Phase 1 (Current) | Bridge deterioration prediction prototype for Delaware NBI data | Now |
| Phase 2 | Add pavement track (same architecture, different data/features) | +3 months |
| Phase 3 | Integrate with DelDOT's existing DAMS (Delaware Asset Management System) | +6 months |
| Phase 4 | Real-time data feeds (traffic counters, weather, work orders) | +12 months |
| Phase 5 | Multi-asset optimization (bridges + pavement + signals jointly) | +18 months |

### Stakeholders

| Stakeholder | How They Use the System |
|-------------|------------------------|
| Bridge Engineers | Review individual bridge predictions, validate against field knowledge |
| Maintenance Planners | Use prioritized list + scenario simulator for scheduling decisions |
| Budget Analysts | Use network-level impact estimates for capital planning justification |
| District Managers | Geographic cluster view for area-level resource allocation |
| Executive Leadership | Network overview for reporting and strategic planning |

### Estimated Value

- Proactive inspection of highest-risk bridges could prevent costly emergency repairs
- Optimized inspection scheduling (more frequent for at-risk, less frequent for stable) saves resources
- Early identification of geographic deterioration clusters enables efficient contract bundling
- Even a 5% improvement in inspection timing across Delaware's ~1,900 bridges could save significant annual costs

### Barriers to Adoption & Mitigations

| Barrier | Mitigation |
|---------|------------|
| Data quality inconsistencies | Pipeline produces quality reports; model flags low-confidence predictions |
| Institutional resistance to change | Decision-support framing (not replacement); human always in the loop |
| Validation requirements | Backtesting against withheld historical data; comparison to expert judgment |
| IT integration complexity | Containerized deployment; standard APIs; phased rollout |
| Small initial dataset | Model improves as more inspection cycles are collected; uncertainty is communicated |

## Cloud Architecture (AWS)

**Validates**: Requirement 8.7

| Service | Purpose | What We Learn |
|---------|---------|---------------|
| S3 | Store raw data, processed features, model artifacts, predictions | Object storage patterns, data versioning |
| SageMaker | Model training with hyperparameter tuning | Managed ML infrastructure, training job configuration |
| App Runner | Host Streamlit dashboard (auto-scaling, HTTPS) | Container-based serverless deployment |
| ECR | Docker container registry | Container image management, CI/CD integration |
| CloudWatch | Monitor training jobs and dashboard health | Observability, alerting, log aggregation |

### Cloud Learnings Documentation

The solution SHALL produce a `docs/cloud_learnings.md` documenting:
- Which AWS services were used and why
- Configuration decisions made (instance types, storage classes, networking)
- Cost breakdown (actual or estimated)
- What was learned about cloud-based ML workflows
- Comparison to local execution (speed, reliability, scalability)
- Recommendations for production deployment

## Repository Structure

```
Predictive_Asset_Maintenance/
├── .github/
│   └── workflows/
│       └── ci.yml
├── src/
│   ├── __init__.py
│   ├── data_cleaner.py
│   ├── feature_engine.py
│   ├── models/
│   │   ├── __init__.py
│   │   ├── regression.py
│   │   ├── classification.py
│   │   ├── survival.py
│   │   └── ensemble.py
│   ├── explainer.py
│   ├── prioritization.py
│   ├── scenario_simulator.py
│   └── dashboard/
│       ├── app.py
│       ├── pages/
│       └── components/
├── tests/
│   ├── unit/
│   ├── property/
│   └── integration/
├── notebooks/
├── configs/
├── docs/
├── bridge_track/           # Data (gitignored large files)
├── outputs/
│   ├── predictions/
│   ├── reports/
│   └── artifacts/
├── Dockerfile
├── Makefile
├── pyproject.toml
├── README.md
└── .env.example
```

## Correctness Properties

### Property 1: Imputation preserves row count
*For any* input DataFrame with missing values, imputation SHALL produce a DataFrame with the same row count and zero nulls in imputed columns.

### Property 2: Categorical decoding is bijective on valid codes
*For any* valid coded value in (structure_type_main, maintenance_responsibility, owner, scour_critical), decode then re-encode SHALL produce the original code.

### Property 3: Rating predictions bounded [0, 9]
*For any* test observation, the predicted next_lowest_applicable_rating SHALL be in [0, 9].

### Property 4: Rate-of-change requires consecutive inspections
*For any* bridge with N inspections (N>=2), the Feature_Engine SHALL produce N-1 valid rate-of-change values and 1 null/default for the first observation.

### Property 5: First-observation default applied
*For any* observation with inspection_sequence=1, months_since_previous_inspection SHALL equal the documented default.

### Property 6: No future-leakage in training
*For any* training observation at time t for bridge b, features SHALL contain no values from bridge b at time > t.

### Property 7: Prediction interval contains point estimate
*For any* regression prediction, the point estimate SHALL lie within [lower, upper] interval.

### Property 8: Classification probability in [0, 1]
*For any* observation, classifier output SHALL be in [0, 1].

### Property 9: Risk score in [0, 1]
*For any* test bridge, composite risk_score SHALL be in [0, 1].

### Property 10: AADT tiebreaker ordering
*For any* two bridges with equal risk scores, higher AADT SHALL rank first.

### Property 11: Priority tier monotonicity
*For any* two bridges where A has strictly higher risk than B, A's tier SHALL be >= B's tier in severity.

### Property 12: Top-k features count
*For any* prediction explanation, exactly k=5 features SHALL be returned sorted by |SHAP| descending.

### Property 13: Scenario simulator monotonicity
*For any* bridge, deferring inspection by Y+1 cycles SHALL produce rating <= the Y-cycle deferral projection.

### Property 14: Culvert handling consistency
*For any* culvert-type structure, deck_condition, superstructure_condition, and substructure_condition SHALL NOT be used as features (only culvert_condition applies).

## Error Handling

| Error Condition | Handling Strategy |
|----------------|-------------------|
| CSV file not found | Raise FileNotFoundError; halt pipeline |
| Schema mismatch | Raise SchemaError listing expected vs actual columns |
| Join produces zero matches | Raise DataError; halt pipeline |
| All ratings missing for bridge | Exclude from training; log warning |
| Model fails to converge | Raise ModelTrainingError; suggest param changes |
| SHAP computation fails | Return null explanation; log for review |
| Dashboard artifact missing | Show "Run pipeline first" message |
| AWS credential missing | Graceful fallback to local execution |
| Prediction outside [0,9] | Clip and log count |

## Testing Strategy

### Property-Based Tests (Hypothesis)
Each correctness property gets a Hypothesis test with min 200 examples.

### Unit Tests (pytest)
- Each component's methods tested with known inputs/outputs
- Edge cases: single-inspection bridges, culverts, all-missing columns

### Integration Tests
- End-to-end pipeline on subset of data
- Dashboard loads without errors
- Model achieves reasonable metrics (AUC > 0.55 for small dataset)

## Responsible AI Considerations

### Limitations & Disclaimers

- Predictions are **decision-support only** — not structural safety determinations
- Model trained on limited inspection history; accuracy may degrade for bridge types poorly represented
- Small dataset (1,025 training labels) limits model complexity and confidence
- Model cannot account for sudden events (vehicle strikes, floods, seismic activity)
- Bridges with only one historical inspection have higher uncertainty

### Uncertainty Communication

- Every prediction includes a confidence interval
- High-uncertainty predictions (interval width > 2 rating points) are visually flagged
- Dashboard includes a "reliability indicator" color scale (green/amber/red)

### Data Leakage Prevention

- Train/test split is strictly by bridge (no same bridge in both sets)
- No future-period features leak into training observations
- Validation uses temporal ordering where possible
- **No later versions of NBI, HPMS, Delaware Open Data, or equivalent source records** may be used to reconstruct withheld evaluation outcomes (Challenge Rule #7, Requirement 8.6)


## Requirements Traceability

| Requirement | Design Component(s) |
|-------------|---------------------|
| Req 1: Data Ingestion & Cleaning | Component 1: Data_Cleaner |
| Req 2: Feature Engineering | Component 2: Feature_Engine + GeographicFeatureEngine |
| Req 3: Rating Regression | Component 3: RatingRegressionModel + EnsembleRegressor |
| Req 4: Deterioration Classification | Component 3: DeteriorationClassifier |
| Req 5: Model Explainability | Component 4: Explainer |
| Req 6: Inspection Prioritization | Component 6: RiskScorer |
| Req 7: Decision-Support Dashboard | Component 7: Dashboard (all 8 views) |
| Req 8: Documentation & Reproducibility | Repository Structure, Cloud Architecture, CI/CD Pipeline |
| Req 9: Creativity Features | Component 5: ScenarioSimulator, GeographicFeatureEngine, SurvivalModel |
| Req 10: Delaware Adoption & Impact | Delaware Impact & Adoption Pathway section |
