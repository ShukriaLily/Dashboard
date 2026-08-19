# Design Document: Dashboard DelDOT Revamp

## Overview

This design describes the restructuring of the existing Streamlit bridge deterioration prediction dashboard to center it around five key questions for DelDOT users:

1. **Which assets need attention first?** → Maintenance Priority page (new landing page)
2. **What is their current condition?** → Bridge Explorer condition comparison
3. **What is the predicted future condition?** → Bridge Explorer predicted rating + sparkline
4. **How confident is the model?** → Model Confidence page (replaces Model Validation)
5. **What factors contributed to the prediction?** → Bridge Explorer SHAP chart + risk decomposition

The revamp replaces/enhances four pages, keeps three pages untouched (Historical Trends, Scenario Simulator, Geographic View), and preserves all backend code, models, and data pipelines. The navigation is restructured to a 7-page workflow-driven sidebar.

### Key Design Decisions

| Decision | Rationale |
|----------|-----------|
| Keep all data loading in `data_loader.py` | Backend stability; no pipeline changes required |
| Use Plotly for all new charts | Consistency with existing visualization library |
| Compute risk decomposition client-side from merged data | Avoids modifying `src/prioritization.py`; replicates formula in dashboard |
| Fall back to global feature importance when SHAP unavailable | Graceful degradation; always shows explanations |
| Use `st.session_state` for bridge navigation | Enables click-through from priority table to explorer |

---

## Architecture

### Component Diagram

```mermaid
graph TB
    subgraph "Streamlit App (app.py)"
        NAV[Sidebar Navigation]
        SS[st.session_state]
    end

    subgraph "Pages"
        P1[priority_dashboard.py<br/>Maintenance Priority]
        P2[bridge_explorer.py<br/>Bridge Explorer]
        P3[historical_trends.py<br/>Historical Trends ⚡unchanged]
        P4[geographic_view.py<br/>Geographic View ⚡unchanged]
        P5[model_confidence.py<br/>Model Confidence]
        P6[scenario_simulator.py<br/>Scenario Simulator ⚡unchanged]
        P7[about_methodology.py<br/>About & Methodology]
    end

    subgraph "Components"
        C1[disclaimer.py ⚡unchanged]
        C2[filters.py]
        C3[uncertainty.py ⚡unchanged]
        C4[charts.py — NEW]
    end

    subgraph "Data Layer"
        DL[data_loader.py]
    end

    subgraph "Data Files"
        F1[bridge_predictions.csv]
        F2[prioritized_bridges.csv]
        F3[shap_values.parquet]
        F4[feature_importance.json]
        F5[bridge_inspection_history.csv]
        F6[training_report.json]
    end

    NAV --> P1 & P2 & P3 & P4 & P5 & P6 & P7
    P1 --> DL & C1 & C2 & C4
    P2 --> DL & C1 & C3 & C4
    P5 --> DL & C1 & C4
    P7 --> DL & C1
    DL --> F1 & F2 & F3 & F4 & F5 & F6
    P1 -- "bridge click → st.session_state" --> SS
    SS -- "pre-select bridge" --> P2
```

### Data Flow

```mermaid
flowchart LR
    subgraph "Pipeline (unchanged)"
        A[Raw Data] --> B[ML Models] --> C[Predictions CSV]
        B --> D[SHAP Values Parquet]
        C --> E[Prioritization] --> F[Prioritized CSV]
    end

    subgraph "Dashboard (this design)"
        G[data_loader.py] --> H[load_merged_data]
        G --> I[load_shap_values — NEW]
        G --> J[load_feature_importance — NEW]
        H --> K[Page Renderers]
        I --> K
        J --> K
    end

    C --> G
    D --> G
    F --> G
```

### Navigation Flow

```mermaid
stateDiagram-v2
    [*] --> MaintenancePriority: App loads
    MaintenancePriority --> BridgeExplorer: Click Bridge ID
    MaintenancePriority --> BridgeExplorer: Sidebar nav
    BridgeExplorer --> MaintenancePriority: Sidebar nav
    MaintenancePriority --> HistoricalTrends: Sidebar nav
    MaintenancePriority --> GeographicView: Sidebar nav
    MaintenancePriority --> ModelConfidence: Sidebar nav
    MaintenancePriority --> ScenarioSimulator: Sidebar nav
    MaintenancePriority --> AboutMethodology: Sidebar nav
```

---

## Components and Interfaces

### 1. `app.py` — Navigation Restructure

**Changes**: Replace the existing 7-page `pages` dict with a new ordered dict matching Requirement 1.

```python
def main():
    """Main dashboard with restructured navigation."""
    pages = {
        "Maintenance Priority": priority_dashboard.render,
        "Bridge Explorer": bridge_explorer.render,
        "Historical Trends": historical_trends.render,
        "Geographic View": geographic_view.render,
        "Model Confidence": model_confidence.render,
        "Scenario Simulator": scenario_simulator.render,
        "About & Methodology": about_methodology.render,
    }

    st.sidebar.title("Bridge Deterioration\nPrediction Dashboard")
    st.sidebar.markdown("---")

    # Support bridge navigation from priority table
    default_page = st.session_state.get("navigate_to", "Maintenance Priority")
    default_index = list(pages.keys()).index(default_page) if default_page in pages else 0

    selection = st.sidebar.radio(
        "Navigate",
        options=list(pages.keys()),
        index=default_index,
    )

    # Clear navigation state after use
    if "navigate_to" in st.session_state:
        del st.session_state["navigate_to"]

    pages[selection]()
```

### 2. `data_loader.py` — New Loader Functions

Two new functions added (existing functions untouched per Req 12.5):

```python
@st.cache_data
def load_shap_values() -> pd.DataFrame:
    """Load per-bridge SHAP values from parquet.

    Returns
    -------
    pd.DataFrame
        SHAP values with columns matching feature names plus
        'inspection_observation_id' as index/identifier.
        Returns empty DataFrame if file missing.
    """
    path = ARTIFACTS_DIR / "shap_values.parquet"
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_parquet(path)
    except Exception:
        return pd.DataFrame()


@st.cache_data
def load_feature_importance() -> dict:
    """Load global feature importance from JSON.

    Returns
    -------
    dict
        Feature importance dict with 'regression' and 'classification' keys.
        Returns empty dict if file missing.
    """
    import json
    path = PROJECT_ROOT / "outputs" / "reports" / "feature_importance.json"
    if not path.exists():
        return {}
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return {}
```

### 3. `pages/priority_dashboard.py` — Maintenance Priority Page

**Responsibilities**: KPI banner, sortable priority table, rating histogram, county summary.

```python
def render():
    """Render the Maintenance Priority page."""
    # 1. Load data
    # 2. Handle unavailable data (Req 2.4, 4.3)
    # 3. Render KPI banner (Req 2.1-2.3)
    # 4. Render filter controls (Req 3.4)
    # 5. Render priority table (Req 3.1-3.6)
    # 6. Render histogram (Req 4.1)
    # 7. Render county summary (Req 4.2)


def _render_kpi_banner(data: pd.DataFrame):
    """Display the KPI banner with tier counts and average rating.

    Parameters
    ----------
    data : pd.DataFrame
        Merged data with 'priority_tier' and 'predicted_next_rating' columns.
    """


def _compute_tier_counts(data: pd.DataFrame) -> dict[str, int]:
    """Compute bridge counts per priority tier.

    Returns dict with keys: total, critical, high, medium, low.
    Invariant: critical + high + medium + low == total.
    """


def _render_priority_table(data: pd.DataFrame):
    """Render the sortable, color-coded priority table.

    Columns: Rank, Bridge ID, Current Rating, Predicted Rating, Change,
             Deterioration Probability, Confidence (interval width),
             Risk Score, Priority Tier, County, Top Factor.
    """


def _compute_table_data(data: pd.DataFrame) -> pd.DataFrame:
    """Transform merged data into priority table format.

    Computes:
    - Change = predicted_next_rating - lowest_applicable_rating
    - Confidence = prediction_interval_upper - prediction_interval_lower
    - Top Factor = first element of top_contributing_factors split by '; '
    - Rank = row number (1-based, sorted by risk_score desc)
    """


def _render_rating_histogram(data: pd.DataFrame):
    """Render predicted rating distribution histogram.

    Bins: one per integer rating 0-9.
    Each bin counts bridges whose predicted_next_rating rounds to that integer.
    """


def _render_county_summary(data: pd.DataFrame):
    """Render county summary table.

    Columns per county: bridge_count, avg_predicted_rating (1 dp),
                        avg_risk_score (2 dp).
    Sorted by avg_risk_score descending.
    """
```

**Bridge Click Navigation Logic**:
```python
def _handle_bridge_click(bridge_id: str):
    """Set session state to navigate to Bridge Explorer with pre-selected bridge."""
    st.session_state["navigate_to"] = "Bridge Explorer"
    st.session_state["selected_bridge"] = bridge_id
    st.rerun()
```

### 4. `pages/bridge_explorer.py` — Enhanced Bridge Explorer

**New sections added** (existing structure preserved):

```python
def render():
    """Render the enhanced Bridge Explorer page."""
    # Load data
    data = load_merged_data()
    shap_df = load_shap_values()
    feature_imp = load_feature_importance()

    # Bridge selection (respects st.session_state["selected_bridge"])
    # ...

    # Section 1: Condition Comparison (Req 5)
    _render_condition_comparison(row)

    # Section 2: SHAP Feature Importance (Req 6)
    _render_shap_chart(row, shap_df, feature_imp)

    # Section 3: Risk Score Decomposition (Req 7)
    _render_risk_decomposition(row)

    # Section 4: Historical Trend Sparkline (Req 8)
    _render_sparkline(row, history)


def _render_condition_comparison(row: pd.Series):
    """Display side-by-side current vs predicted rating with directional arrow.

    Arrow logic:
    - predicted - current > 0.1  → green upward arrow (↑)
    - predicted - current < -0.1 → red downward arrow (↓)
    - |predicted - current| <= 0.1 → gray horizontal arrow (→)
    """


def _compute_direction_arrow(current: float, predicted: float) -> tuple[str, str, str]:
    """Compute arrow direction, color, and label.

    Parameters
    ----------
    current : float
        Current condition rating.
    predicted : float
        Predicted next rating.

    Returns
    -------
    tuple[str, str, str]
        (arrow_symbol, color, label) where:
        - arrow_symbol: '↑', '↓', or '→'
        - color: 'green', 'red', or 'gray'
        - label: 'Improving', 'Deteriorating', or 'Stable'
    """
    diff = predicted - current
    if diff > 0.1:
        return ("↑", "green", "Improving")
    elif diff < -0.1:
        return ("↓", "red", "Deteriorating")
    else:
        return ("→", "gray", "Stable")


def _render_shap_chart(row: pd.Series, shap_df: pd.DataFrame, feature_imp: dict):
    """Display horizontal bar chart of top 5 features for selected bridge.

    Logic:
    1. Look up bridge's observation in shap_df by inspection_observation_id
    2. If found: use per-bridge SHAP values, color by direction (positive=higher, negative=lower)
       Axis label: "SHAP Value (impact on predicted rating)"
    3. If not found: fall back to top 5 from feature_importance.json['regression']
       Show visible label: "Showing global feature importance (bridge-specific not available)"
       Axis label: "Feature Importance"
    4. Format feature names: replace underscores with spaces, title case
    """


def _get_bridge_shap_top5(obs_id: str, shap_df: pd.DataFrame) -> pd.DataFrame | None:
    """Extract top 5 SHAP features for a specific observation.

    Parameters
    ----------
    obs_id : str
        The inspection_observation_id for the selected bridge.
    shap_df : pd.DataFrame
        Full SHAP values dataframe.

    Returns
    -------
    pd.DataFrame | None
        DataFrame with columns ['feature', 'shap_value'] sorted by |shap_value| desc,
        limited to top 5. Returns None if observation not found.
    """


def _get_global_top5(feature_imp: dict) -> pd.DataFrame:
    """Extract top 5 global feature importances from feature_importance.json.

    Uses the 'regression' key. Returns DataFrame with columns ['feature', 'importance'].
    """


def _format_feature_name(raw_name: str) -> str:
    """Convert raw feature name to human-readable format.

    'lowest_applicable_rating' → 'Lowest Applicable Rating'
    """
    return raw_name.replace("_", " ").title()


def _render_risk_decomposition(row: pd.Series):
    """Display horizontal stacked bar chart of risk score components.

    Components (replicates RiskScorer formula):
    1. Predicted Rating Severity: 0.25 * (9 - predicted_next_rating) / 9
    2. Deterioration Probability: 0.30 * deterioration_probability
    3. Condition Severity: 0.15 * condition_severity_score
    4. Traffic Volume: 0.10 * log_normalized_aadt
    5. Survival Hazard: 0.10 * survival_hazard_score (default 0.5)
    6. Geographic Cluster: 0.10 * cluster_factor (default 0.5)

    Each segment labeled with component name and numeric value (1 dp).
    Total composite score shown adjacent.
    """


def _compute_risk_components(row: pd.Series) -> list[dict]:
    """Compute the six risk score components for a single bridge.

    Parameters
    ----------
    row : pd.Series
        Bridge data row with prediction and context columns.

    Returns
    -------
    list[dict]
        List of dicts with keys: 'name', 'weight', 'raw_value', 'contribution'
        where contribution = weight * raw_value.
    """
    import math

    predicted_rating = float(row.get("predicted_next_rating", 5.0))
    predicted_rating = max(0.0, min(9.0, predicted_rating))
    rating_risk = (9.0 - predicted_rating) / 9.0

    deterioration_prob = float(row.get("deterioration_probability", 0.0))
    deterioration_prob = max(0.0, min(1.0, deterioration_prob))

    # Condition severity
    condition_class = row.get("condition_class", "Fair")
    severity_map = {"Poor": 1.0, "Fair": 0.5, "Good": 0.0}
    condition_severity = severity_map.get(condition_class, 0.5)

    # Traffic volume (log-normalized)
    aadt_val = float(row.get("aadt", 0) or 0)
    log_aadt = math.log(max(aadt_val, 0) + 1)
    log_max_aadt = math.log(200_001)
    aadt_normalized = min(log_aadt / log_max_aadt, 1.0)

    # Survival hazard
    survival_hazard = float(row.get("survival_hazard_score", 0.5))
    survival_hazard = max(0.0, min(1.0, survival_hazard))

    # Geographic cluster factor
    cluster_factor = float(row.get("cluster_factor", 0.5))
    cluster_factor = max(0.0, min(1.0, cluster_factor))

    return [
        {"name": "Predicted Rating Severity", "weight": 0.25, "raw_value": rating_risk,
         "contribution": 0.25 * rating_risk},
        {"name": "Deterioration Probability", "weight": 0.30, "raw_value": deterioration_prob,
         "contribution": 0.30 * deterioration_prob},
        {"name": "Condition Severity", "weight": 0.15, "raw_value": condition_severity,
         "contribution": 0.15 * condition_severity},
        {"name": "Traffic Volume", "weight": 0.10, "raw_value": aadt_normalized,
         "contribution": 0.10 * aadt_normalized},
        {"name": "Survival Hazard", "weight": 0.10, "raw_value": survival_hazard,
         "contribution": 0.10 * survival_hazard},
        {"name": "Geographic Cluster", "weight": 0.10, "raw_value": cluster_factor,
         "contribution": 0.10 * cluster_factor},
    ]


def _render_sparkline(row: pd.Series, history: pd.DataFrame):
    """Render compact sparkline of historical ratings.

    Parameters
    ----------
    row : pd.Series
        Current bridge data row (for bridge ID).
    history : pd.DataFrame
        Full inspection history dataframe.

    Logic:
    - Filter history to selected bridge
    - If fewer than 2 data points: show info message (Req 8.3)
    - Otherwise: plot line chart, x=snapshot_year, y=lowest_applicable_rating
    - Fixed y-axis range [0, 9]
    - Compact height (200px), minimal margins
    """
```

### 5. `pages/model_confidence.py` — Model Confidence Page

```python
def render():
    """Render the Model Confidence page."""
    # 1. Plain-English explanation section (Req 9.1-9.3)
    # 2. Confidence interval width histogram (Req 10.1)
    # 3. Validation accuracy trust indicators (Req 10.2)
    # 4. Reasonableness checks table (Req 10.3)


def _render_plain_english_section():
    """Display 'How confident are we?' explanation.

    Content rules (Req 9.3):
    - No statistical jargon (no 'standard deviation', 'p-value', 'confidence level')
    - Plain language describing prediction intervals as 'range of likely future ratings'
    - Narrower interval = higher confidence

    'When to trust / when to be skeptical' conditions:
    - Bridges with fewer than 3 historical inspections
    - Bridges with extreme age (over 80 years)
    - Culvert-type structures
    - Bridges showing recent sudden rating changes (> 2 points)
    """


def _render_confidence_histogram(data: pd.DataFrame):
    """Render histogram of prediction interval widths.

    x-axis: interval width in rating-point units
    Minimum 10 bins.
    Excludes bridges with missing interval data.
    Shows count of omitted bridges (Req 10.4).
    """


def _compute_interval_widths(data: pd.DataFrame) -> tuple[pd.Series, int]:
    """Compute interval widths and count of bridges with missing data.

    Returns
    -------
    tuple[pd.Series, int]
        (valid_widths, n_omitted) where valid_widths contains only non-null values.
    """


def _render_trust_indicators(report: dict):
    """Display validation accuracy as plain-language trust tiers.

    Tiers:
    - MAE < 0.5: "High Accuracy" (green)
    - 0.5 <= MAE <= 1.0: "Moderate Accuracy" (yellow)
    - MAE > 1.0: "Low Accuracy" (red)
    """


def _render_reasonableness_checks(data: pd.DataFrame):
    """Display per-bridge reasonableness pass/flag labels.

    Logic:
    - |predicted_change| <= 2: "Pass"
    - |predicted_change| > 2: "Flag"
    Where predicted_change = predicted_next_rating - last_known_rating.
    """
```

### 6. `pages/about_methodology.py` — About & Methodology Page

```python
def render():
    """Render the About & Methodology page."""
    # 1. Retain existing narrative sections (Req 11.1)
    # 2. Add Risk Score Formula section (Req 11.2)
    # 3. Add Known Limitations section (Req 11.3)
    # 4. Add 'How This Could Evolve' section (Req 11.4)


def _render_risk_score_formula():
    """Display risk score formula with component weights and descriptions.

    Components:
    | Component | Weight | Description |
    |-----------|--------|-------------|
    | Predicted Rating Severity | 0.25 | Higher risk for lower predicted ratings |
    | Deterioration Probability | 0.30 | Likelihood of condition decline at next inspection |
    | Condition Severity | 0.15 | Current condition class mapped to severity |
    | Traffic Volume | 0.10 | Log-normalized AADT reflecting usage intensity |
    | Survival Hazard | 0.10 | Time-to-failure estimate from survival model |
    | Geographic Cluster | 0.10 | Area-level deterioration concentration |
    """
```

### 7. `components/charts.py` — Shared Chart Utilities (NEW)

```python
"""Shared chart configuration and utilities for consistent styling."""

# Priority tier color map used across all pages
TIER_COLORS = {
    "Critical": "#d32f2f",
    "High": "#f57c00",
    "Medium": "#fbc02d",
    "Low": "#388e3c",
}

TIER_ORDER = ["Critical", "High", "Medium", "Low"]


def get_tier_color(tier: str) -> str:
    """Return hex color for a priority tier."""
    return TIER_COLORS.get(tier, "#757575")


def format_feature_name(raw_name: str) -> str:
    """Convert snake_case feature name to Title Case with spaces."""
    return raw_name.replace("_", " ").title()
```

---

## Data Models

### Merged Data Schema (from `load_merged_data()`)

| Column | Type | Source | Description |
|--------|------|--------|-------------|
| `inspection_observation_id` | str | bridge_predictions.csv | Unique observation identifier |
| `challenge_bridge_id` | str | bridge_test_observations.csv | Bridge identifier |
| `predicted_next_rating` | float | bridge_predictions.csv | Predicted rating [0-9] |
| `deterioration_probability` | float | bridge_predictions.csv | P(deterioration) [0-1] |
| `prediction_interval_lower` | float | bridge_predictions.csv | Lower CI bound |
| `prediction_interval_upper` | float | bridge_predictions.csv | Upper CI bound |
| `lowest_applicable_rating` | float | inspection_history | Current condition rating |
| `condition_class` | str | inspection_history | Good/Fair/Poor |
| `aadt` | int | inspection_history | Annual average daily traffic |
| `snapshot_year` | int | inspection_history | Last inspection year |
| `year_built` | int | inspection_history | Construction year |
| `risk_score` | float | prioritized_bridges.csv | Composite risk [0-1] |
| `priority_tier` | str | prioritized_bridges.csv | Critical/High/Medium/Low |
| `top_contributing_factors` | str | prioritized_bridges.csv | Semicolon-separated factors |
| `cluster_id` | str | prioritized_bridges.csv | Geographic cluster |
| `county` | str | bridge_inventory.csv | Delaware county |

### SHAP Values Schema (from `load_shap_values()`)

| Column | Type | Description |
|--------|------|-------------|
| `inspection_observation_id` | str | Links to merged data |
| `lowest_applicable_rating` | float | SHAP value for this feature |
| `aadt` | float | SHAP value for this feature |
| `year_built` | float | SHAP value for this feature |
| ... (all model features) | float | Per-feature SHAP contributions |

### Feature Importance Schema (from `load_feature_importance()`)

```json
{
  "regression": {
    "lowest_applicable_rating": 0.359,
    "aadt": 0.060,
    ...
  },
  "classification": { ... },
  "flagged_features": { ... }
}
```

### Risk Decomposition Output Schema

```python
# Output of _compute_risk_components()
[
    {
        "name": "Predicted Rating Severity",
        "weight": 0.25,
        "raw_value": 0.444,  # (9 - 5.0) / 9
        "contribution": 0.111  # 0.25 * 0.444
    },
    # ... 5 more components
]
# Invariant: sum(c["weight"] for c in components) == 1.0
# Invariant: sum(c["contribution"] for c in components) == risk_score (±rounding)
```

### Priority Table Row Schema

| Column | Type | Computation |
|--------|------|-------------|
| Rank | int | 1-based index after sort by risk_score desc |
| Bridge ID | str | challenge_bridge_id |
| Current Rating | float | lowest_applicable_rating |
| Predicted Rating | float | predicted_next_rating |
| Change | float | predicted - current |
| Deterioration Probability | float | deterioration_probability |
| Confidence | float | interval_upper - interval_lower (smaller = better) |
| Risk Score | float | risk_score from prioritized_bridges |
| Priority Tier | str | priority_tier |
| County | str | county |
| Top Factor | str | First item from top_contributing_factors.split('; ') |

### Session State Keys

| Key | Type | Purpose |
|-----|------|---------|
| `navigate_to` | str | Target page name for programmatic navigation |
| `selected_bridge` | str | Pre-selected bridge ID for Explorer |

---

## Correctness Properties

*A property is a characteristic or behavior that should hold true across all valid executions of a system — essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees.*

### Property 1: Tier Count Consistency

*For any* set of bridge prediction data with valid priority_tier values, the sum of Critical-tier count + High-tier count + Medium-tier count + Low-tier count SHALL equal the total bridge count.

**Validates: Requirements 2.3**

### Property 2: Risk Score Decomposition Sums to Total

*For any* valid bridge data row with prediction values in their defined ranges, the sum of the six weighted risk component contributions SHALL equal the composite risk score (within floating-point tolerance of 1e-9).

**Validates: Requirements 7.1, 7.4**

### Property 3: Directional Arrow Correctness

*For any* pair of (current_rating, predicted_rating) where both are valid floats in [0, 9], the direction arrow SHALL be red/downward when predicted < current - 0.1, green/upward when predicted > current + 0.1, and gray/horizontal otherwise.

**Validates: Requirements 5.2**

### Property 4: Priority Table Default Sort Order

*For any* non-empty set of bridges with risk scores, when sorted in the default order, the Rank column SHALL be monotonically increasing (1, 2, 3...) and the corresponding risk_score column SHALL be monotonically non-increasing.

**Validates: Requirements 3.2**

### Property 5: SHAP Chart Falls Back Gracefully

*For any* bridge observation ID, when SHAP values are not available for that observation, the chart function SHALL return global feature importance data with exactly 5 items and a fallback indicator set to True.

**Validates: Requirements 6.3**

### Property 6: Interval Width Confidence Computation

*For any* bridge with valid prediction_interval_lower and prediction_interval_upper where upper >= lower, the computed interval width SHALL equal upper - lower and SHALL be non-negative.

**Validates: Requirements 10.1**

### Property 7: Reasonableness Check Classification

*For any* bridge with a predicted rating and a last known rating, the reasonableness label SHALL be "Pass" when |predicted - last_known| <= 2.0 and "Flag" when |predicted - last_known| > 2.0.

**Validates: Requirements 10.3**

### Property 8: Feature Name Formatting Round-Trip Consistency

*For any* feature name string containing only lowercase letters, digits, and underscores, formatting with `_format_feature_name` SHALL produce a string with no underscores, and the lowercase version of the formatted name (with spaces replaced by underscores) SHALL equal the original.

**Validates: Requirements 6.4**

---

## Error Handling

### Data Unavailability Strategy

All pages follow a consistent pattern for handling missing data:

| Scenario | Behavior | Requirement |
|----------|----------|-------------|
| Prediction data missing | Show info message naming file + pipeline step | Req 4.3, 12.4 |
| SHAP values missing | Fall back to global feature importance with label | Req 6.3 |
| Feature importance missing | Show info message | Req 12.4 |
| Current rating unavailable | Show only predicted rating with explanation | Req 5.3 |
| Risk component unavailable | Show segment with value 0 and "default" indicator | Req 7.3 |
| < 2 history points | Show message instead of sparkline | Req 8.3 |
| Interval data missing | Exclude from histogram, show omitted count | Req 10.4 |
| Empty filter results | Show "no bridges match" message | Req 3.6 |

### Error Handling Pattern (all new loader functions)

```python
@st.cache_data
def load_X() -> ReturnType:
    path = EXPECTED_PATH
    if not path.exists():
        # Return empty structure (not raise), log no error to user
        return empty_return_type
    try:
        return load_from_path(path)
    except Exception:
        return empty_return_type
```

### Graceful Degradation Hierarchy

1. **Full data available**: Render all sections normally
2. **SHAP missing, rest available**: Show global importance fallback
3. **Prioritization missing, predictions available**: Show predictions without risk decomposition
4. **All prediction data missing**: Show single info banner with pipeline instructions

---

## Testing Strategy

### Unit Tests (pytest)

| Test Category | What to Test | Count |
|---------------|-------------|-------|
| Data loaders | `load_shap_values()` and `load_feature_importance()` return types, caching, missing file handling | 6 |
| Risk decomposition | `_compute_risk_components()` returns 6 items, correct weights, bounds [0,1] | 4 |
| Arrow logic | `_compute_direction_arrow()` all three branches + edge at ±0.1 | 5 |
| Table computation | `_compute_table_data()` column presence, sort order, rank assignment | 4 |
| SHAP chart logic | `_get_bridge_shap_top5()` found/not found, `_get_global_top5()` format | 4 |
| Feature formatting | `_format_feature_name()` various inputs | 3 |
| Tier counting | `_compute_tier_counts()` sums correctly, handles empty/partial data | 3 |
| Confidence | `_compute_interval_widths()` correct widths, missing data count | 3 |
| Reasonableness | Pass/Flag logic for boundary values | 3 |

### Property-Based Tests (Hypothesis)

The project will use the **Hypothesis** library for property-based testing in Python.

Configuration: minimum 100 examples per property test.

| Property | Test File | Tag |
|----------|-----------|-----|
| Tier Count Consistency | `tests/dashboard/test_priority_properties.py` | Feature: dashboard-deldot-revamp, Property 1: Tier count consistency |
| Risk Decomposition Sum | `tests/dashboard/test_risk_decomposition_properties.py` | Feature: dashboard-deldot-revamp, Property 2: Risk decomposition sums to total |
| Directional Arrow | `tests/dashboard/test_bridge_explorer_properties.py` | Feature: dashboard-deldot-revamp, Property 3: Directional arrow correctness |
| Default Sort Order | `tests/dashboard/test_priority_properties.py` | Feature: dashboard-deldot-revamp, Property 4: Priority table default sort order |
| SHAP Fallback | `tests/dashboard/test_bridge_explorer_properties.py` | Feature: dashboard-deldot-revamp, Property 5: SHAP chart falls back gracefully |
| Interval Width | `tests/dashboard/test_model_confidence_properties.py` | Feature: dashboard-deldot-revamp, Property 6: Interval width confidence computation |
| Reasonableness Check | `tests/dashboard/test_model_confidence_properties.py` | Feature: dashboard-deldot-revamp, Property 7: Reasonableness check classification |
| Feature Name Format | `tests/dashboard/test_bridge_explorer_properties.py` | Feature: dashboard-deldot-revamp, Property 8: Feature name formatting consistency |

### Integration Tests

| Test | Description |
|------|-------------|
| Navigation ordering | Verify sidebar shows exactly 7 pages in specified order |
| Page render smoke tests | Each page's `render()` runs without exception given sample data |
| Bridge click-through | Setting session state navigates correctly |
| Data loader pipeline | End-to-end test with real sample data files |

### Test Data Strategy

- Use `pytest` fixtures with small synthetic DataFrames (5-10 rows)
- For property tests, use Hypothesis strategies to generate:
  - Random bridge prediction rows (ratings 0-9, probabilities 0-1)
  - Random feature name strings (lowercase + underscores)
  - Random tier assignments matching the four-tier schema
