# Implementation Plan: Dashboard DelDOT Revamp

## Overview

Restructure the Streamlit bridge deterioration prediction dashboard around five key DelDOT decision questions. The implementation proceeds from data layer additions through shared components, new/enhanced pages, navigation rewiring, and finally testing. All existing backend code, models, and data pipelines remain unchanged.

## Tasks

- [x] 1. Data layer additions
  - [x] 1.1 Add `load_shap_values()` function to `data_loader.py`
    - Add new function that loads SHAP values from `outputs/artifacts/shap_values.parquet`
    - Use `@st.cache_data` decorator
    - Return `pd.DataFrame`; return empty DataFrame if file missing or on error
    - Follow the same error-handling pattern as existing loader functions
    - Do NOT modify any existing functions in `data_loader.py`
    - _Requirements: 12.2, 12.4, 12.5_

  - [x] 1.2 Add `load_feature_importance()` function to `data_loader.py`
    - Add new function that loads feature importance from `outputs/reports/feature_importance.json`
    - Use `@st.cache_data` decorator
    - Return `dict`; return empty dict if file missing or on error
    - Resolve file path relative to `PROJECT_ROOT`
    - Do NOT modify any existing functions in `data_loader.py`
    - _Requirements: 12.3, 12.4, 12.5_

- [x] 2. Shared chart components
  - [x] 2.1 Create `src/dashboard/components/charts.py`
    - Define `TIER_COLORS` dict: Critical=#d32f2f, High=#f57c00, Medium=#fbc02d, Low=#388e3c
    - Define `TIER_ORDER` list: ["Critical", "High", "Medium", "Low"]
    - Implement `get_tier_color(tier: str) -> str` helper
    - Implement `format_feature_name(raw_name: str) -> str` that replaces underscores with spaces and applies title case
    - _Requirements: 13.1, 6.4_

- [x] 3. Maintenance Priority page
  - [x] 3.1 Create `src/dashboard/pages/priority_dashboard.py` with `render()` entry point and KPI banner
    - Implement `render()` as the page entry point
    - Implement `_render_kpi_banner()` showing total bridges, Critical/High/Medium/Low tier counts, average predicted rating (1 dp)
    - Color-code tier counts: red for Critical, orange for High, yellow for Medium, green for Low
    - Implement `_compute_tier_counts()` ensuring sum of tiers equals total
    - If data unavailable, show informational message (not partial/zero values)
    - Display disclaimer component
    - _Requirements: 2.1, 2.2, 2.3, 2.4, 13.3, 13.4_

  - [x] 3.2 Implement priority table in `priority_dashboard.py`
    - Implement `_render_priority_table()` with columns: Rank, Bridge ID, Current Rating, Predicted Rating, Change, Deterioration Probability, Confidence (interval width), Risk Score, Priority Tier, County, Top Factor
    - Implement `_compute_table_data()` computing Change, Confidence, Top Factor, and Rank
    - Default sort by Risk Score descending; Rank starts at 1 for highest risk
    - Color-code row backgrounds by Priority Tier with text labels alongside
    - Implement quick filter controls for county, priority tier, and condition class
    - Implement `_handle_bridge_click()` setting session state and navigating to Bridge Explorer
    - Show "no bridges match" message when filter result is empty
    - _Requirements: 3.1, 3.2, 3.3, 3.4, 3.5, 3.6, 13.1, 13.3_

  - [x] 3.3 Implement secondary visualizations in `priority_dashboard.py`
    - Implement `_render_rating_histogram()` with one bin per integer rating 0-9 using Plotly
    - Implement `_render_county_summary()` table with bridge count, avg predicted rating (1 dp), avg risk score (2 dp), sorted by avg risk score descending
    - If data unavailable, show message instructing user to run prediction pipeline
    - Axis titles and visible tick labels on Plotly charts
    - _Requirements: 4.1, 4.2, 4.3, 13.2_

- [x] 4. Model Confidence page
  - [x] 4.1 Create `src/dashboard/pages/model_confidence.py` with plain-English explanation section
    - Implement `render()` entry point
    - Implement `_render_plain_english_section()` with title "How confident are we?"
    - Describe prediction intervals as "range of likely future ratings" — narrower means more confident
    - Include "When to trust / when to be skeptical" guide: <3 inspections, age >80 years, culverts, sudden changes >2 points
    - Use no statistical jargon (no "standard deviation", "p-value", "confidence level")
    - Display disclaimer component
    - _Requirements: 9.1, 9.2, 9.3, 13.4_

  - [x] 4.2 Implement confidence visualizations in `model_confidence.py`
    - Implement `_render_confidence_histogram()` showing interval width distribution with minimum 10 bins using Plotly
    - Implement `_compute_interval_widths()` returning valid widths and count of omitted bridges
    - Implement `_render_trust_indicators()` with plain-language tiers: "High Accuracy" (MAE<0.5), "Moderate Accuracy" (0.5-1.0), "Low Accuracy" (>1.0)
    - Implement `_render_reasonableness_checks()` labeling "Pass" (|change|<=2) or "Flag" (|change|>2)
    - Axis titles and tick labels on histogram
    - _Requirements: 10.1, 10.2, 10.3, 10.4, 13.2_

- [x] 5. About & Methodology page
  - [x] 5.1 Create `src/dashboard/pages/about_methodology.py`
    - Implement `render()` entry point
    - Retain existing narrative content (problem context, approach, key findings) from current Narrative & Story page
    - Add Risk Score Formula section listing 6 components with weights and one-sentence descriptions
    - Add Known Limitations section (limited history, no catastrophic prediction, accuracy bounds, engineering review required, Delaware-only scope)
    - Add "How This Could Evolve" section (pipeline automation, DelDOT integration, asset type expansion, real-time sensors)
    - Display disclaimer component
    - _Requirements: 11.1, 11.2, 11.3, 11.4, 13.4_

- [x] 6. Bridge Explorer enhancements
  - [x] 6.1 Add condition comparison section to `bridge_explorer.py`
    - Implement `_render_condition_comparison()` showing side-by-side current vs predicted rating with condition class labels (Good/Fair/Poor)
    - Implement `_compute_direction_arrow()` returning arrow, color, and label based on threshold of 0.1
    - Handle unavailable current rating: show only predicted + info message
    - _Requirements: 5.1, 5.2, 5.3_

  - [x] 6.2 Add SHAP feature importance chart to `bridge_explorer.py`
    - Implement `_render_shap_chart()` showing horizontal bar chart of top 5 features
    - Implement `_get_bridge_shap_top5()` looking up per-bridge SHAP values by observation ID
    - Implement `_get_global_top5()` extracting from feature_importance.json regression key
    - Color-code bars by contribution direction (positive vs negative SHAP)
    - Fall back to global importance with visible "Showing global feature importance" label when SHAP unavailable
    - Label bars with human-readable feature names (title case, spaces)
    - Axis label: "SHAP Value (impact on predicted rating)" for per-bridge, "Feature Importance" for global
    - _Requirements: 6.1, 6.2, 6.3, 6.4, 6.5_

  - [x] 6.3 Add risk score decomposition chart to `bridge_explorer.py`
    - Implement `_render_risk_decomposition()` showing horizontal stacked bar of 6 components
    - Implement `_compute_risk_components()` computing each component contribution with correct weights
    - Label each segment with component name and numeric value (1 dp)
    - Show total composite risk score adjacent to bar
    - Handle missing component values: show zero contribution with "default" indicator
    - Use Plotly with axis titles
    - _Requirements: 7.1, 7.2, 7.3, 7.4, 13.2_

  - [x] 6.4 Add historical trend sparkline to `bridge_explorer.py`
    - Implement `_render_sparkline()` showing line chart of historical ratings per bridge
    - x-axis: inspection years chronological, y-axis: rating fixed range [0, 9]
    - If fewer than 2 data points, show message instead of chart
    - Compact height (200px), minimal margins
    - _Requirements: 8.1, 8.2, 8.3_

  - [x] 6.5 Wire Bridge Explorer to use session state for pre-selection
    - Read `st.session_state["selected_bridge"]` to pre-select bridge on page load
    - Integrate all new sections (condition comparison, SHAP, risk decomposition, sparkline) into the existing render flow
    - Load SHAP and feature importance data via new loader functions
    - _Requirements: 3.5, 12.1_

- [x] 7. App navigation restructure
  - [x] 7.1 Update `app.py` navigation to new 7-page structure
    - Replace pages dict with new order: Maintenance Priority, Bridge Explorer, Historical Trends, Geographic View, Model Confidence, Scenario Simulator, About & Methodology
    - Import new page modules (priority_dashboard, model_confidence, about_methodology)
    - Remove imports for network_overview, model_validation, narrative
    - Default landing page: Maintenance Priority
    - Support `st.session_state["navigate_to"]` for programmatic navigation from priority table
    - Clear navigation state after use
    - _Requirements: 1.1, 1.2, 1.3, 1.4, 1.5_

- [x] 8. Checkpoint - Ensure all pages render
  - Ensure all tests pass, ask the user if questions arise.

- [ ] 9. Property-based tests
  - [ ]* 9.1 Write property test for tier count consistency
    - **Property 1: Tier Count Consistency**
    - **Validates: Requirements 2.3**
    - File: `tests/dashboard/test_priority_properties.py`
    - For any set of bridge data with valid priority_tier values, sum of tier counts must equal total bridge count
    - Use Hypothesis strategies to generate random tier assignments

  - [ ]* 9.2 Write property test for risk score decomposition
    - **Property 2: Risk Score Decomposition Sums to Total**
    - **Validates: Requirements 7.1, 7.4**
    - File: `tests/dashboard/test_risk_decomposition_properties.py`
    - For any valid bridge data row, sum of 6 weighted contributions must equal composite risk score (tolerance 1e-9)
    - Use Hypothesis to generate ratings [0-9], probabilities [0-1], condition classes

  - [ ]* 9.3 Write property test for directional arrow correctness
    - **Property 3: Directional Arrow Correctness**
    - **Validates: Requirements 5.2**
    - File: `tests/dashboard/test_bridge_explorer_properties.py`
    - For any (current, predicted) pair in [0,9], arrow direction matches threshold logic at ±0.1

  - [ ]* 9.4 Write property test for priority table sort order
    - **Property 4: Priority Table Default Sort Order**
    - **Validates: Requirements 3.2**
    - File: `tests/dashboard/test_priority_properties.py`
    - For any non-empty bridge set, Rank is monotonically increasing and risk_score is monotonically non-increasing

  - [ ]* 9.5 Write property test for SHAP fallback
    - **Property 5: SHAP Chart Falls Back Gracefully**
    - **Validates: Requirements 6.3**
    - File: `tests/dashboard/test_bridge_explorer_properties.py`
    - When SHAP values unavailable for an observation, function returns global top 5 with fallback indicator True

  - [ ]* 9.6 Write property test for interval width computation
    - **Property 6: Interval Width Confidence Computation**
    - **Validates: Requirements 10.1**
    - File: `tests/dashboard/test_model_confidence_properties.py`
    - For valid interval bounds (upper >= lower), width equals upper - lower and is non-negative

  - [ ]* 9.7 Write property test for reasonableness check
    - **Property 7: Reasonableness Check Classification**
    - **Validates: Requirements 10.3**
    - File: `tests/dashboard/test_model_confidence_properties.py`
    - For any predicted and last_known rating, label is "Pass" when |diff|<=2.0, "Flag" otherwise

  - [ ]* 9.8 Write property test for feature name formatting
    - **Property 8: Feature Name Formatting Round-Trip Consistency**
    - **Validates: Requirements 6.4**
    - File: `tests/dashboard/test_bridge_explorer_properties.py`
    - For any snake_case string (lowercase + digits + underscores), formatted name has no underscores and lowercased re-underscored version equals original

- [ ] 10. Unit and integration tests
  - [ ]* 10.1 Write unit tests for new data loader functions
    - File: `tests/dashboard/test_data_loaders.py`
    - Test `load_shap_values()` returns DataFrame, handles missing file, caching
    - Test `load_feature_importance()` returns dict, handles missing file, caching
    - _Requirements: 12.2, 12.3, 12.4_

  - [ ]* 10.2 Write integration/smoke tests for page rendering
    - File: `tests/dashboard/test_page_integration.py`
    - Test navigation ordering: exactly 7 pages in specified order
    - Test each page's `render()` runs without exception given synthetic data
    - Test bridge click-through sets session state correctly
    - _Requirements: 1.1, 1.5_

- [x] 11. Final checkpoint - Ensure all tests pass
  - Ensure all tests pass, ask the user if questions arise.

## Notes

- Tasks marked with `*` are optional and can be skipped for faster MVP
- Each task references specific requirements for traceability
- Checkpoints ensure incremental validation
- Property tests validate universal correctness properties from the design document
- Unit tests validate specific examples and edge cases
- All new pages must display the existing disclaimer component (Req 13.4)
- All Plotly charts must include axis titles and visible tick labels (Req 13.2)
- Color coding must always be accompanied by text labels for accessibility (Req 13.3)
- Existing pages (Historical Trends, Scenario Simulator, Geographic View) are NOT modified

## Task Dependency Graph

```json
{
  "waves": [
    { "id": 0, "tasks": ["1.1", "1.2", "2.1"] },
    { "id": 1, "tasks": ["3.1", "4.1", "5.1"] },
    { "id": 2, "tasks": ["3.2", "3.3", "4.2", "6.1"] },
    { "id": 3, "tasks": ["6.2", "6.3", "6.4"] },
    { "id": 4, "tasks": ["6.5", "7.1"] },
    { "id": 5, "tasks": ["9.1", "9.2", "9.3", "9.4", "9.6", "9.7", "9.8"] },
    { "id": 6, "tasks": ["9.5", "10.1", "10.2"] }
  ]
}
```
