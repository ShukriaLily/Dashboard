# Requirements Document

## Introduction

Revamp the existing Streamlit bridge deterioration prediction dashboard to center it around five key questions that DelDOT (Delaware Department of Transportation) users need answered: Which assets need attention first? What is their current condition? What is the predicted future condition? How confident is the model? What factors contributed to the prediction? The revamp restructures navigation, replaces or enhances four pages, and keeps three pages untouched (Historical Trends, Scenario Simulator, Geographic View). All backend code, models, and data pipelines remain unchanged.

## Glossary

- **Dashboard**: The Streamlit web application (`src/dashboard/app.py`) that visualizes bridge prediction data for DelDOT users.
- **Maintenance_Priority_Page**: The new landing page replacing Network Overview, centered on a ranked, filterable table of bridges ordered by risk score.
- **Bridge_Explorer_Page**: The enhanced single-bridge detail page with side-by-side condition comparison, SHAP chart, and risk decomposition.
- **Model_Confidence_Page**: The page replacing Model Validation, reframed to explain prediction confidence in plain English.
- **About_Methodology_Page**: The page replacing Narrative & Story, expanded with methodology details, limitations, and future vision.
- **Risk_Score**: A composite score computed in `src/prioritization.py` with weighted components: predicted rating severity (0.25), deterioration probability (0.30), condition severity (0.15), traffic volume (0.10), survival hazard (0.10), geographic cluster factor (0.10).
- **Priority_Tier**: One of four categories (Critical, High, Medium, Low) derived from the risk score that classifies bridge maintenance urgency.
- **Confidence_Interval**: The prediction interval defined by `prediction_interval_lower` and `prediction_interval_upper` columns, representing model uncertainty bounds.
- **SHAP_Values**: Shapley Additive Explanations stored in `outputs/artifacts/shap_values.parquet`, quantifying each feature's contribution to individual predictions.
- **KPI_Banner**: A row of summary metrics displayed at the top of a page using Streamlit metric widgets.
- **Interval_Width**: The difference between `prediction_interval_upper` and `prediction_interval_lower`, used as a proxy for prediction confidence.

## Requirements

### Requirement 1: Navigation Restructure

**User Story:** As a DelDOT dashboard user, I want a navigation structure organized around my decision-making workflow, so that I can quickly find answers to my key maintenance questions.

#### Acceptance Criteria

1. THE Dashboard SHALL display a sidebar navigation with exactly seven pages in this order: Maintenance Priority, Bridge Explorer, Historical Trends, Geographic View, Model Confidence, Scenario Simulator, About & Methodology.
2. WHEN the Dashboard loads, THE Dashboard SHALL display the Maintenance Priority page as the default landing page.
3. THE Dashboard SHALL NOT display the Network Overview, Model Validation, or Narrative & Story pages in navigation.
4. THE Dashboard SHALL retain the Historical Trends, Scenario Simulator, and Geographic View pages with their existing data displays, filters, and interactive controls unchanged.
5. WHEN a user selects a navigation item, THE Dashboard SHALL render the corresponding page content without displaying an error state.

### Requirement 2: Maintenance Priority Page — KPI Banner

**User Story:** As a DelDOT maintenance planner, I want to see a high-level summary of network health at a glance, so that I can quickly assess overall bridge portfolio status.

#### Acceptance Criteria

1. THE Maintenance_Priority_Page SHALL display a KPI banner showing total bridge count, count of Critical-tier bridges, count of High-tier bridges, count of Medium-tier bridges, count of Low-tier bridges, and average network predicted rating rounded to 1 decimal place.
2. THE Maintenance_Priority_Page SHALL color-code tier counts using red for Critical, orange for High, yellow for Medium, and green for Low.
3. THE Maintenance_Priority_Page SHALL ensure the sum of Critical, High, Medium, and Low tier counts equals the displayed total bridge count.
4. IF the underlying prediction data is unavailable or fails to load, THEN THE Maintenance_Priority_Page SHALL display a message indicating that KPI data is currently unavailable instead of showing partial or zero values.

### Requirement 3: Maintenance Priority Page — Priority Table

**User Story:** As a DelDOT maintenance planner, I want a sortable, filterable table of all bridges ranked by risk score, so that I can identify which assets need attention first.

#### Acceptance Criteria

1. THE Maintenance_Priority_Page SHALL display a table with columns: Rank, Bridge ID, Current Rating, Predicted Rating, Change, Deterioration Probability, Confidence (interval width), Risk Score, Priority Tier, County, and Top Factor.
2. THE Maintenance_Priority_Page SHALL sort the table by Risk Score in descending order by default, assigning Rank values starting from 1 for the highest-risk bridge.
3. THE Maintenance_Priority_Page SHALL color-code each table row background by Priority Tier: red (#d32f2f) for Critical, orange (#f57c00) for High, yellow (#fbc02d) for Medium, green (#388e3c) for Low, with text labels visible alongside each color.
4. THE Maintenance_Priority_Page SHALL provide quick filter controls for county, priority tier, and condition class, updating the displayed table rows within the same page without a full page reload.
5. WHEN a user clicks a Bridge ID in the table, THE Maintenance_Priority_Page SHALL navigate the dashboard to the Bridge Explorer page with that bridge pre-selected.
6. IF the filtered result set is empty, THEN THE Maintenance_Priority_Page SHALL display a message indicating no bridges match the current filter criteria.

### Requirement 4: Maintenance Priority Page — Secondary Visualizations

**User Story:** As a DelDOT executive, I want to see the predicted rating distribution and county summary alongside the priority table, so that I can understand network-wide patterns.

#### Acceptance Criteria

1. THE Maintenance_Priority_Page SHALL display a predicted rating distribution histogram below the priority table, with one bin per integer rating value from 0 to 9, where each bin shows the count of bridges whose predicted next rating rounds to that integer.
2. THE Maintenance_Priority_Page SHALL display a county summary table below the histogram showing, for each county: bridge count, average predicted rating rounded to 1 decimal place, and average risk score rounded to 2 decimal places, sorted by average risk score in descending order.
3. IF prediction data is unavailable or fails to load, THEN THE Maintenance_Priority_Page SHALL display an informational message indicating that visualization data is not yet available and instructing the user to run the prediction pipeline first.

### Requirement 5: Bridge Explorer — Condition Comparison

**User Story:** As a bridge engineer, I want to see the current condition and predicted future condition side-by-side with a directional indicator, so that I can quickly understand whether a bridge is expected to improve or deteriorate.

#### Acceptance Criteria

1. THE Bridge_Explorer_Page SHALL display a side-by-side comparison showing the current condition rating (from `lowest_applicable_rating`) and the predicted next rating (from `predicted_next_rating`), each with its corresponding condition class label (Good, Fair, or Poor).
2. THE Bridge_Explorer_Page SHALL display a directional arrow between the current and predicted ratings: a downward red arrow when predicted rating is lower than current rating by more than 0.1, an upward green arrow when predicted rating is higher than current rating by more than 0.1, and a horizontal gray arrow when the absolute difference is 0.1 or less.
3. IF the current condition rating (`lowest_applicable_rating`) is not available for the selected bridge, THEN THE Bridge_Explorer_Page SHALL display only the predicted rating and a message indicating the current rating is unavailable for comparison.

### Requirement 6: Bridge Explorer — SHAP Feature Importance Chart

**User Story:** As a bridge engineer, I want to see which factors most influenced the prediction for a selected bridge, so that I can understand the model reasoning and validate it against domain knowledge.

#### Acceptance Criteria

1. THE Bridge_Explorer_Page SHALL display a horizontal bar chart showing the top 5 contributing features for the selected bridge, sorted by absolute SHAP value in descending order (largest contribution at the top).
2. WHEN SHAP values are available in `shap_values.parquet` for the selected bridge, THE Bridge_Explorer_Page SHALL use per-bridge SHAP values to populate the feature importance chart, color-coding bars to indicate contribution direction (positive contribution pushing the predicted rating higher versus negative contribution pushing it lower).
3. IF SHAP values are not available for the selected bridge, THEN THE Bridge_Explorer_Page SHALL fall back to displaying the top 5 global feature importances from `feature_importance.json` and SHALL display a visible label indicating that global importance is shown instead of bridge-specific explanations.
4. THE Bridge_Explorer_Page SHALL label each bar with the human-readable feature name (spaces replacing underscores, title case).
5. THE Bridge_Explorer_Page SHALL label the horizontal axis of the feature importance chart with "SHAP Value (impact on predicted rating)" when displaying per-bridge values, or "Feature Importance" when displaying global importance.

### Requirement 7: Bridge Explorer — Risk Score Decomposition

**User Story:** As a maintenance planner, I want to see how the composite risk score breaks down into its weighted components, so that I can understand what drives prioritization.

#### Acceptance Criteria

1. WHEN a bridge is selected in the Bridge_Explorer_Page, THE Bridge_Explorer_Page SHALL display a horizontal stacked bar chart showing the six risk score components: predicted rating severity (weight 0.25), deterioration probability (weight 0.30), condition severity (weight 0.15), traffic volume (weight 0.10), survival hazard (weight 0.10), and geographic cluster factor (weight 0.10), where the total bar length represents the composite risk score.
2. THE Bridge_Explorer_Page SHALL label each segment with its component name and numeric contribution value rounded to one decimal place.
3. IF a risk score component value is not available for the selected bridge, THEN THE Bridge_Explorer_Page SHALL display that segment with a contribution of zero and indicate it uses the default value.
4. THE Bridge_Explorer_Page SHALL display the total composite risk score as a numeric value adjacent to the stacked bar chart.

### Requirement 8: Bridge Explorer — Historical Trend Sparkline

**User Story:** As a bridge engineer, I want to see a compact historical trend of a bridge's condition ratings inline, so that I can quickly understand its deterioration trajectory without navigating to another page.

#### Acceptance Criteria

1. THE Bridge_Explorer_Page SHALL display a sparkline chart showing the selected bridge's historical lowest applicable ratings across inspection years, with years on the x-axis in chronological order and ratings on the y-axis with a fixed range of 0 to 9.
2. WHEN historical inspection data is available for the selected bridge, THE Bridge_Explorer_Page SHALL plot one data point per inspection year from the inspection history, connected by lines.
3. IF fewer than two historical data points exist for the selected bridge, THEN THE Bridge_Explorer_Page SHALL display a message indicating insufficient history for trend visualization instead of the sparkline chart.

### Requirement 9: Model Confidence Page — Plain-English Explanation

**User Story:** As a non-technical DelDOT stakeholder, I want to understand what prediction confidence means in plain language, so that I can appropriately trust or question model outputs.

#### Acceptance Criteria

1. THE Model_Confidence_Page SHALL display a plain-English explanation section titled "How confident are we?" that describes what the prediction interval means: a range of likely future ratings for each bridge, where a narrower interval indicates higher confidence.
2. THE Model_Confidence_Page SHALL include a "When to trust / when to be skeptical" guide listing specific conditions that reduce reliability (bridges with fewer than 3 historical inspections, bridges with extreme age over 80 years, culvert-type structures, and bridges showing recent sudden rating changes of more than 2 points).
3. THE Model_Confidence_Page SHALL present all explanatory content using non-technical language without statistical jargon (no references to "standard deviation," "p-value," or "confidence level" percentages).

### Requirement 10: Model Confidence Page — Confidence Visualizations

**User Story:** As a DelDOT analyst, I want to see how confidence varies across the bridge portfolio, so that I can identify predictions that need additional review.

#### Acceptance Criteria

1. THE Model_Confidence_Page SHALL display a histogram showing the distribution of prediction interval widths (upper bound minus lower bound) across all bridges, with the x-axis labeled in rating-point units and a minimum of 10 histogram bins.
2. THE Model_Confidence_Page SHALL display validation accuracy as trust indicators using three plain-language tiers: "High Accuracy" when validation MAE is below 0.5, "Moderate Accuracy" when validation MAE is between 0.5 and 1.0, and "Low Accuracy" when validation MAE exceeds 1.0.
3. THE Model_Confidence_Page SHALL display reasonableness checks comparing each bridge's predicted rating change against its last known rating, labeling a prediction as "Pass" when the absolute predicted change is within 2 rating points and "Flag" otherwise.
4. IF prediction interval data is unavailable for one or more bridges, THEN THE Model_Confidence_Page SHALL exclude those bridges from the histogram and display a count of bridges omitted due to missing interval data.

### Requirement 11: About & Methodology Page — Content Expansion

**User Story:** As a DelDOT executive or auditor, I want to understand the full methodology, known limitations, and future roadmap, so that I can assess the system's maturity and plan for its evolution.

#### Acceptance Criteria

1. THE About_Methodology_Page SHALL retain the existing problem context, approach description, and key findings narrative sections from the current Narrative & Story page.
2. THE About_Methodology_Page SHALL include a Risk Score Formula section that lists each of the six components by name, displays its weight, and explains in one sentence what each component measures.
3. THE About_Methodology_Page SHALL include a Known Limitations section describing at minimum: limited historical data for some bridges, inability to predict sudden catastrophic events, model accuracy bounds (referencing validation RMSE/MAE), the requirement for professional engineering review, and geographic scope limited to Delaware.
4. THE About_Methodology_Page SHALL include a "How This Could Evolve" section covering at minimum: data pipeline automation for recurring inspections, integration with DelDOT asset management systems, expansion to pavement and other asset types, and incorporation of real-time sensor data.

### Requirement 12: Data Loading and Backend Preservation

**User Story:** As a developer maintaining this system, I want the dashboard revamp to use existing data loading functions and data structures, so that the backend remains stable and no pipeline changes are required.

#### Acceptance Criteria

1. THE Dashboard SHALL load all data using existing functions in `data_loader.py` without modifying their function signatures, return types, or caching decorators.
2. THE Dashboard SHALL load SHAP values from `outputs/artifacts/shap_values.parquet` using a new function added to `data_loader.py` that returns a `pd.DataFrame`, uses the `@st.cache_data` decorator, and follows the same error-handling pattern as existing loader functions.
3. THE Dashboard SHALL load feature importance from `outputs/reports/feature_importance.json` using a new function added to `data_loader.py` that returns a `dict`, uses the `@st.cache_data` decorator, and resolves the file path relative to `PROJECT_ROOT`.
4. IF a required data file is missing, THEN THE Dashboard SHALL display a visible inline message that names the missing file and identifies the pipeline step required to generate it, and SHALL return an empty data structure of the expected return type instead of raising an unhandled exception.
5. THE Dashboard SHALL not modify, rename, or remove any existing function in `data_loader.py`.

### Requirement 13: Visual Consistency and Accessibility

**User Story:** As a DelDOT user, I want consistent color coding and accessible design throughout the dashboard, so that I can quickly interpret information and use the tool regardless of visual ability.

#### Acceptance Criteria

1. THE Dashboard SHALL use a consistent color scheme for priority tiers across all pages and components (charts, tables, badges, and text labels): red (#d32f2f) for Critical, orange (#f57c00) for High, yellow (#fbc02d) for Medium, green (#388e3c) for Low.
2. THE Dashboard SHALL use Plotly charts with axis titles indicating the measured quantity and unit, and visible tick labels on both axes for all visualizations.
3. THE Dashboard SHALL not rely on color alone to convey priority tier information; each tier SHALL also be identified by its text label (Critical, High, Medium, Low) wherever color coding is displayed.
4. THE Dashboard SHALL display the existing disclaimer component on every page that shows prediction data.
5. WHEN a chart or visualization displays priority tier data, THE Dashboard SHALL apply the priority tier color scheme defined in criterion 1 to all corresponding data points and legend entries.
