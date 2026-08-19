# Demo Walkthrough

## Overview

This document defines the ordered Demo Path through the Predictive Asset Maintenance dashboard. The sequence presents the problem, then the approach, then the findings, then the recommended action — designed for a live audience or a recorded walkthrough.

**Expected total elapsed time: 10 minutes.**

---

## Ordered View Sequence

| Step | View | Time | Action | Expected Observation |
| --- | --- | --- | --- | --- |
| 1 | Executive Summary | 1 min | Read the tier counts for both asset classes and the combined finding | Per-tier asset counts across bridges and pavement; the single most actionable finding stated in plain language |
| 2 | Bridge Explorer | 2 min | Select a bridge; inspect its prediction and interval | The selected bridge shows a predicted next rating with a 90% prediction interval, deterioration probability, and top contributing factors |
| 3 | Pavement Explorer | 2 min | Select a pavement segment; inspect IRI history and prediction | The selected segment shows current IRI, predicted next IRI with a 90% prediction interval, and IRI condition class transitions |
| 4 | Model Validation | 2 min | Review R-squared, MAE, RMSE, and interval coverage for both asset classes | Pavement regression MAE of 6.665 beats the persistence baseline of 6.993; bridge RMSE of 0.62; PR-AUC of 0.342 exceeds the 0.0337 class prevalence |
| 5 | Pavement Priority | 1 min | Filter the priority list by Critical tier | Critical-tier segments surface with the highest risk scores and predicted IRI values exceeding the Poor threshold of 170 |
| 6 | Maintenance Priority | 1 min | Review the bridge priority list | Critical and High tier bridges ranked by composite risk score; filterable by county and tier |
| 7 | About & Methodology | 1 min | Review limitations and the no-safety-determination statement | The page states that predictions are decision-support aids for inspection prioritization and are not engineering safety determinations |

**Total: 10 minutes**

Note: The Scenario Simulator presents the survival analysis output (deterioration probability trajectories under alternative scenarios) and is accessible from the sidebar at any point during the demo. The Cross-Asset Network view is reachable from the Executive Summary for audiences interested in functional-class corridor comparisons.

---

## Demo Narrative Arc

1. **The Problem** (Step 1): The Executive Summary states the system purpose and surfaces per-tier counts across both asset classes — Delaware maintains thousands of bridges and pavement segments, and the model identifies where risk concentrates.
2. **The Approach** (Steps 2–3): Bridge Explorer and Pavement Explorer show what the model predicts for individual assets, demonstrating that both asset classes are treated as first-class citizens with their own models.
3. **The Findings** (Step 4): Model Validation provides evidence that predictions are meaningful — not just plausible, but measurably better than naive baselines.
4. **The Recommended Action** (Steps 5–6): Priority views surface the assets most likely to deteriorate, giving maintenance planners a ranked action list.
5. **Responsible Use** (Step 7): Limitations and guardrails are stated explicitly, including the no-safety-determination statement.

---

## Accuracy Observations (Model Validation View)

The following observations are expected on the Model Validation view:

- **Pavement regression**: MAE of 6.665 beats the persistence baseline MAE of 6.993 (a 4.7% improvement), confirming the model adds value over predicting no change.
- **Bridge regression**: RMSE of 0.62 on the NBI 0–9 rating scale, with R-squared indicating the model explains a meaningful fraction of variance.
- **Bridge classification**: PR-AUC of 0.342 exceeds the positive-class prevalence of 0.0337 by an order of magnitude, demonstrating that the classifier ranks deteriorating bridges well above chance.
- **Interval coverage**: Reported empirical coverage versus the nominal 90% level for both asset classes, surfaced as a finding rather than hidden.

---

## Color Palette

**Selection method: Okabe-Ito colorblind-safe palette.**

The dashboard uses the Okabe-Ito categorical color palette, an 8-color palette designed to be distinguishable under deuteranopia (red-green, ~5% of males) and protanopia (red-green, ~1% of males). This palette was selected because:

- It maintains perceptual distinctness across the three most common forms of color vision deficiency.
- Every value conveyed through color is also conveyed through a text label (Requirement 12.5), so color is never the sole channel.
- The 8 colors provide sufficient differentiation for the tier categories (Critical, High, Medium, Low) and asset classes (bridge, pavement) used in the dashboard charts.

| Index | Color | Hex | Use |
| --- | --- | --- | --- |
| 1 | Black | #000000 | Text, axes |
| 2 | Orange | #E69F00 | High tier / warning |
| 3 | Sky blue | #56B4E9 | Low tier / informational |
| 4 | Bluish green | #009E73 | Good condition |
| 5 | Yellow | #F0E442 | Medium tier / caution |
| 6 | Blue | #0072B2 | Bridge asset class |
| 7 | Vermilion | #D55E00 | Critical tier / alert |
| 8 | Reddish purple | #CC79A7 | Pavement asset class |

---

## Additional Notes

- The Scenario Simulator provides access to the survival analysis output referenced in Requirement 12.2, showing how predicted deterioration probabilities shift under alternative scenarios. It is accessible from the sidebar at any point during the demo.
- If the Model Validation view is missing a metrics report file, it displays a message naming the absent file and the command that produces it, without entering an error state.
- The demo path can be shortened to 8 minutes by reducing the Bridge Explorer and Pavement Explorer steps to 1 minute each, covering both asset classes and the validation evidence in a tighter format.
