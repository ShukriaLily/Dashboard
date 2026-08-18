# Challenge Rules and Guardrails

1. Predictions are decision-support outputs for inspection and maintenance prioritization and must not be represented as engineering safety determinations.

2. Models must not declare an asset safe or unsafe, predict structural collapse as a verified outcome, or automatically schedule maintenance.

3. Solutions must communicate important contributing factors and an appropriate indication of confidence or uncertainty with predictive outputs.

4. Teams must document their treatment of missing data, unusual values, assumptions, and potential sources of data leakage.

5. Model evaluation must use appropriate predictive metrics. Ordinary accuracy alone is not sufficient for evaluating imbalanced deterioration outcomes.

6. The final solution must provide a usable maintenance-prioritization or asset-health dashboard that supports human review and exploration of model results.

7. Teams may use public external datasets for feature enrichment where permitted. Teams may not retrieve later versions of NBI, HPMS, Delaware Open Data, or equivalent source records for the purpose of reconstructing withheld evaluation outcomes.

8. Teams must document external datasets, APIs, AI tools, models, and supplemental sources materially used in developing the solution. Sources containing withheld evaluation outcomes for challenge assets may not be used to obtain those outcomes.

9. Organizers may request source code, preprocessing steps, model artifacts, and a reproducible execution of the submitted solution when validating technical results.

10. Evaluation may include historical withheld outcomes and additional robustness or scenario-based tests. Predictive accuracy alone will not determine the overall quality of a solution.

11. Teams must document important limitations of their models and identify conditions under which predictions should receive additional human review.
