# Tools and Resources

This document lists all external libraries, tools, AI assistance, and resources used in developing this solution (Challenge Rule #8).

## Programming Language

| Tool | Version | Purpose |
|------|---------|---------|
| Python | 3.10+ | Primary development language |

## Core Machine Learning Libraries

| Library | Version | Purpose |
|---------|---------|---------|
| LightGBM | >= 4.3.0 | Primary gradient-boosted tree model (regression and classification) |
| XGBoost | >= 2.0.3 | Secondary gradient-boosted tree model for ensemble diversity |
| scikit-survival | >= 0.23.0 | Random Survival Forest for time-to-condition-class-change modeling |
| scikit-learn | >= 1.4.0 | GroupKFold splitting, isotonic calibration, preprocessing, metrics |
| SHAP | >= 0.45.0 | TreeExplainer for model explainability and feature importance |

## Data Processing Libraries

| Library | Version | Purpose |
|---------|---------|---------|
| pandas | >= 2.2.0 | Data manipulation, joins, aggregation, time series operations |
| NumPy | >= 1.26.0 | Numerical computation, array operations |
| SciPy | >= 1.12.0 | Statistical functions, normalization utilities |
| PyArrow | >= 15.0.0 | Parquet file I/O for intermediate artifacts |
| PyYAML | >= 6.0.1 | Configuration file parsing |

## Visualization Libraries

| Library | Version | Purpose |
|---------|---------|---------|
| Matplotlib | >= 3.8.0 | Static plots, SHAP visualizations |
| Seaborn | >= 0.13.0 | Statistical visualizations, heatmaps |
| Plotly | >= 5.18.0 | Interactive charts in dashboard |
| Streamlit | >= 1.32.0 | Interactive decision-support dashboard |

## Model Persistence

| Library | Version | Purpose |
|---------|---------|---------|
| joblib | >= 1.3.0 | Model serialization/deserialization |

## Cloud Services

| Service | Purpose |
|---------|---------|
| AWS S3 | Data and artifact storage |
| AWS SageMaker | Model training infrastructure |
| AWS App Runner | Dashboard hosting |
| AWS ECR | Container registry |
| AWS CloudWatch | Monitoring and logging |
| boto3 >= 1.34.0 | AWS SDK for Python |

## Development and Testing Tools

| Tool | Version | Purpose |
|------|---------|---------|
| pytest | >= 8.0.0 | Test framework for unit and integration tests |
| pytest-cov | >= 4.1.0 | Code coverage measurement |
| Hypothesis | >= 6.98.0 | Property-based testing framework |
| ruff | >= 0.3.0 | Python linter (fast, covers flake8/isort rules) |
| mypy | >= 1.8.0 | Static type checking |

## Build and Deployment Tools

| Tool | Purpose |
|------|---------|
| Make (GNU Make) | Pipeline orchestration and reproducibility |
| Docker | Containerized execution environment |
| pip / setuptools | Package management and installation |
| GitHub Actions | CI/CD (linting, type-checking, testing) |

## Data Sources

| Source | Usage |
|--------|-------|
| Delaware NBI Bridge Data (provided) | Primary training and test data |
| Bridge Data Dictionary (provided) | Categorical code mappings |

No external NBI, HPMS, Delaware Open Data, or equivalent source records were used to reconstruct withheld evaluation outcomes (per Challenge Rule #7).

## AI Tools and Assistance

| Tool | Usage |
|------|-------|
| AI coding assistant | Code generation assistance for pipeline development, feature engineering logic, test implementation, and documentation writing |

AI assistance was used as a development accelerator. All generated code was reviewed, tested, and validated against the challenge requirements. The AI did not have access to test labels or evaluation outcomes.

## References

- National Bridge Inspection Standards (NBIS) — Federal Highway Administration
- NBI Coding Guide — condition rating definitions and scales
- SHAP documentation — Lundberg & Lee (2017) "A Unified Approach to Interpreting Model Predictions"
- LightGBM documentation — Ke et al. (2017) "LightGBM: A Highly Efficient Gradient Boosting Decision Tree"
- XGBoost documentation — Chen & Guestrin (2016) "XGBoost: A Scalable Tree Boosting System"
