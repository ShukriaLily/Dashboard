# Predictive Asset Maintenance — Delaware DOT Decision-Support System

A machine learning system that predicts bridge deterioration and pavement roughness for Delaware transportation infrastructure, translating model outputs into actionable inspection priorities for both asset classes.

The system predicts:

1. **Next Lowest Applicable Rating** (regression, 0–9 NBI scale) for each bridge at its next inspection
2. **Bridge Deterioration Probability** (classification) whether a bridge's condition will decline
3. **Next IRI** (regression, continuous) for each pavement segment at its next measurement
4. **Pavement Deterioration Probability** (classification) whether IRI will increase by 10 or more

Predictions are **decision-support outputs** for inspection and maintenance planning. They do not declare assets safe or unsafe and require human expert review before action.

## Environment Setup

### Prerequisites

- Python 3.10+
- pip

### Installation

```bash
# Clone and enter the repository
git clone <repository-url>
cd Predictive_Asset_Maintenance

# Create virtual environment
python -m venv .venv
source .venv/bin/activate

# Install all dependencies (pinned versions)
make setup
```

## Running the Pipeline

The full reproducible pipeline for both asset classes runs with a single command:

```bash
make pipeline
```

This executes `python -m src.pipeline`, which runs data cleaning, feature engineering, splitting, model training, prediction, prioritization, model validation, and submission output generation for both bridges and pavement end-to-end.

Alternatively:

```bash
python -m src.pipeline
```

### Submission Outputs

The challenge submission files are produced by:

```bash
make submission
```

This runs `python -m src.submission.build` and writes the identifier-keyed prediction files to:

```
outputs/submission/pavement_predictions.csv   (45,126 rows keyed by pavement_observation_id)
outputs/submission/bridge_predictions.csv     (875 rows keyed by inspection_observation_id)
```

## Launching the Dashboard

```bash
streamlit run src/dashboard/app.py
```

The dashboard is a multi-page Streamlit application with 9 registered views covering both asset classes.

## Output Directories

| Directory | Contents |
|-----------|----------|
| `outputs/artifacts/` | Cleaned data tables, trained model files, feature parquets, SHAP values |
| `outputs/predictions/` | Per-asset prediction CSVs and prioritized work lists |
| `outputs/submission/` | Challenge submission files (`pavement_predictions.csv`, `bridge_predictions.csv`) |
| `outputs/reports/` | Training reports, feature manifests, split manifests, validation metrics, pipeline run log |

## Repository Layout

```
Predictive_Asset_Maintenance/
├── src/                    # All production source code
│   ├── pavement/           # Pavement asset class: loader, features, models, prediction, prioritization
│   ├── models/             # Shared and bridge model code: regression, classification, split, validation
│   ├── dashboard/          # Streamlit dashboard app and page modules
│   │   ├── app.py          # Entry point — 9-page navigation registry
│   │   ├── pages/          # Individual page modules
│   │   └── components/     # Reusable chart and UI components
│   ├── submission/         # Submission builder for challenge prediction files
│   ├── data_cleaner.py     # Bridge data ingestion and cleaning
│   ├── feature_engine.py   # Bridge longitudinal and geographic features
│   ├── explainer.py        # SHAP-based model explainability
│   ├── prioritization.py   # Bridge risk scoring and ranking
│   ├── predict.py          # Bridge prediction generation
│   ├── scenario_simulator.py # What-if analysis for deferred inspections
│   └── pipeline.py         # End-to-end pipeline orchestrator
├── configs/                # YAML configuration files (seeds, model params, thresholds)
├── tests/                  # Automated test suite
│   ├── unit/               # Unit tests per component
│   ├── property/           # Hypothesis property-based tests
│   └── integration/        # End-to-end pipeline tests
├── outputs/                # All generated outputs (gitignored contents)
│   ├── artifacts/          # Cleaned data, trained models, feature tables
│   ├── predictions/        # Prediction and prioritization CSVs
│   ├── submission/         # Challenge submission files
│   └── reports/            # Metrics, manifests, pipeline run log
├── bridge_track/           # Raw bridge source data (CSV, XLSX)
├── pavement_track/         # Raw pavement source data (CSV, XLSX)
├── docs/                   # Project documentation
│   ├── methodology.md      # Technical methodology details
│   ├── limitations.md      # Model limitations and caveats
│   ├── assumptions.md      # Data and modeling assumptions
│   ├── delaware_adoption.md # Statewide adoption roadmap
│   ├── tools_and_resources.md # Libraries and AI tools used
│   ├── validation_summary.md # Model validation evidence
│   └── cloud_learnings.md  # Cloud platform learnings
├── .github/workflows/      # CI pipeline (lint + test on every push/PR)
├── Makefile                # All pipeline and utility commands
├── Dockerfile              # Reproducible containerized execution
├── pyproject.toml          # Python project configuration and dependencies
├── CHALLENGE_RULES.md      # Competition rules and guardrails
└── NotebookAPavement.ipynb # Exploratory reference (see note below)
```

## Notebook Disclaimer

`NotebookAPavement.ipynb` is **exploratory reference material** that contains machine-specific absolute paths. It is not part of the reproducible pipeline. The reproducible pipeline runs from `src/` via `make pipeline` or `python -m src.pipeline`.

## Individual Pipeline Steps

```bash
make data               # Clean bridge data
make features           # Engineer bridge features
make train              # Train bridge models
make predict            # Generate bridge predictions
make evaluate           # Compute SHAP explanations

make pavement-load      # Load and verify pavement data
make pavement-features  # Engineer pavement features
make pavement-train     # Train IRI regressor
make pavement-classify  # Train deterioration classifier
make pavement-predict   # Generate pavement predictions
make pavement-prioritize # Score and rank pavement segments

make validate           # Compute validation metrics for both asset classes
make submission         # Build challenge submission files

make test               # Run full test suite
make lint               # Run ruff linter and mypy type checker
make dashboard          # Launch Streamlit dashboard
```

## Dashboard Page Module Resolution

The `src/dashboard/pages/` directory contains modules beyond the 9 currently registered in `app.py`. The table below states the status of each unregistered module so a reviewer can determine the status of every file.

| Module | Status | Notes |
|--------|--------|-------|
| `model_validation.py` | **Registered at P1 (task 13)** | Will be added to the navigation when the Model Validation View is implemented. |
| `network_overview.py` | **Retained, superseded** | Superseded by the Executive_Summary_View (Requirement 10). Kept as reference for the cross-asset comparison approach. |
| `narrative.py` | **Retained, superseded** | Superseded by `docs/demo_walkthrough.md` plus the Executive_Summary_View. This module predates and is unrelated to `src/bedrock/narrative.py` (the Bedrock narrative generator). |

## Key Results

- **45,126 pavement predictions** for all observations in `pavement_test_observations.csv`
- **875 bridge predictions** for all observations in `bridge_test_observations.csv`
- **Huber regression** (LightGBM, alpha=25) for next-IRI with quantile prediction intervals
- **Ensemble model** (LightGBM + XGBoost) for bridge rating prediction with quantile intervals
- **Calibrated probabilities** for deterioration classification in both asset classes
- **Risk-based prioritization** with Critical/High/Medium/Low tiers for bridges and pavement

## Docker

```bash
make docker-build   # Build reproducible Docker image
make docker-run     # Run pipeline in container (exposes dashboard on port 8501)
```

## Documentation

- [Methodology](docs/methodology.md) — Data cleaning, feature engineering, model selection, and ensemble design
- [Limitations](docs/limitations.md) — Known constraints and conditions of unreliability
- [Assumptions](docs/assumptions.md) — Temporal ordering, leakage prevention, split rationale
- [Delaware Adoption](docs/delaware_adoption.md) — Phased roadmap for statewide deployment
- [Tools & Resources](docs/tools_and_resources.md) — External libraries and AI assistance
- [Validation Summary](docs/validation_summary.md) — Model validation evidence

## Disclaimer

Predictions are decision-support outputs for inspection and maintenance planning. They do not declare assets safe or unsafe, predict structural collapse, or automatically schedule maintenance. All predictions require human expert review before action.
