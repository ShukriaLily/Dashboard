# Predictive Bridge Inspection Maintenance System

A machine learning system that predicts bridge deterioration and supports proactive inspection prioritization for Delaware NBI bridge infrastructure.

## Problem Statement

Delaware's bridge inventory requires regular inspection to maintain safety and plan maintenance. This system predicts:

1. **Next Lowest Applicable Rating** (regression, 0-9 NBI scale) for each bridge at its next inspection
2. **Deterioration Probability** (classification) whether a bridge's condition will decline

Predictions are **decision-support outputs** for inspection planning. They do not declare bridges safe or unsafe and require human review.

## Architecture

```mermaid
flowchart TD
    subgraph Data Layer
        A[bridge_inspection_history.csv] --> B[DataCleaner]
        A2[bridge_inventory.csv] --> B
        C[bridge_training_labels.csv] --> D[Label Joiner]
        E[bridge_test_observations.csv] --> F[Test Joiner]
    end

    subgraph Feature Layer
        B --> G[FeatureEngine]
        G --> G2[GeographicFeatureEngine]
        G --> H[Engineered Features]
        G2 --> H
    end

    subgraph Model Layer
        H --> D
        D --> I[GroupKFold Split by Bridge]
        I --> J[LightGBM Regressor]
        I --> K[XGBoost Regressor]
        I --> L[Survival Forest]
        I --> M[LightGBM Classifier]
        I --> N[XGBoost Classifier]
        J --> O[Ensemble Regressor]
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

    subgraph Explainability
        R --> T[SHAP Explainer]
        S --> T
        T --> U[Feature Importance]
    end

    subgraph Prioritization
        R --> V[Risk Scorer]
        S --> V
        V --> W[Prioritized Bridges]
        V --> X[Scenario Simulator]
    end

    subgraph Presentation
        W --> Y[Streamlit Dashboard]
        U --> Y
        X --> Y
    end
```

## Quick Start

### Prerequisites

- Python 3.10+
- pip or conda

### Setup

```bash
# Clone and install
git clone <repository-url>
cd Predictive_Asset_Maintenance

# Create virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate

# Install dependencies
make setup
```

### Run Entire Pipeline

```bash
# Execute full pipeline: data cleaning → features → training → prediction → evaluation
make all
```

This single command reproduces all results from raw data through final predictions.

### Individual Steps

```bash
make data        # Clean and preprocess raw bridge data
make features    # Engineer longitudinal and interaction features
make train       # Train LightGBM, XGBoost, and survival models
make predict     # Generate ensemble predictions for 875 test observations
make evaluate    # Compute SHAP explanations and feature importance
make dashboard   # Launch interactive Streamlit dashboard
make test        # Run unit, property-based, and integration tests
make lint        # Run ruff linter and mypy type checker
```

### Docker

```bash
make docker-build   # Build reproducible Docker image
make docker-run     # Run pipeline in container (exposes dashboard on port 8501)
```

## Project Structure

```
Predictive_Asset_Maintenance/
├── bridge_track/               # Raw bridge data (CSV files)
│   ├── bridge_inspection_history.csv
│   ├── bridge_inventory.csv
│   ├── bridge_training_labels.csv
│   ├── bridge_test_observations.csv
│   └── bridge_data_dictionary.xlsx
├── src/
│   ├── data_cleaner.py         # Data ingestion and cleaning pipeline
│   ├── feature_engine.py       # Longitudinal and geographic features
│   ├── explainer.py            # SHAP-based model explainability
│   ├── prioritization.py       # Risk scoring and bridge ranking
│   ├── scenario_simulator.py   # What-if analysis for deferred inspections
│   ├── models/
│   │   ├── regression.py       # LightGBM + XGBoost regressors
│   │   ├── classification.py   # LightGBM + XGBoost classifiers
│   │   ├── survival.py         # Random Survival Forest
│   │   ├── ensemble.py         # Weighted ensemble combiner
│   │   ├── split.py            # GroupKFold train/validation split
│   │   └── evaluation.py       # Metrics computation
│   └── dashboard/
│       └── app.py              # Streamlit multi-page dashboard
├── tests/
│   ├── unit/                   # Unit tests per component
│   ├── property/               # Hypothesis property-based tests
│   └── integration/            # End-to-end pipeline tests
├── configs/                    # YAML configuration files
│   ├── cleaning.yaml
│   ├── features.yaml
│   ├── model_regression.yaml
│   ├── model_classification.yaml
│   └── prioritization.yaml
├── outputs/
│   ├── predictions/            # Final prediction CSVs
│   ├── reports/                # Training reports, feature importance
│   └── artifacts/              # Cleaned data, models, SHAP values
├── docs/
│   ├── methodology.md          # Technical methodology details
│   ├── limitations.md          # Model limitations and caveats
│   ├── delaware_adoption.md    # Statewide adoption roadmap
│   ├── tools_and_resources.md  # Libraries and AI tools used
│   └── assumptions.md          # Data and modeling assumptions
├── notebooks/                  # Exploratory and analysis notebooks
├── Dockerfile                  # Reproducible containerized execution
├── Makefile                    # All pipeline commands
├── pyproject.toml              # Python project configuration
└── CHALLENGE_RULES.md          # Competition rules and guardrails
```

## Key Results

- **875 test predictions** generated for all bridge observations in `bridge_test_observations.csv`
- **Ensemble model** combining LightGBM + XGBoost with inverse-RMSE weighting
- **Prediction intervals** via quantile regression (10th/90th percentile)
- **Calibrated probabilities** for deterioration classification via isotonic regression
- **Risk-based prioritization** with Critical/High/Medium/Low tiers
- **Scenario simulation** projecting outcomes of deferred inspections

## Outputs

| File | Description |
|------|-------------|
| `outputs/predictions/bridge_predictions.csv` | 875-row submission with predicted ratings and probabilities |
| `outputs/predictions/prioritized_bridges.csv` | Risk-ranked bridges with priority tiers |
| `outputs/reports/training_report.json` | Model hyperparameters and validation metrics |
| `outputs/reports/feature_importance.json` | Global SHAP feature importance rankings |
| `outputs/artifacts/` | Cleaned data, trained models, SHAP values |

## Reproducibility

The entire pipeline is reproducible from raw data:

```bash
make all
```

This executes: `setup` → `data` → `features` → `train` → `predict` → `evaluate`

All random seeds are fixed (`random_seed: 42`) and configurations are version-controlled in `configs/`.

The Docker image provides a fully isolated environment:

```bash
make docker-build && make docker-run
```

## Documentation

- [Methodology](docs/methodology.md) — Data cleaning, feature engineering, model selection, and ensemble design
- [Limitations](docs/limitations.md) — Known constraints and conditions of unreliability
- [Delaware Adoption](docs/delaware_adoption.md) — Phased roadmap for statewide deployment
- [Tools & Resources](docs/tools_and_resources.md) — External libraries and AI assistance
- [Assumptions](docs/assumptions.md) — Temporal ordering, leakage prevention, split rationale

## Disclaimer

Predictions are decision-support outputs for inspection and maintenance planning. They do not declare bridges safe or unsafe, predict structural collapse, or automatically schedule maintenance. All predictions require human expert review before action.
