.PHONY: setup setup-locked data features train predict evaluate dashboard test lint docker-build docker-run deploy all clean pipeline pavement-load pavement-features pavement-train pavement-classify pavement-predict pavement-prioritize validate submission

setup:
	pip install -e .[dev]

setup-locked:
	python -m pip install -r requirements.lock.txt

data:
	python -m src.data_cleaner --inspections bridge_track/bridge_inspection_history.csv --inventory bridge_track/bridge_inventory.csv --labels bridge_track/bridge_training_labels.csv --test bridge_track/bridge_test_observations.csv

features:
	python -m src.feature_engine

train:
	python -m src.models.regression && python -m src.models.classification

predict:
	python -m src.models.ensemble

evaluate:
	python -m src.explainer

dashboard:
	streamlit run src/dashboard/app.py

test:
	python -m pytest tests/ --cov=src --cov-report=term-missing --cov-report=html -v

lint:
	ruff check src/ tests/ && mypy src/

docker-build:
	docker build -t predictive-asset-maintenance .

docker-run:
	docker run -p 8501:8501 predictive-asset-maintenance

deploy:
	@echo "Deploy steps here"

all: setup data features train predict evaluate

clean:
	rm -rf outputs/artifacts/* outputs/predictions/* outputs/reports/*

pipeline:
	python -m src.pipeline

pavement-load:
	python -m src.pavement.data_loader

pavement-features:
	python -m src.pavement.feature_engine

pavement-train:
	python -m src.pavement.models.regression

pavement-classify:
	python -m src.pavement.models.classification

pavement-predict:
	python -m src.pavement.predict

pavement-prioritize:
	python -m src.pavement.prioritization

validate:
	python -m src.models.validation_metrics --asset bridge && python -m src.models.validation_metrics --asset pavement

submission:
	python -m src.submission.build
