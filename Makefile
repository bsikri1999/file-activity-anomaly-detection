.PHONY: install data train test lint serve docker mlflow

install:
	pip install -r requirements-dev.txt

data:
	PYTHONPATH=src python -m fad.data

train:
	PYTHONPATH=src python -m fad.train

test:
	pytest -q

lint:
	ruff check src tests && ruff format --check src tests

serve:
	PYTHONPATH=src uvicorn fad.api:app --reload

docker:
	docker build -t fad-api . && docker run -p 8000:8000 fad-api

mlflow:
	mlflow ui --backend-store-uri sqlite:///mlflow.db
