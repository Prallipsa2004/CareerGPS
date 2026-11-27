.PHONY: install data eval test lint dev web build docker
install:
	pip install -e ".[dev]" && cd frontend && npm install
data:
	python -m careergps.pipeline.build
eval:
	python scripts/evaluate.py --save-model
test:
	python -m pytest -q
lint:
	ruff check src tests scripts && cd frontend && npm run lint
dev:
	uvicorn careergps.api.main:app --reload --port 8000
web:
	cd frontend && npm run dev
build:
	cd frontend && npm run build
docker:
	docker build -t careergps .
