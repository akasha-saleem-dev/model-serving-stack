.PHONY: dev test lint cov bench serve docker clean
dev:
	pip install -e ".[dev]"
test:
	pytest -q
cov:
	pytest --cov=src/serving --cov-report=term-missing
lint:
	ruff check src tests benchmarks
bench:
	python benchmarks/batching_benchmark.py
serve:
	uvicorn serving.app:app --reload --port 8000
docker:
	docker compose up --build
clean:
	rm -rf .pytest_cache .ruff_cache htmlcov .coverage build dist *.egg-info
	find . -type d -name __pycache__ -exec rm -rf {} +
