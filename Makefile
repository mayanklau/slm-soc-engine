.PHONY: setup test run demo lint clean docker

setup:
	pip install -r requirements.txt

test:
	pytest tests/ -v --tb=short

run:
	uvicorn src.api.main:app --host 0.0.0.0 --port 8080 --reload

demo:
	python scripts/demo_pipeline.py

lint:
	ruff check src/ tests/
	ruff format --check src/ tests/

format:
	ruff format src/ tests/

docker-up:
	docker-compose up -d

docker-down:
	docker-compose down

clean:
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -name "*.pyc" -delete
	rm -rf .pytest_cache .ruff_cache
