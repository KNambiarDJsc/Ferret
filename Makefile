.PHONY: install test lint format check-format build demo clean schemas

install:
	pip install -e ".[dev]"

test:
	pytest -q

coverage:
	pytest --cov=ferret --cov-report=term-missing

lint:
	ruff check .

format:
	ruff format .

check-format:
	ruff format --check .

schemas:
	python -c "\
import json; \
from ferret.models import Report, Finding, RunManifest, ArtifactManifest; \
[json.dump(m.model_json_schema(), open(f'schemas/{n}.schema.json', 'w'), indent=2) \
 for n, m in [('report', Report), ('finding', Finding), \
              ('run-manifest', RunManifest), ('artifact-manifest', ArtifactManifest)]]"

demo:
	ferret demo

build:
	python -m build

gate: lint check-format test build
	@echo "All gates passed."

clean:
	rm -rf build dist *.egg-info .ferret .pytest_cache .ruff_cache .coverage coverage.xml
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
