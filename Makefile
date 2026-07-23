PYTHON ?= python

.PHONY: install demo test lint typecheck build verify reproduce-quick reproduce-paper clean

install:
	$(PYTHON) -m pip install -e ".[dev,ml,report]"

demo:
	$(PYTHON) -m indicscribe.cli demo --output outputs/demo

test:
	$(PYTHON) -m pytest --cov=indicscribe --cov-report=term-missing

lint:
	$(PYTHON) -m ruff check .
	$(PYTHON) -m ruff format --check .

typecheck:
	$(PYTHON) -m mypy src/indicscribe

build:
	$(PYTHON) -m build

verify: lint typecheck test build

reproduce-quick:
	$(PYTHON) -m indicscribe.cli run --config configs/quick.yaml

reproduce-paper:
	$(PYTHON) -m indicscribe.cli reproduce-paper --config configs/paper.yaml

clean:
	@echo "Generated outputs are intentionally not deleted automatically."

