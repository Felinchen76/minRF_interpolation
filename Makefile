PYTHON ?= .venv/bin/python

.PHONY: test lint clean

test:  ## run the unit tests
	PYTHONPATH=. $(PYTHON) -m unittest discover -s tests

lint:  ## unused imports and variables in the library code (needs ruff)
	ruff check --select F api notebooks/utils tests

clean:  ## remove Python caches
	find . -name __pycache__ -not -path "./.venv/*" -prune -exec rm -rf {} +
