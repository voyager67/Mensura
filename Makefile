.PHONY: test reproduce-quick verify-release clean

PYTHON ?= python3
PYTHONPATH_FULL := src:$(PYTHONPATH)

test:
	PYTHONPATH="$(PYTHONPATH_FULL)" $(PYTHON) -m unittest discover -s tests -p "test_*.py" -v

reproduce-quick:
	PYTHONPATH="$(PYTHONPATH_FULL)" $(PYTHON) scripts/reproduce_quick.py --output-dir repro_quick_output

verify-release:
	PYTHONPATH="$(PYTHONPATH_FULL)" $(PYTHON) scripts/verify_release.py

clean:
	rm -rf repro_quick_output build dist *.egg-info .pytest_cache .mypy_cache .ruff_cache
	find . -name "__pycache__" -type d -exec rm -rf {} +
