PY := .venv/bin/python
export PYTHONPATH := src

.PHONY: install test compare optimize walkforward report clean

install:
	python3 -m venv .venv
	.venv/bin/pip install -r requirements.txt

test:
	$(PY) -m pytest -q

compare:
	$(PY) -m trading compare

optimize:
	$(PY) -m trading optimize --strategy smac --heatmap fast,slow

walkforward:
	$(PY) -m trading walkforward --strategy hybrid --splits 4

report:
	$(PY) scripts/generate_report.py --ticker MSFT

clean:
	rm -rf results/*.png results/*.csv results/REPORT.md .pytest_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
