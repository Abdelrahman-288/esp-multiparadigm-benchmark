.PHONY: setup test smoke screen final report audit clean

setup:
	pip install -e .[dev]

audit:
	python scripts/audit_dataset.py

test:
	pytest tests/ -v

smoke:
	python src/continual/experiments/run_experiment.py --config configs/continual/base.yaml --smoke

screen:
	python src/continual/experiments/grid_runner.py --grid configs/continual/grids/screening.yaml

final:
	python src/continual/experiments/grid_runner.py --grid configs/continual/grids/final.yaml

report:
	python src/continual/reporting/aggregate.py
	python src/continual/reporting/tables.py
	python src/continual/reporting/plots.py
	python src/continual/reporting/report.py

clean:
	rm -rf build/ dist/ *.egg-info .pytest_cache
