.PHONY: install test benchmark ablation pareto sensitivity accounting-diagnostic paper-artifacts verify reproduce clean

PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)

install:
	$(PYTHON) -m pip install -r requirements.txt

test:
	$(PYTHON) -m pytest -q

benchmark:
	$(PYTHON) experiments/run_tokenops_benchmark.py

ablation:
	$(PYTHON) experiments/run_ablation_analysis.py

pareto:
	$(PYTHON) experiments/run_pareto_analysis.py

sensitivity:  ## Runs both 2D heatmap and seven one-at-a-time sensitivity slices
	$(PYTHON) experiments/run_sensitivity_analysis.py

accounting-diagnostic:
	$(PYTHON) scripts/cost_accounting_diagnostic.py

paper-artifacts:
	$(PYTHON) scripts/generate_paper_artifacts.py

verify:
	$(PYTHON) scripts/verify_outputs.py

reproduce: clean test benchmark ablation pareto sensitivity paper-artifacts accounting-diagnostic verify

clean:
	$(PYTHON) scripts/clean_results.py
