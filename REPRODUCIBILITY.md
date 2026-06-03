# Reproducibility

This repository supports the paper *TokenOps: Outcome-Aware AI FinOps for Enterprise LLM Systems*.

## Environment

- Python 3.10 or higher
- CPU-only execution
- No GPU required
- No external LLM API keys required
- No OpenAI, Anthropic, Gemini, AWS Bedrock, or Azure OpenAI API calls
- No PHI, PII, customer records, or proprietary enterprise data
- Synthetic deterministic workload generation

## Fresh Reproduction

```bash
git clone https://github.com/ApexDataWorld/outcome-aware-ai-finops-tokenops.git
cd outcome-aware-ai-finops-tokenops
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pytest -q
make reproduce
python scripts/verify_outputs.py
```

On Windows:

```bat
python -m venv .venv
.venv\Scripts\activate
```

## Expected Outputs

- `results/tables/main_evaluation.csv`
- `results/tables/ablation.csv`
- `results/tables/pareto_frontier.csv`
- `results/tables/statistical_tests.csv`
- `results/tables/sensitivity*.csv`
- `results/figures/*.png`
- `results/figures/*.pdf`
- `paper/tables/*.tex`
- `results_manifest.json`

## Expected Runtime

Runtime depends on hardware, but the benchmark is designed to run on a standard CPU laptop without external services.

## Verification

Run:

```bash
python scripts/verify_outputs.py
```

The verifier checks required files, expected configurations, request counts, metric bounds, cost-accounting consistency, model-only versus workflow EAC separation, and CGCA workflow-test direction.
