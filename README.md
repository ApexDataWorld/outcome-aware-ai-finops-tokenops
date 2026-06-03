# TokenOps: Outcome-Aware AI FinOps for Enterprise LLM Systems

![CI](https://github.com/ApexDataWorld/outcome-aware-ai-finops-tokenops/actions/workflows/reproduce.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-Apache--2.0-green)

Reproducible benchmark and artifact repository for outcome-aware cost governance in enterprise LLM workflows.

This repository supports the paper *TokenOps: Outcome-Aware AI FinOps for Enterprise LLM Systems*. It implements a deterministic, offline benchmark for evaluating TokenOps / AI FinOps controls across cost, task success, groundedness, latency, retry behavior, retrieval waste, caching, routing, and governance constraints.

## What TokenOps Means Here

TokenOps is the operational discipline of managing LLM token consumption, model routing, context size, cache reuse, retries, tool use, human escalation, and governance controls as first-class production resources. The benchmark emphasizes cost per verified outcome rather than raw token reduction alone.

## What This Repository Contains

```text
tokenops/       Core simulation and metric library
experiments/    Benchmark, ablation, Pareto, sensitivity, and analysis scripts
configs/        YAML configurations for TokenOps policies and workload settings
scripts/        Artifact generation and verification utilities
results/        Generated CSV tables, figures, traces, and trace summaries
paper/          Generated LaTeX-ready tables and paper artifacts
tests/          Unit and regression tests
docs/           Explanatory documentation for reviewers
notebooks/      Optional exploratory analysis notebooks
```

## Configurations

Each synthetic request is evaluated under C0 through C5, plus an additional C3a routing-only isolation configuration:

- `C0_baseline`: premium abstract model tier for all tasks.
- `C1_budgeted`: token, retry, tool-call, and dollar-budget controls.
- `C2_context_optimized`: context pruning and concise structured outputs.
- `C3_routed`: risk- and complexity-aware routing with context optimization.
- `C3a_routed_only`: routing-only isolation without context optimization.
- `C4_cached`: semantic, prompt-prefix, and tool-result cache simulation.
- `C5_full_tokenops`: combined budgeting, optimization, routing, caching, cascading, and governance.

## Quick Start

```bash
python -m pip install -r requirements.txt
pytest -q
make reproduce
python scripts/verify_outputs.py
```

`make reproduce` cleans generated outputs, runs tests, regenerates benchmark traces, tables, figures, paper artifacts, accounting diagnostics, the result manifest, and then verifies the artifact.

## Reproducibility

See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for fresh-clone instructions, expected outputs, and verification details.

## Main Result Summary

The benchmark separates model/token-side cost from escalation-adjusted workflow cost. This distinction is central: a configuration can minimize model API cost while becoming expensive once human review and rework are included.

In the current deterministic generated output, `C5_full_tokenops` has low model-only cost but high escalation-adjusted workflow cost because human review dominates. This is an intentional negative result and is protected by `scripts/verify_outputs.py`.

## Outputs

Expected generated artifacts include:

- `results/tables/main_evaluation.csv`
- `results/tables/ablation.csv`
- `results/tables/pareto_frontier.csv`
- `results/tables/statistical_tests.csv`
- `results/tables/sensitivity*.csv`
- `results/figures/*.png`
- `results/figures/*.pdf`
- `paper/tables/*.tex`
- `results_manifest.json`

## Synthetic-Data Limitation

This benchmark uses deterministic synthetic enterprise requests and simulated model tiers. It does not use real PHI, PII, customer records, proprietary enterprise data, or external LLM API calls. Results should be interpreted as controlled system behavior under transparent assumptions, not as claims about any specific commercial model provider or production deployment.

## Citation

Gupta, S. (2026). *TokenOps: Outcome-Aware AI FinOps for Enterprise LLM Systems*. Manuscript submitted for ACM journal review.

Repository: https://github.com/ApexDataWorld/outcome-aware-ai-finops-tokenops

A formal DOI will be added after archival release.

## License

Apache-2.0. See [LICENSE](LICENSE).
