# Outcome-Aware AI FinOps: A Risk-Stratified Control Plane for Token Governance in Enterprise LLM Systems

This repository implements a reproducible Python benchmark for evaluating an outcome-aware TokenOps / AI FinOps control plane. It uses synthetic enterprise workloads and abstract simulated model tiers to study whether governance layers can reduce token cost while preserving task success, groundedness, latency, risk controls, and budget constraints.

TokenOps is the operational discipline of managing LLM token consumption, model routing, context size, cache reuse, retries, and governance controls as first-class production resources.

## Research Questions

- Can outcome-aware controls reduce mean cost per task without materially reducing task success?
- Which layers contribute most: budgeting, context optimization, routing, caching, or full governance?
- How do controls affect groundedness, retry amplification, retrieval waste, latency, and prompt tax?

## Architecture Summary

The benchmark generates deterministic synthetic requests for classification, summarization, enterprise RAG QA, and tool-using agent workflows. Each request is evaluated under C0 through C5, plus an additional C3a routing-only isolation configuration.

- `C0_baseline`: premium model everywhere.
- `C1_budgeted`: token, retry, tool-call, and dollar limits.
- `C2_context_optimized`: context pruning and concise outputs.
- `C3_routed`: risk- and complexity-aware model routing.
- `C4_cached`: semantic, prompt-prefix, and tool-result cache simulation.
- `C5_full_tokenops`: combined budgeting, optimization, routing, caching, cascading, and governance.

Model tiers are abstract and offline only: `lightweight_flash`, `workhorse`, and `premium_reasoning`.

## Metrics

- `TEI_1M = (sum(success_i) / sum(input_tokens_i + output_tokens_i)) * 1,000,000`
- `CGCA = sum(cost_i) / sum(correct_i * grounded_i)`
- `RAF = actual_tool_calls / expected_tool_calls`
- `RWR = irrelevant_context_tokens / total_context_tokens`
- `PT = fixed_system_prompt_tokens / total_tokens_per_request`
- `EAC = model_cost + retrieval_cost + tool_cost + human_review_cost + rework_cost`

## Install

```bash
python -m pip install -r requirements.txt
```

## Reproduce

```bash
make reproduce
```

This cleans generated outputs, runs tests, runs benchmark, ablation, Pareto, sensitivity, paper artifact generation, and verifies required files.

For a quick smoke run:

```bash
TOKENOPS_NUM_REQUESTS=100 python experiments/run_tokenops_benchmark.py
python experiments/run_ablation_analysis.py
python experiments/run_pareto_analysis.py
python experiments/run_sensitivity_analysis.py
python scripts/generate_paper_artifacts.py
python scripts/verify_outputs.py
```

## Outputs

CSV tables are saved to `results/tables/`. LaTeX tables are saved to `paper/tables/` and manuscript include files to `paper/latex/`. Figures are saved as PNG and PDF in `results/figures/`. Request traces are saved to `results/traces/tokenops_traces.jsonl`.

## Tests

```bash
pytest -q
```

## Reviewer Safety

This repository uses synthetic workloads and simulated model tiers. It does not claim production performance or savings.

No external LLM APIs are used. No PHI, PII, customer data, or proprietary data is required.

## Revisions From Peer Review

This repository includes the following peer-review-driven revisions:

1. Added `C3a_routed_only` to separate routing effects from context optimization.
2. Added a CGCA denominator stability warning for low grounded-correct counts.
3. Applied Benjamini-Hochberg FDR correction to statistical test outputs.
4. Added a routing diagnosis artifact explaining the C3 classification workload anomaly.
5. Expanded sensitivity analysis to seven one-at-a-time slices: cache threshold, routing low threshold, routing high threshold, max retries, top-k context, output cap, and confidence escalation threshold.
6. Formalized governance as a probabilistic `GovernanceResult` and added trace-level governance confidence and escalation reason.
7. Separated escalation-adjusted workflow cost from model-only cost with `model_only_cost` and `eac_vs_model_gap`.

## Citation

Citation placeholder for the accompanying technical paper.

## License

Apache-2.0. See `LICENSE`.
