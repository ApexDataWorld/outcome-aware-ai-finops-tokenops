# Model-Only Cost vs Escalation-Adjusted Workflow Cost

TokenOps reports two cost layers:

1. Model/token-side cost: direct simulated inference, retrieval, and tool cost.
2. Escalation-adjusted workflow cost: model-side cost plus human review and rework costs.

A configuration may reduce model-only cost while increasing total workflow cost if it escalates many requests to human review. This is intentional and is central to the paper's conclusion.

The current generated `results/tables/main_evaluation.csv` separates these layers.
Values below are from the current deterministic run (seed=2026, n=10,000); regenerate with `make reproduce` to update them.

| configuration | model_only_cost | escalation_adjusted_cost | gap |
|---|---:|---:|---:|
| C0_baseline | 0.002084 | 0.005697 | 0.003613 |
| C1_budgeted | 0.002076 | 0.005835 | 0.003759 |
| C2_context_optimized | 0.001805 | 0.004832 | 0.003027 |
| C3_routed | 0.000897 | 0.005158 | 0.004261 |
| C3a_routed_only | 0.001029 | 0.005731 | 0.004703 |
| C4_cached | 0.000725 | 0.003990 | 0.003265 |
| C5_full_tokenops | 0.000718 | 0.145518 | 0.144800 |
