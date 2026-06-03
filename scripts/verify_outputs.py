from pathlib import Path
import sys

import pandas as pd


REQUIRED = [
    "results/traces/tokenops_traces.jsonl",
    "results/tables/main_evaluation.csv",
    "results/tables/ablation.csv",
    "results/tables/workload_summary.csv",
    "results/tables/statistical_tests.csv",
    "results/tables/pareto_frontier.csv",
    "results/tables/sensitivity_analysis.csv",
    "results/tables/sensitivity_oat.csv",
    "results/tables/routing_diagnosis_classification.csv",
    "results/tables/cost_accounting_diagnostic_after.csv",
    "paper/tables/main_evaluation.tex",
    "paper/tables/ablation.tex",
    "paper/tables/statistical_tests.tex",
    "paper/tables/pareto_frontier.tex",
    "paper/tables/sensitivity_analysis.tex",
    "paper/tables/sensitivity_oat.tex",
    "paper/tables/routing_diagnosis_classification.tex",
    "paper/latex/tokenops_results_table.tex",
    "paper/latex/tokenops_ablation_table.tex",
    "paper/latex/tokenops_metrics_definitions.tex",
    "paper/latex/tokenops_pareto_summary.tex",
]

FIGURES = [
    "cost_per_task_by_config", "cgca_by_config", "tei_by_config", "pareto_cost_success",
    "pareto_cost_groundedness", "raf_by_config", "rwr_by_config", "prompt_tax_by_config",
    "token_waste_breakdown", "cache_threshold_sensitivity",
]


def nonempty(path: str) -> bool:
    p = Path(path)
    return p.exists() and p.stat().st_size > 0


if __name__ == "__main__":
    required = REQUIRED + [f"results/figures/{name}.{ext}" for name in FIGURES for ext in ("png", "pdf")]
    missing = [p for p in required if not nonempty(p)]
    if missing:
        print("Missing or empty required outputs:")
        print("\n".join(missing))
        sys.exit(1)
    traces = pd.read_json("results/traces/tokenops_traces.jsonl", lines=True)
    cost_cols = ["cost_model", "cost_retrieval", "cost_tool", "cost_human_review", "cost_rework"]
    component_sum = traces[cost_cols].sum(axis=1)
    diff = (traces["cost_total"] - component_sum).abs()
    if float(diff.max()) >= 1e-9:
        bad = traces.loc[
            diff >= 1e-9,
            [
                "request_id",
                "configuration",
                "cache_hit",
                "cache_validated",
                "cost_total",
                "cost_model",
                "cost_retrieval",
                "cost_tool",
                "cost_human_review",
                "cost_rework",
                "human_escalated",
                "escalation_reason",
            ],
        ].head(20)
        print("Cost accounting mismatch detected:")
        print(bad.to_string(index=False))
        sys.exit(1)
    hits = traces[traces["cache_hit"] & traces["cache_validated"]]
    if not hits.empty:
        bad_hit_mask = (
            (hits["cost_human_review"] != 0)
            | (hits["cost_rework"] != 0)
            | hits["human_escalated"]
            | (~hits["policy_compliant"])
            | (hits.get("escalation_reason", "").fillna("") != "")
        )
        if "governance_confidence" in hits.columns:
            bad_hit_mask = bad_hit_mask | (hits["governance_confidence"] != 1.0)
        bad_hits = hits[bad_hit_mask]
        if not bad_hits.empty:
            print("Validated cache hits retain human/rework cost or escalation flags:")
            print(bad_hits.head(20).to_string(index=False))
            sys.exit(1)
    print("All required TokenOps benchmark outputs exist and are non-empty.")
