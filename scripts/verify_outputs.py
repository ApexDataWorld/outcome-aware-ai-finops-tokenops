from pathlib import Path
import json
import sys

import pandas as pd


EXPECTED_CONFIGS = {
    "C0_baseline",
    "C1_budgeted",
    "C2_context_optimized",
    "C3_routed",
    "C4_cached",
    "C5_full_tokenops",
    "C3a_routed_only",
}

REQUIRED = [
    "results_manifest.json",
    "results/traces/tokenops_traces.jsonl",
    "results/traces/trace_summary.json",
    "results/tables/main_evaluation.csv",
    "results/tables/ablation.csv",
    "results/tables/workload_summary.csv",
    "results/tables/statistical_tests.csv",
    "results/tables/pareto_frontier.csv",
    "results/tables/sensitivity.csv",
    "results/tables/sensitivity_analysis.csv",
    "results/tables/sensitivity_oat.csv",
    "results/tables/routing_diagnosis_classification.csv",
    "results/tables/cost_accounting_diagnostic_after.csv",
    "results/tables/cost_accounting_diagnostics.csv",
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
    "cost_per_task_by_config",
    "cgca_by_config",
    "tei_by_config",
    "pareto_cost_success",
    "pareto_cost_groundedness",
    "raf_by_config",
    "rwr_by_config",
    "prompt_tax_by_config",
    "token_waste_breakdown",
    "cache_threshold_sensitivity",
]


def nonempty(path: str) -> bool:
    p = Path(path)
    return p.exists() and p.stat().st_size > 0


def fail(message: str) -> None:
    print(message)
    sys.exit(1)


if __name__ == "__main__":
    required = REQUIRED + [f"results/figures/{name}.{ext}" for name in FIGURES for ext in ("png", "pdf")]
    missing = [p for p in required if not nonempty(p)]
    if missing:
        fail("Missing or empty required outputs:\n" + "\n".join(missing))

    manifest = json.loads(Path("results_manifest.json").read_text(encoding="utf-8"))
    missing_manifest_paths = [a["path"] for a in manifest.get("artifacts", []) if not nonempty(a["path"])]
    if missing_manifest_paths:
        fail("Manifest paths missing or empty:\n" + "\n".join(missing_manifest_paths))
    expected_num_requests = int(manifest.get("num_requests", 10000))

    main = pd.read_csv("results/tables/main_evaluation.csv")
    stats = pd.read_csv("results/tables/statistical_tests.csv")
    configs = set(main["configuration"])
    if configs != EXPECTED_CONFIGS:
        fail(f"Unexpected configurations in main_evaluation.csv: {sorted(configs)}")

    required_main_cols = {
        "configuration",
        "mean_cost_per_task",
        "cgca",
        "cgca_model",
        "cgca_workflow",
        "tei_1m",
        "success_rate",
        "groundedness_rate",
        "p95_latency",
        "escalation_adjusted_cost",
        "model_only_cost",
        "eac_vs_model_gap",
    }
    missing_cols = required_main_cols - set(main.columns)
    if missing_cols:
        fail(f"Missing main_evaluation columns: {sorted(missing_cols)}")

    if not main["success_rate"].between(0, 1).all() or not main["groundedness_rate"].between(0, 1).all():
        fail("Success or groundedness rates outside [0, 1].")
    positive_cols = ["mean_cost_per_task", "cgca", "cgca_model", "cgca_workflow", "tei_1m", "p95_latency"]
    if not (main[positive_cols] > 0).all().all():
        fail("Positive-valued metric sanity check failed.")

    c5 = main.set_index("configuration").loc["C5_full_tokenops"]
    if not c5["model_only_cost"] < c5["escalation_adjusted_cost"]:
        fail("C5 model-only cost is not lower than escalation-adjusted workflow cost.")

    traces = pd.read_json("results/traces/tokenops_traces.jsonl", lines=True)
    if set(traces["configuration"].unique()) != EXPECTED_CONFIGS:
        fail("Trace configurations do not match expected configurations.")
    expected_trace_rows = expected_num_requests * len(EXPECTED_CONFIGS)
    if len(traces) != expected_trace_rows:
        fail(f"Unexpected trace row count: {len(traces)}; expected {expected_trace_rows}.")
    cost_cols = ["cost_model", "cost_retrieval", "cost_tool", "cost_human_review", "cost_rework"]
    if (traces[cost_cols + ["cost_total"]] < 0).any().any():
        fail("Negative cost column found in traces.")
    if (traces["latency_seconds"] <= 0).any():
        fail("Non-positive latency found in traces.")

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
        fail("Cost accounting mismatch detected:\n" + bad.to_string(index=False))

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
            fail("Validated cache hits retain human/rework cost or escalation flags:\n" + bad_hits.head(20).to_string(index=False))

    main_by_config = main.set_index("configuration")
    c5_workflow_worse = main_by_config.loc["C5_full_tokenops", "cgca_workflow"] > main_by_config.loc["C0_baseline", "cgca_workflow"]
    workflow_rows = stats[
        (stats["metric"] == "cgca_workflow")
        & (stats["comparison"] == "C5_full_tokenops_vs_C0_baseline")
    ]
    if workflow_rows.empty:
        fail("Missing C5 workflow CGCA statistical comparison.")
    if c5_workflow_worse and workflow_rows.iloc[0]["effect_size"] <= 0:
        fail("CGCA workflow sign mismatch: main table shows C5 worse but statistical test reports improvement.")

    print("All required TokenOps benchmark outputs exist and are non-empty.")
