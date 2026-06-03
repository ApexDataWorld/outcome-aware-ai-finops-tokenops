from __future__ import annotations

from pathlib import Path
import json

import pandas as pd


def build_diagnostic(trace_path: str = "results/traces/tokenops_traces.jsonl") -> pd.DataFrame:
    """Summarize cost-component consistency by configuration.

    This diagnostic was added after peer-review/accounting review found that
    validated cache-hit rows could reset total cost while retaining downstream
    governance costs or flags.
    """

    df = pd.read_json(trace_path, lines=True)
    component_sum = df[["cost_model", "cost_retrieval", "cost_tool", "cost_human_review", "cost_rework"]].sum(axis=1)
    diff = (df["cost_total"] - component_sum).abs()
    rows = []
    enriched = df.assign(component_sum=component_sum, abs_diff=diff)
    for cfg, g in enriched.groupby("configuration", sort=True):
        hits = g[g["cache_hit"] & g["cache_validated"]]
        rows.append({
            "configuration": cfg,
            "rows": len(g),
            "mean_cost_total": g["cost_total"].mean(),
            "mean_component_sum": g["component_sum"].mean(),
            "mean_abs_diff": g["abs_diff"].mean(),
            "max_abs_diff": g["abs_diff"].max(),
            "sum_cost_total": g["cost_total"].sum(),
            "sum_component_sum": g["component_sum"].sum(),
            "sum_cost_human_review": g["cost_human_review"].sum(),
            "sum_cost_rework": g["cost_rework"].sum(),
            "human_escalated_count": int(g["human_escalated"].sum()),
            "cache_hit_count": int(g["cache_hit"].sum()),
            "cache_hit_validated_count": len(hits),
            "validated_cache_human_cost_count": int((hits["cost_human_review"] > 0).sum()),
            "validated_cache_human_escalated_count": int(hits["human_escalated"].sum()),
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    out = Path("results/tables/cost_accounting_diagnostic_after.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    diagnostic = build_diagnostic()
    diagnostic.to_csv(out, index=False)
    diagnostic.to_csv("results/tables/cost_accounting_diagnostics.csv", index=False)
    traces = pd.read_json("results/traces/tokenops_traces.jsonl", lines=True)
    summary = {
        "rows": int(len(traces)),
        "configurations": sorted(traces["configuration"].unique().tolist()),
        "requests_per_configuration": {
            k: int(v) for k, v in traces.groupby("configuration")["request_id"].nunique().items()
        },
        "cache_validated_count": int((traces["cache_hit"] & traces["cache_validated"]).sum()),
        "human_escalated_count": int(traces["human_escalated"].sum()),
    }
    Path("results/traces/trace_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(diagnostic.to_string(index=False))
