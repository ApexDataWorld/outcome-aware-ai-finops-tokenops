from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from tokenops.metrics.cost_metrics import cgca
from tokenops.metrics.latency_metrics import p95_latency
from tokenops.metrics.quality_metrics import groundedness_rate, success_rate
from tokenops.metrics.statistics import apply_multiple_testing_correction, bootstrap_cgca_difference, bootstrap_ci, effect_size_mean_diff, mcnemar_test, paired_t_test
from tokenops.metrics.token_metrics import compute_all_metrics, prompt_tax, retrieval_waste_rate, tei_1m


DISPLAY_NAMES = {
    "configuration": "Configuration",
    "workload_type": "Workload",
    "mean_cost_per_task": "Mean Cost / Task",
    "cost": "Mean Cost / Task",
    "cgca": "CGCA",
    "cgca_workflow": "CGCA Workflow",
    "cgca_model": "CGCA Model",
    "tei_1m": "TEI\\_1M",
    "success_rate": "Success",
    "success": "Success",
    "groundedness_rate": "Groundedness",
    "groundedness": "Groundedness",
    "p95_latency": "p95 Latency",
    "latency": "Latency",
    "raf": "RAF",
    "rwr": "RWR",
    "prompt_tax": "Prompt Tax",
    "escalation_adjusted_cost": "EAC",
    "model_only_cost": "Model-Only Cost",
    "eac_vs_model_gap": "EAC-Model Gap",
    "actual_tool_calls_total": "Actual Tool Calls",
    "expected_tool_calls_total": "Expected Tool Calls",
    "delta_cost_vs_baseline": "$\\Delta$ Cost",
    "delta_cgca_vs_baseline": "$\\Delta$ CGCA",
    "delta_success_vs_baseline": "$\\Delta$ Success",
    "delta_groundedness_vs_baseline": "$\\Delta$ Groundedness",
    "delta_latency_vs_baseline": "$\\Delta$ Latency",
    "delta_raf_vs_baseline": "$\\Delta$ RAF",
    "delta_rwr_vs_baseline": "$\\Delta$ RWR",
    "metric": "Metric",
    "comparison": "Comparison",
    "effect_size": "Effect Size",
    "ci_lower": "CI Lower",
    "ci_upper": "CI Upper",
    "p_value": "p-value",
    "test_name": "Test",
    "population": "Population",
    "quality_composite": "Quality",
    "is_cost_success_pareto": "Cost-Success Pareto",
    "is_cost_groundedness_pareto": "Cost-Groundedness Pareto",
    "is_multiobjective_pareto": "Multi-Objective Pareto",
    "is_pareto_efficient": "Composite Pareto",
}


def _escape_latex(value: str) -> str:
    return (
        value.replace("\\", "\\textbackslash{}")
        .replace("_", "\\_")
        .replace("%", "\\%")
        .replace("&", "\\&")
        .replace("#", "\\#")
    )


def safe_latex(df: pd.DataFrame, path: str | Path, **kwargs) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cols = list(df.columns)
    align = "l" * len(cols)
    tabular = [f"\\begin{{tabular}}{{{align}}}", "\\toprule"]
    tabular.append(" & ".join(DISPLAY_NAMES.get(col, _escape_latex(col)) for col in cols) + r" \\")
    tabular.append("\\midrule")
    for _, row in df.iterrows():
        vals = []
        for value in row:
            if pd.isna(value):
                vals.append("N/A")
            elif isinstance(value, float):
                vals.append(f"{value:.4f}")
            else:
                vals.append(_escape_latex(str(value)))
        tabular.append(" & ".join(vals) + r" \\")
    tabular.extend(["\\bottomrule", "\\end{tabular}"])
    if len(cols) > 7:
        lines = ["\\resizebox{\\textwidth}{!}{%", *tabular, "}", ""]
    else:
        lines = [*tabular, ""]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for config, g in df.groupby("configuration", sort=True):
        rows.append({"configuration": config, **compute_all_metrics(g)})
    return pd.DataFrame(rows)


def workload_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (workload, config), g in df.groupby(["workload_type", "configuration"], sort=True):
        actual_tool_calls = float(g["tool_calls_actual"].sum())
        expected_tool_calls = float(g["tool_calls_expected"].sum())
        rows.append({
            "workload_type": workload,
            "configuration": config,
            "cost": g["cost_total"].mean(),
            "cgca": cgca(g["cost_total"], g["correct"], g["grounded"]),
            "success": success_rate(g["success"]),
            "groundedness": groundedness_rate(g["grounded"]),
            "latency": g["latency_seconds"].mean(),
            "actual_tool_calls_total": actual_tool_calls,
            "expected_tool_calls_total": expected_tool_calls,
            "raf": np.nan if expected_tool_calls == 0 else actual_tool_calls / expected_tool_calls,
            "rwr": retrieval_waste_rate(g["context_tokens_irrelevant"], g["context_tokens_total"]),
        })
    return pd.DataFrame(rows)


def _request_level_metric(base: pd.DataFrame, comp: pd.DataFrame, metric: str) -> tuple[np.ndarray, np.ndarray, str]:
    if metric == "cost_per_task":
        return base["cost_total"].to_numpy(float), comp["cost_total"].to_numpy(float), "paired_t"
    if metric == "latency":
        return base["latency_seconds"].to_numpy(float), comp["latency_seconds"].to_numpy(float), "paired_t"
    if metric == "success_rate":
        return base["success"].to_numpy(float), comp["success"].to_numpy(float), "mcnemar"
    if metric == "groundedness":
        return base["grounded"].to_numpy(float), comp["grounded"].to_numpy(float), "mcnemar"
    if metric == "raf":
        mask = (base["tool_calls_expected"].to_numpy(float) > 0) & (comp["tool_calls_expected"].to_numpy(float) > 0)
        a = base.loc[mask, "tool_calls_actual"].to_numpy(float) / base.loc[mask, "tool_calls_expected"].to_numpy(float)
        b = comp.loc[mask, "tool_calls_actual"].to_numpy(float) / comp.loc[mask, "tool_calls_expected"].to_numpy(float)
        return a, b, "paired_t_tool_requests"
    if metric == "rwr":
        mask = (base["context_tokens_total"].to_numpy(float) > 0) & (comp["context_tokens_total"].to_numpy(float) > 0)
        a = base.loc[mask, "context_tokens_irrelevant"].to_numpy(float) / base.loc[mask, "context_tokens_total"].to_numpy(float)
        b = comp.loc[mask, "context_tokens_irrelevant"].to_numpy(float) / comp.loc[mask, "context_tokens_total"].to_numpy(float)
        return a, b, "paired_t_context_requests"
    if metric == "cgca":
        a = base["cost_total"].to_numpy(float) / np.where(
            base["correct"].to_numpy(bool) & base["grounded"].to_numpy(bool), 1.0, np.nan
        )
        b = comp["cost_total"].to_numpy(float) / np.where(
            comp["correct"].to_numpy(bool) & comp["grounded"].to_numpy(bool), 1.0, np.nan
        )
        mask = np.isfinite(a) & np.isfinite(b)
        return a[mask], b[mask], "paired_t_grounded_correct_requests"
    if metric == "tei_1m":
        a = base["success"].to_numpy(float) / base["total_tokens"].to_numpy(float) * 1_000_000
        b = comp["success"].to_numpy(float) / comp["total_tokens"].to_numpy(float) * 1_000_000
        return a, b, "paired_t"
    raise ValueError(f"Unknown metric: {metric}")


def ablation_table(summary: pd.DataFrame) -> pd.DataFrame:
    base = summary[summary["configuration"] == "C0_baseline"].iloc[0]
    rows = []
    for _, row in summary.iterrows():
        rows.append({
            "configuration": row["configuration"],
            "delta_cost_vs_baseline": row["mean_cost_per_task"] - base["mean_cost_per_task"],
            "delta_cgca_vs_baseline": row["cgca"] - base["cgca"],
            "delta_success_vs_baseline": row["success_rate"] - base["success_rate"],
            "delta_groundedness_vs_baseline": row["groundedness_rate"] - base["groundedness_rate"],
            "delta_latency_vs_baseline": row["p95_latency"] - base["p95_latency"],
            "delta_raf_vs_baseline": row["raf"] - base["raf"],
            "delta_rwr_vs_baseline": row["rwr"] - base["rwr"],
        })
    return pd.DataFrame(rows)


def statistical_tests(df: pd.DataFrame) -> pd.DataFrame:
    base = df[df["configuration"] == "C0_baseline"].sort_values("request_id")
    metrics = ["cost_per_task", "cgca_model", "cgca_workflow", "tei_1m", "success_rate", "groundedness", "raf", "rwr", "latency"]
    rows = []
    for config in sorted(c for c in df["configuration"].unique() if c != "C0_baseline"):
        comp = df[df["configuration"] == config].sort_values("request_id")
        for metric in metrics:
            if metric in {"cgca_model", "cgca_workflow"}:
                layer = "model" if metric == "cgca_model" else "workflow"
                boot = bootstrap_cgca_difference(base, comp, cost_layer=layer, n_bootstrap=1000)
                effect = boot["effect_size"]
                lo = boot["ci_lower"]
                hi = boot["ci_upper"]
                pval = boot["p_value"]
                test = f"bootstrap_aggregate_{metric}"
            else:
                a, b, test = _request_level_metric(base, comp, metric)
                diff = b - a
                effect = effect_size_mean_diff(a, b)
                if diff.size == 0 or np.nanstd(diff) == 0:
                    lo, hi, pval = np.nan, np.nan, np.nan
                else:
                    lo, hi = bootstrap_ci(diff, np.nanmean, n_boot=300)
                    pval = mcnemar_test(a, b) if test == "mcnemar" else paired_t_test(a, b)
            rows.append({
                "metric": metric,
                "comparison": f"{config}_vs_C0_baseline",
                "effect_size": effect,
                "ci_lower": lo,
                "ci_upper": hi,
                "p_value": pval,
                "test_name": test,
                "population": "context_requests" if metric == "rwr" else ("tool_requests" if metric == "raf" else "all_requests"),
            })
    return pd.DataFrame(apply_multiple_testing_correction(rows, method="fdr_bh", alpha=0.05))


def save_table_pair(df: pd.DataFrame, csv_path: str, tex_path: str) -> None:
    Path(csv_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)
    safe_latex(df, tex_path)
