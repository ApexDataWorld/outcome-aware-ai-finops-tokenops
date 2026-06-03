from __future__ import annotations

import numpy as np
import pandas as pd


def tei_1m(success, total_tokens) -> float:
    denom = float(np.sum(total_tokens))
    return 0.0 if denom == 0 else float(np.sum(success) / denom * 1_000_000)


def retrieval_waste_rate(irrelevant_context_tokens, total_context_tokens) -> float:
    denom = float(np.sum(total_context_tokens))
    return 0.0 if denom == 0 else float(np.sum(irrelevant_context_tokens) / denom)


def prompt_tax(fixed_system_prompt_tokens, total_tokens_per_request) -> float:
    denom = np.asarray(total_tokens_per_request, dtype=float)
    numer = np.asarray(fixed_system_prompt_tokens, dtype=float)
    vals = np.divide(numer, denom, out=np.zeros_like(numer), where=denom != 0)
    return float(np.mean(vals)) if vals.size else 0.0


def token_waste_breakdown(df: pd.DataFrame) -> dict:
    return {
        "irrelevant_context_tokens": float(df["context_tokens_irrelevant"].sum()),
        "retry_output_tokens": float((df["retry_count"] * df["output_tokens"]).sum()),
        "fixed_prompt_tokens": float(df["fixed_prompt_tokens"].sum()),
    }


def compute_rwr(df: pd.DataFrame) -> float:
    """Compute retrieval waste rate from a trace dataframe.

    Peer-review motivation:
    Routing-isolation tests need the same RWR definition used in reporting so
    C3 and C3a can be compared without duplicating formula logic.
    """

    return retrieval_waste_rate(df["context_tokens_irrelevant"], df["context_tokens_total"])


def compute_cgca(df: pd.DataFrame, min_denominator_warn: int = 30) -> float:
    """Cost per Grounded Correct Answer.

    CGCA = sum(cost_total) / sum(correct_i AND grounded_i)

    Lower is better.

    Peer-review motivation:
    The reviewer noted that CGCA can become unstable when the number of
    grounded-correct outcomes is small. A tiny denominator change can create
    a large CGCA swing independent of actual workflow cost. This warning makes
    denominator instability explicit for practitioners and reviewers.
    """

    import warnings

    total_cost = df["cost_total"].sum()
    grounded_correct = int((df["correct"] & df["grounded"]).sum())
    if grounded_correct == 0:
        return float("inf")
    if grounded_correct < min_denominator_warn:
        warnings.warn(
            f"compute_cgca: only {grounded_correct} grounded-correct answers "
            f"(threshold={min_denominator_warn}). CGCA may be unstable. "
            "Interpret with caution at low success/groundedness rates.",
            UserWarning,
            stacklevel=2,
        )
    return float(total_cost / grounded_correct)


def compute_cgca_for_cost(df: pd.DataFrame, cost_values, min_denominator_warn: int = 30) -> float:
    """Cost per grounded-correct answer for one explicit cost layer.

    Peer-review motivation:
    The benchmark separates model/token-side cost from escalation-adjusted
    workflow cost. CGCA must preserve that distinction and be computed as an
    aggregate ratio for the selected layer.
    """

    import warnings

    grounded_correct = int((df["correct"] & df["grounded"]).sum())
    if grounded_correct == 0:
        return float("inf")
    if grounded_correct < min_denominator_warn:
        warnings.warn(
            f"compute_cgca_for_cost: only {grounded_correct} grounded-correct answers "
            f"(threshold={min_denominator_warn}). CGCA may be unstable.",
            UserWarning,
            stacklevel=2,
        )
    return float(np.asarray(cost_values, dtype=float).sum() / grounded_correct)


def compute_escalation_adjusted_cost(df: pd.DataFrame) -> float:
    """Mean escalation-adjusted workflow cost per request.

    EAC = model_cost + retrieval_cost + tool_cost + human_review_cost + rework_cost

    Peer-review motivation:
    Reviewers noted that EAC was defined but not clearly distinguished from raw
    model or total cost. This implementation makes EAC the full workflow cost
    including human review and rework, allowing it to be compared against
    model-only cost.
    """

    eac_cols = ["cost_model", "cost_retrieval", "cost_tool", "cost_human_review", "cost_rework"]
    available = [c for c in eac_cols if c in df.columns]
    if available:
        return float(df[available].sum(axis=1).mean())
    if "cost_total" in df.columns:
        return float(df["cost_total"].mean())
    return 0.0


def compute_model_only_cost(df: pd.DataFrame) -> float:
    """Mean model-side cost excluding human review and rework.

    Peer-review motivation:
    This metric is reported beside EAC to show whether apparent model savings
    are offset by human review or rework overhead.
    """

    model_cols = ["cost_model", "cost_retrieval", "cost_tool"]
    available = [c for c in model_cols if c in df.columns]
    if available:
        return float(df[available].sum(axis=1).mean())
    if "cost_model" in df.columns:
        return float(df["cost_model"].mean())
    return 0.0


def compute_all_metrics(df: pd.DataFrame) -> dict:
    """Compute the benchmark metric set used by summary reporting.

    Peer-review motivation:
    Adding model-only cost and EAC gap requires a single audited path so new
    metrics cannot be silently dropped before CSV/LaTeX output.
    """

    eac = compute_escalation_adjusted_cost(df)
    model_only = compute_model_only_cost(df)
    model_side_cost = df[["cost_model", "cost_retrieval", "cost_tool"]].sum(axis=1)
    cgca_workflow = compute_cgca_for_cost(df, df["cost_total"])
    cgca_model = compute_cgca_for_cost(df, model_side_cost)
    expected_tool_calls = float(df["tool_calls_expected"].sum())
    return {
        "mean_cost_per_task": float(df["cost_total"].mean()),
        "cgca": cgca_workflow,
        "cgca_workflow": cgca_workflow,
        "cgca_model": cgca_model,
        "tei_1m": tei_1m(df["success"], df["total_tokens"]),
        "success_rate": float(df["success"].mean()),
        "groundedness_rate": float(df["grounded"].mean()),
        "p95_latency": float(np.percentile(df["latency_seconds"], 95)),
        "raf": np.nan if expected_tool_calls == 0 else float(df["tool_calls_actual"].sum() / expected_tool_calls),
        "rwr": compute_rwr(df),
        "prompt_tax": prompt_tax(df["fixed_prompt_tokens"], df["total_tokens"]),
        "escalation_adjusted_cost": eac,
        "model_only_cost": model_only,
        "eac_vs_model_gap": eac - model_only,
    }
