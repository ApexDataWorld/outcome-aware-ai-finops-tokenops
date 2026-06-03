import math

import pandas as pd

from tokenops.evaluation.reporting import statistical_tests, workload_summary


def test_workload_raf_nan_when_expected_tool_calls_zero():
    df = pd.DataFrame({
        "workload_type": ["classification", "classification"],
        "configuration": ["C0_baseline", "C0_baseline"],
        "cost_total": [1.0, 1.0],
        "correct": [True, True],
        "grounded": [True, True],
        "success": [True, True],
        "latency_seconds": [1.0, 2.0],
        "tool_calls_actual": [3, 4],
        "tool_calls_expected": [0, 0],
        "context_tokens_irrelevant": [0, 0],
        "context_tokens_total": [0, 0],
    })
    out = workload_summary(df)
    assert math.isnan(out.loc[0, "raf"])


def test_statistical_rwr_in_rate_units_for_context_requests():
    base = pd.DataFrame({
        "request_id": ["a", "b"],
        "configuration": ["C0_baseline", "C0_baseline"],
        "cost_total": [1.0, 1.0],
        "latency_seconds": [1.0, 1.0],
        "success": [True, True],
        "grounded": [True, True],
        "correct": [True, True],
        "tool_calls_actual": [1, 1],
        "tool_calls_expected": [1, 1],
        "context_tokens_irrelevant": [50, 40],
        "context_tokens_total": [100, 100],
        "total_tokens": [100, 100],
    })
    comp = base.copy()
    comp["configuration"] = "C2_context_optimized"
    comp["context_tokens_irrelevant"] = [25, 30]
    df = pd.concat([base, comp], ignore_index=True)
    out = statistical_tests(df)
    rwr = out[(out["metric"] == "rwr") & (out["comparison"] == "C2_context_optimized_vs_C0_baseline")].iloc[0]
    assert -0.26 < rwr["ci_lower"] < -0.09
    assert -0.26 < rwr["ci_upper"] < -0.09
    assert rwr["population"] == "context_requests"
