import pandas as pd
import pytest

from tokenops.core.pricing import load_pricing
from tokenops.core.simulator import Simulator, load_configurations, load_yaml
from tokenops.workloads.synthetic_data import generate_workloads


def _small_trace_df(n: int = 400, seed: int = 42) -> pd.DataFrame:
    """Generate a deterministic trace sample for cost-accounting regression tests."""

    global_cfg = load_yaml("configs/global.yaml")
    tasks = generate_workloads(n, seed)
    sim = Simulator(load_pricing(), global_cfg, seed)
    rows = []
    for cfg in load_configurations():
        rows.extend(sim.run(tasks, cfg))
    return pd.DataFrame(rows)


def test_cost_total_equals_component_sum_for_generated_traces():
    """Every generated trace row must satisfy cost_total == component cost sum.

    This guards against cache/governance ordering bugs where validated cache hits
    reset total cost but leave human-review or rework components populated.
    """

    df = _small_trace_df()
    component_sum = df[["cost_model", "cost_retrieval", "cost_tool", "cost_human_review", "cost_rework"]].sum(axis=1)
    max_diff = (df["cost_total"] - component_sum).abs().max()
    assert max_diff < 1e-9


def test_validated_cache_hits_do_not_retain_human_review_cost():
    """Validated cache hits should not retain human escalation cost or flags."""

    df = _small_trace_df(n=1000)
    hits = df[df["cache_hit"] & df["cache_validated"]]
    if hits.empty:
        pytest.skip("No validated cache hits in deterministic sample")
    assert (hits["cost_human_review"] == 0).all()
    assert (hits["cost_rework"] == 0).all()
    assert (~hits["human_escalated"]).all()
    assert hits["policy_compliant"].all()
    assert (hits["escalation_reason"].fillna("") == "").all()
    assert (hits["governance_confidence"] == 1.0).all()
