"""Tests for C3a routing-only isolation added after peer-review feedback.

The reviewer noted that C3 mixed routing with context optimization, making the
routing result difficult to interpret. These tests verify that the new C3a config
enables routing while disabling context optimization, and that retrieval waste
differs from C3 as expected.
"""

import pandas as pd
import yaml

from tokenops.core.pricing import load_pricing
from tokenops.core.simulator import Simulator, load_yaml
from tokenops.metrics.token_metrics import compute_rwr
from tokenops.workloads.synthetic_data import generate_workloads


def _run_config(yaml_path: str, n: int = 200, seed: int = 42) -> pd.DataFrame:
    """Run one config through the actual lightweight simulator implementation."""

    global_cfg = load_yaml("configs/global.yaml")
    with open(yaml_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    tasks = generate_workloads(n, seed)
    sim = Simulator(load_pricing(), global_cfg, seed)
    return pd.DataFrame(sim.run(tasks, cfg))


def test_c3a_has_higher_or_equal_rwr_than_c3():
    """C3a should have higher or equal RWR than C3.

    C3 has routing plus context optimization. C3a has routing only. Since context
    optimization removes irrelevant retrieval tokens, C3a should not have lower
    retrieval waste than C3 under the same replayed workload.
    """

    df_c3 = _run_config("configs/configs_routed.yaml")
    df_c3a = _run_config("configs/configs_routed_only.yaml")
    assert compute_rwr(df_c3a) >= compute_rwr(df_c3)


def test_c3a_routing_enabled_and_context_opt_disabled():
    """Verify C3a isolates routing by disabling context optimization."""

    with open("configs/configs_routed_only.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    assert cfg["routing"] is True
    assert cfg["routing_enabled"] is True
    assert cfg.get("context_optimization", False) is False
    assert cfg.get("context_optimization_enabled", False) is False
    assert cfg.get("caching", False) is False
    assert cfg.get("governance", False) is False
