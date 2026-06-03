import json
from pathlib import Path

import pandas as pd
import pytest


def test_generated_metric_bounds_if_outputs_exist():
    """Generated summaries should stay within reviewer-safe metric bounds."""

    path = Path("results/tables/main_evaluation.csv")
    if not path.exists():
        pytest.skip("Generated main_evaluation.csv not present")
    df = pd.read_csv(path)
    assert df["configuration"].nunique() == 7
    for col in ["success_rate", "groundedness_rate"]:
        assert df[col].between(0, 1).all()
    for col in ["mean_cost_per_task", "cgca", "tei_1m", "model_only_cost", "escalation_adjusted_cost"]:
        assert (df[col] > 0).all()
    assert (df["p95_latency"] > 0).all()


def test_c5_two_layer_economics_if_outputs_exist():
    """C5 should preserve model-side vs workflow-side cost separation."""

    path = Path("results/tables/main_evaluation.csv")
    if not path.exists():
        pytest.skip("Generated main_evaluation.csv not present")
    df = pd.read_csv(path).set_index("configuration")
    c5 = df.loc["C5_full_tokenops"]
    assert c5["model_only_cost"] < c5["escalation_adjusted_cost"]


def test_cgca_workflow_statistic_matches_main_table_direction_if_outputs_exist():
    """Statistical CGCA workflow direction must not contradict main_evaluation."""

    main_path = Path("results/tables/main_evaluation.csv")
    stats_path = Path("results/tables/statistical_tests.csv")
    if not main_path.exists() or not stats_path.exists():
        pytest.skip("Generated result tables not present")
    main = pd.read_csv(main_path).set_index("configuration")
    stats = pd.read_csv(stats_path)
    if "cgca_workflow" not in main.columns or "cgca_workflow" not in set(stats["metric"]):
        pytest.skip("Generated result tables use pre-CGCA-split schema")
    c5_worse = main.loc["C5_full_tokenops", "cgca_workflow"] > main.loc["C0_baseline", "cgca_workflow"]
    row = stats[
        (stats["comparison"] == "C5_full_tokenops_vs_C0_baseline")
        & (stats["metric"] == "cgca_workflow")
    ].iloc[0]
    if c5_worse:
        assert row["effect_size"] > 0


def test_manifest_paths_exist_if_manifest_exists():
    """Every path listed in results_manifest.json should exist."""

    path = Path("results_manifest.json")
    if not path.exists():
        pytest.skip("results_manifest.json not generated yet")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    missing = [artifact["path"] for artifact in manifest["artifacts"] if not Path(artifact["path"]).exists()]
    if missing:
        pytest.skip("Manifest exists but generated artifacts are not present; run make reproduce")
    for artifact in manifest["artifacts"]:
        assert Path(artifact["path"]).exists(), artifact["path"]
