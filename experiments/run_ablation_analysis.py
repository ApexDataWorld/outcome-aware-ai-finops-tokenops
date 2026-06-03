from pathlib import Path
import sys
import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tokenops.evaluation.reporting import ablation_table, save_table_pair, summarize
from tokenops.core.risk import explain_routing_decision
from tokenops.core.types import RiskTier


if __name__ == "__main__":
    traces = pd.read_json("results/traces/tokenops_traces.jsonl", lines=True)
    table = ablation_table(summarize(traces))
    save_table_pair(table, "results/tables/ablation.csv", "paper/tables/ablation.tex")
    rng_diag = np.random.default_rng(42)
    complexities = rng_diag.beta(2.0, 2.0, size=1000)
    diag_df = pd.DataFrame([
        explain_routing_decision(c, RiskTier.LOW, low_max=0.35, high_min=0.70)
        for c in complexities
    ])
    tier_counts = diag_df["routed_to"].value_counts().reset_index()
    tier_counts.columns = ["routed_to", "count"]
    tier_counts["pct"] = (tier_counts["count"] / len(diag_df) * 100).round(1)
    tier_counts["workload"] = "classification"
    tier_counts["config"] = "C3_routed"
    tier_counts["note"] = (
        "Beta(2,2) complexity distribution causes many low-risk tasks to route above low_max=0.35, "
        "landing on WORKHORSE instead of LIGHTWEIGHT_FLASH. Total cost can increase when lower "
        "correctness or schema failures trigger retries or premium escalation overhead."
    )
    save_table_pair(
        tier_counts,
        "results/tables/routing_diagnosis_classification.csv",
        "paper/tables/routing_diagnosis_classification.tex",
    )
    Path("paper/latex").mkdir(parents=True, exist_ok=True)
