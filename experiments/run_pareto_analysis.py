import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tokenops.evaluation.reporting import save_table_pair
from tokenops.metrics.pareto import is_multiobjective_pareto_efficient, is_pareto_efficient


if __name__ == "__main__":
    summary = pd.read_csv("results/tables/main_evaluation.csv")
    quality = (summary["success_rate"] + summary["groundedness_rate"]) / 2
    objectives = summary[["mean_cost_per_task", "success_rate", "groundedness_rate", "p95_latency"]].to_numpy()
    out = pd.DataFrame({
        "configuration": summary["configuration"],
        "cost": summary["mean_cost_per_task"],
        "success": summary["success_rate"],
        "groundedness": summary["groundedness_rate"],
        "latency": summary["p95_latency"],
        "quality_composite": quality,
        "is_cost_success_pareto": is_pareto_efficient(summary["mean_cost_per_task"], summary["success_rate"]),
        "is_cost_groundedness_pareto": is_pareto_efficient(summary["mean_cost_per_task"], summary["groundedness_rate"]),
        "is_multiobjective_pareto": is_multiobjective_pareto_efficient(objectives, [False, True, True, False]),
        "is_pareto_efficient": is_pareto_efficient(summary["mean_cost_per_task"], quality),
    })
    save_table_pair(out, "results/tables/pareto_frontier.csv", "paper/tables/pareto_frontier.tex")
