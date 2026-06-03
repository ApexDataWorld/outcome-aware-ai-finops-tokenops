from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tokenops.core.pricing import load_pricing
from tokenops.core.simulator import Simulator, load_yaml
from tokenops.evaluation.plotting import sensitivity_heatmap
from tokenops.evaluation.reporting import save_table_pair
from tokenops.metrics.token_metrics import compute_cgca
from tokenops.workloads.synthetic_data import generate_workloads


def stable_seed_offset(label: str, i: int) -> int:
    """Return deterministic seed offset for sensitivity slices.

    Peer-review motivation:
    Python's built-in hash is randomized across processes, so sensitivity runs
    need an explicit stable offset to remain reproducible across machines.
    """

    return (sum(ord(ch) for ch in label) + i * 37) % 10000


def main() -> None:
    """Run 2D and seven-slice OAT sensitivity analyses.

    Peer-review motivation:
    Reviewers asked that sensitivity scope match the paper text, including
    separate routing low/high thresholds and confidence escalation threshold.
    """

    parser = argparse.ArgumentParser()
    parser.add_argument("--n-requests", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="results")
    args = parser.parse_args()

    global_cfg = load_yaml("configs/global.yaml")
    base_cfg = load_yaml("configs/configs_full_tokenops.yaml")
    pricing = load_pricing()
    tasks = generate_workloads(args.n_requests, args.seed)

    def run_cfg(cfg_override: dict, seed_offset: int = 0) -> dict:
        cfg = dict(base_cfg)
        cfg.update(cfg_override)
        sim = Simulator(pricing, global_cfg, seed=args.seed + seed_offset)
        df = pd.DataFrame(sim.run(tasks, cfg))
        return {
            "cgca": round(compute_cgca(df), 5),
            "mean_cost": round(float(df["cost_total"].mean()), 5),
            "success_rate": round(float(df["success"].mean()), 4),
            "p95_latency": round(float(np.percentile(df["latency_seconds"], 95)), 4),
        }

    heatmap_rows = []
    for cache_threshold in [0.65, 0.75, 0.85]:
        for output_cap in [180, 280, 380]:
            metrics = run_cfg(
                {"cache_threshold": cache_threshold, "max_output_tokens": output_cap},
                seed_offset=int(cache_threshold * 100) + output_cap,
            )
            heatmap_rows.append({
                "cache_threshold": cache_threshold,
                "output_token_cap": output_cap,
                **metrics,
            })
    heatmap_df = pd.DataFrame(heatmap_rows)
    save_table_pair(heatmap_df, f"{args.output_dir}/tables/sensitivity_analysis.csv", "paper/tables/sensitivity_analysis.tex")
    heatmap_df.to_csv(f"{args.output_dir}/tables/sensitivity.csv", index=False)
    heatmap_df.to_csv(f"{args.output_dir}/tables/cache_threshold_sensitivity.csv", index=False)
    sensitivity_heatmap(f"{args.output_dir}/tables/cache_threshold_sensitivity.csv")

    oat_params = {
        "cache_threshold": {"key": "cache_threshold", "values": [0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]},
        "routing_low_max": {"key": "routing_low_max", "values": [0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60]},
        "routing_high_min": {"key": "routing_high_min", "values": [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.85]},
        "max_retries": {"key": "max_retries", "values": [1, 2, 3, 5, 8, 12]},
        "top_k_context": {"key": "rag_top_k_final", "values": [2, 3, 4, 6, 8, 10, 12]},
        "output_cap": {"key": "max_output_tokens", "values": [100, 180, 280, 380, 512, 1024, 2048]},
        "confidence_escalation_threshold": {"key": "confidence_escalation_threshold", "values": [0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85]},
    }
    oat_rows = []
    for param_label, spec in oat_params.items():
        for i, value in enumerate(spec["values"]):
            metrics = run_cfg({spec["key"]: value}, seed_offset=stable_seed_offset(param_label, i))
            oat_rows.append({
                "parameter": param_label,
                "config_key": spec["key"],
                "value": value,
                **metrics,
            })
    oat_df = pd.DataFrame(oat_rows)
    save_table_pair(oat_df, f"{args.output_dir}/tables/sensitivity_oat.csv", "paper/tables/sensitivity_oat.tex")
    print("Sensitivity analysis complete.")
    print(heatmap_df.to_string(index=False))
    print(oat_df.to_string(index=False))


if __name__ == "__main__":
    main()
