from __future__ import annotations

import json
import os
from datetime import date
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tokenops.core.simulator import load_yaml


ARTIFACTS = [
    {
        "path": "results/tables/main_evaluation.csv",
        "description": "Primary benchmark summary for C0-C5 plus C3a configurations",
        "generated_by": "experiments/run_tokenops_benchmark.py",
        "used_in_paper": "Main results table",
    },
    {
        "path": "results/tables/statistical_tests.csv",
        "description": "Statistical comparisons with multiple-testing correction and two-layer CGCA tests",
        "generated_by": "experiments/run_tokenops_benchmark.py",
        "used_in_paper": "Statistical validation section",
    },
    {
        "path": "results/tables/ablation.csv",
        "description": "Configuration deltas relative to C0 baseline",
        "generated_by": "experiments/run_ablation_analysis.py",
        "used_in_paper": "Ablation section",
    },
    {
        "path": "results/tables/pareto_frontier.csv",
        "description": "Pareto indicators for cost, quality, groundedness, and latency views",
        "generated_by": "experiments/run_pareto_analysis.py",
        "used_in_paper": "Pareto analysis section",
    },
    {
        "path": "results/tables/sensitivity_oat.csv",
        "description": "Seven one-at-a-time sensitivity slices",
        "generated_by": "experiments/run_sensitivity_analysis.py",
        "used_in_paper": "Sensitivity analysis section",
    },
    {
        "path": "results/tables/cost_accounting_diagnostics.csv",
        "description": "Reviewer-facing post-fix cost accounting diagnostics",
        "generated_by": "scripts/cost_accounting_diagnostic.py",
        "used_in_paper": "Artifact verification and internal audit",
    },
    {
        "path": "results/traces/trace_summary.json",
        "description": "Compact summary of full JSONL trace output",
        "generated_by": "scripts/cost_accounting_diagnostic.py",
        "used_in_paper": "Artifact verification",
    },
    {
        "path": "results/figures/cost_per_task_by_config.png",
        "description": "Cost per task figure",
        "generated_by": "experiments/run_tokenops_benchmark.py",
        "used_in_paper": "Main results figure",
    },
    {
        "path": "paper/tables/main_evaluation.tex",
        "description": "LaTeX-ready primary benchmark table",
        "generated_by": "experiments/run_tokenops_benchmark.py",
        "used_in_paper": "Main results table",
    },
]


if __name__ == "__main__":
    cfg = load_yaml("configs/global.yaml")
    num_requests = int(os.getenv("TOKENOPS_NUM_REQUESTS") or cfg.get("num_requests", 10000))
    manifest = {
        "generated_at": date.today().isoformat(),
        "repository": "outcome-aware-ai-finops-tokenops",
        "paper": "TokenOps: Outcome-Aware AI FinOps for Enterprise LLM Systems",
        "artifact_version": "v0.1.0",
        "seed": cfg.get("seed", 2026),
        "num_requests": num_requests,
        "artifacts": ARTIFACTS,
    }
    Path("results_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("Wrote results_manifest.json")
