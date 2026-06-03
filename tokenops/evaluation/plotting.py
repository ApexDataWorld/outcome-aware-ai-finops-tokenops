from __future__ import annotations

from pathlib import Path
import os

Path(".matplotlib-cache").mkdir(exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(Path(".matplotlib-cache").resolve()))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from tokenops.metrics.token_metrics import token_waste_breakdown


FIGS = [
    "cost_per_task_by_config", "cgca_by_config", "tei_by_config", "pareto_cost_success",
    "pareto_cost_groundedness", "raf_by_config", "rwr_by_config", "prompt_tax_by_config",
    "token_waste_breakdown", "cache_threshold_sensitivity",
]


def _save(fig, name: str) -> None:
    out = Path("results/figures")
    out.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out / f"{name}.png", dpi=160)
    fig.savefig(out / f"{name}.pdf")
    plt.close(fig)


def bar(summary: pd.DataFrame, col: str, name: str, title: str, ylabel: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(summary["configuration"], summary[col])
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", rotation=30)
    _save(fig, name)


def pareto(summary: pd.DataFrame, x: str, y: str, name: str, title: str) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.scatter(summary[x], summary[y])
    for _, row in summary.iterrows():
        ax.annotate(row["configuration"], (row[x], row[y]), fontsize=8)
    ax.set_title(title)
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    _save(fig, name)


def waste(df: pd.DataFrame) -> None:
    parts = pd.DataFrame([token_waste_breakdown(g) | {"configuration": c} for c, g in df.groupby("configuration")])
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bottom = None
    x = parts["configuration"]
    for col in ["irrelevant_context_tokens", "retry_output_tokens", "fixed_prompt_tokens"]:
        ax.bar(x, parts[col], bottom=bottom, label=col)
        bottom = parts[col] if bottom is None else bottom + parts[col]
    ax.set_title("Token waste breakdown")
    ax.set_ylabel("Tokens")
    ax.tick_params(axis="x", rotation=30)
    ax.legend()
    _save(fig, "token_waste_breakdown")


def sensitivity_heatmap(path: str = "results/tables/cache_threshold_sensitivity.csv") -> None:
    data = pd.read_csv(path)
    pivot = data.pivot(index="cache_threshold", columns="output_token_cap", values="cgca")
    fig, ax = plt.subplots(figsize=(6, 4.5))
    im = ax.imshow(pivot.values, aspect="auto", origin="lower")
    ax.set_title("Cache threshold sensitivity vs CGCA")
    ax.set_xlabel("Output token cap")
    ax.set_ylabel("Cache threshold")
    ax.set_xticks(range(len(pivot.columns)), pivot.columns)
    ax.set_yticks(range(len(pivot.index)), [f"{x:.2f}" for x in pivot.index])
    fig.colorbar(im, ax=ax, label="CGCA")
    _save(fig, "cache_threshold_sensitivity")


def make_required_figures(df: pd.DataFrame, summary: pd.DataFrame) -> None:
    bar(summary, "mean_cost_per_task", "cost_per_task_by_config", "Cost per task by configuration", "Mean cost per task")
    bar(summary, "cgca", "cgca_by_config", "Cost per grounded correct answer", "CGCA")
    bar(summary, "tei_1m", "tei_by_config", "Token efficiency per million tokens", "TEI per 1M tokens")
    pareto(summary, "mean_cost_per_task", "success_rate", "pareto_cost_success", "Cost vs success Pareto frontier")
    pareto(summary, "mean_cost_per_task", "groundedness_rate", "pareto_cost_groundedness", "Cost vs groundedness Pareto frontier")
    bar(summary, "raf", "raf_by_config", "Retry amplification factor", "RAF")
    bar(summary, "rwr", "rwr_by_config", "Retrieval waste rate", "RWR")
    bar(summary, "prompt_tax", "prompt_tax_by_config", "Prompt tax by configuration", "Prompt tax")
    waste(df)
