from pathlib import Path
import shutil
import pandas as pd


TABLE_MAP = {
    "paper/tables/main_evaluation.tex": "paper/latex/tokenops_results_table.tex",
    "paper/tables/ablation.tex": "paper/latex/tokenops_ablation_table.tex",
    "paper/tables/pareto_frontier.tex": "paper/latex/tokenops_pareto_summary.tex",
}


def ensure_metrics_definitions() -> None:
    path = Path("paper/latex/tokenops_metrics_definitions.tex")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\\begin{align}\n"
        "TEI_{1M} &= \\frac{\\sum_i success_i}{\\sum_i(input_i+output_i)} \\times 1{,}000{,}000\\\\\n"
        "CGCA &= \\frac{\\sum_i cost_i}{\\sum_i correct_i \\cdot grounded_i}\\\\\n"
        "RAF &= \\frac{actual\\ tool\\ calls}{expected\\ tool\\ calls}\\\\\n"
        "RWR &= \\frac{irrelevant\\ context\\ tokens}{total\\ context\\ tokens}\\\\\n"
        "PT &= \\frac{fixed\\ system\\ prompt\\ tokens}{total\\ tokens\\ per\\ request}\n"
        "\\end{align}\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    Path("paper/latex").mkdir(parents=True, exist_ok=True)
    for src, dst in TABLE_MAP.items():
        if Path(src).exists() and Path(src).stat().st_size:
            shutil.copyfile(src, dst)
    ensure_metrics_definitions()
    if Path("results/tables/main_evaluation.csv").exists():
        df = pd.read_csv("results/tables/main_evaluation.csv")
        Path("results/reports").mkdir(parents=True, exist_ok=True)
        Path("results/reports/main_evaluation.md").write_text(df.to_csv(index=False), encoding="utf-8")
