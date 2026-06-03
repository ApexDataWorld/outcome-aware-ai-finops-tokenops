from pathlib import Path


if __name__ == "__main__":
    preserve = {"cost_accounting_diagnostic_before.csv"}
    manifest = Path("results_manifest.json")
    if manifest.exists():
        manifest.unlink()
    for folder in ["results/tables", "results/figures", "results/traces", "results/reports"]:
        p = Path(folder)
        p.mkdir(parents=True, exist_ok=True)
        for child in p.iterdir():
            if child.name != ".gitkeep" and child.name not in preserve and child.is_file():
                child.unlink()
