from __future__ import annotations

import numpy as np
from scipy import stats


def bootstrap_ci(values, statistic_fn, n_boot: int = 2000, ci: float = 0.95, seed: int = 2026):
    values = np.asarray(values)
    if values.size == 0:
        return (0.0, 0.0)
    rng = np.random.default_rng(seed)
    stats_boot = [statistic_fn(rng.choice(values, size=values.size, replace=True)) for _ in range(n_boot)]
    alpha = (1 - ci) / 2
    return tuple(float(x) for x in np.quantile(stats_boot, [alpha, 1 - alpha]))


def paired_t_test(metric_a, metric_b) -> float:
    metric_a = np.asarray(metric_a, dtype=float)
    metric_b = np.asarray(metric_b, dtype=float)
    if metric_a.size == 0 or np.nanstd(metric_b - metric_a) == 0:
        return float("nan")
    return float(stats.ttest_rel(metric_a, metric_b, nan_policy="omit").pvalue)


def wilcoxon_test(metric_a, metric_b) -> float:
    try:
        return float(stats.wilcoxon(metric_a, metric_b).pvalue)
    except ValueError:
        return 1.0


def mcnemar_test(success_a, success_b) -> float:
    a = np.asarray(success_a, dtype=bool)
    b = np.asarray(success_b, dtype=bool)
    n01 = int(np.sum((~a) & b))
    n10 = int(np.sum(a & (~b)))
    if n01 + n10 == 0:
        return 1.0
    return float(stats.binomtest(min(n01, n10), n01 + n10, 0.5).pvalue)


def effect_size_mean_diff(metric_a, metric_b) -> float:
    diff = np.asarray(metric_b, dtype=float) - np.asarray(metric_a, dtype=float)
    diff = diff[np.isfinite(diff)]
    if diff.size == 0:
        return float("nan")
    sd = float(np.std(diff, ddof=1)) if diff.size > 1 else 0.0
    return 0.0 if sd == 0 else float(np.mean(diff) / sd)


def apply_multiple_testing_correction(
    results: list[dict],
    method: str = "fdr_bh",
    alpha: float = 0.05,
) -> list[dict]:
    """Apply multiple-testing correction to statistical test results.

    Peer-review motivation:
    The benchmark reports many paired tests across configurations and metrics.
    Reviewers noted that uncorrected p-values can overstate evidence strength.
    This function adds corrected p-values and corrected rejection decisions using
    Benjamini-Hochberg FDR by default.
    """

    if not results:
        return results
    valid = [(idx, float(row["p_value"])) for idx, row in enumerate(results) if np.isfinite(row.get("p_value", np.nan))]
    for row in results:
        row["p_value_corrected"] = np.nan
        row["reject_corrected"] = False
        row["correction_method"] = method
    if not valid:
        return results

    from statsmodels.stats.multitest import multipletests

    indices, p_values = zip(*valid)
    reject, p_corrected, _, _ = multipletests(p_values, alpha=alpha, method=method)
    for idx, rej, pc in zip(indices, reject, p_corrected):
        row = results[idx]
        row["p_value_corrected"] = round(float(pc), 6)
        row["reject_corrected"] = bool(rej)
    return results


def bootstrap_cgca_difference(
    baseline_df,
    challenger_df,
    cost_layer: str = "workflow",
    n_bootstrap: int = 1000,
    seed: int = 2026,
) -> dict:
    """Bootstrap aggregate CGCA difference for one cost layer.

    Peer-review motivation:
    CGCA is an aggregate ratio. A per-row test can reverse the sign and
    contradict the main table. This resamples paired request IDs and computes
    challenger-minus-baseline aggregate CGCA. Lower CGCA is better.
    """

    base = baseline_df.sort_values("request_id").reset_index(drop=True)
    comp = challenger_df.sort_values("request_id").reset_index(drop=True)
    if len(base) != len(comp):
        raise ValueError("baseline and challenger must have the same number of paired rows")

    def costs(df):
        if cost_layer == "model":
            cols = [c for c in ["cost_model", "cost_retrieval", "cost_tool"] if c in df.columns]
            return df[cols].sum(axis=1) if cols else df["cost_total"]
        if cost_layer == "workflow":
            return df["cost_total"]
        raise ValueError(f"Unknown cost_layer: {cost_layer}")

    def cgca(df):
        denom = int((df["correct"] & df["grounded"]).sum())
        return float("inf") if denom == 0 else float(costs(df).sum() / denom)

    rng = np.random.default_rng(seed)
    n = len(base)
    diffs = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        diff = cgca(comp.iloc[idx]) - cgca(base.iloc[idx])
        if np.isfinite(diff):
            diffs.append(diff)
    diffs = np.asarray(diffs, dtype=float)
    if diffs.size == 0:
        return {"effect_size": np.nan, "ci_lower": np.nan, "ci_upper": np.nan, "p_value": np.nan}
    p_value = min(1.0, 2.0 * min(float(np.mean(diffs <= 0)), float(np.mean(diffs >= 0))))
    return {
        "effect_size": float(np.mean(diffs)),
        "ci_lower": float(np.quantile(diffs, 0.025)),
        "ci_upper": float(np.quantile(diffs, 0.975)),
        "p_value": p_value,
    }
