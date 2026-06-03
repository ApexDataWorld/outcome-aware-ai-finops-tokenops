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

    indices, p_values = zip(*valid)
    order = np.argsort(p_values)
    sorted_p = np.asarray(p_values)[order]
    m = len(sorted_p)
    adjusted = np.empty(m, dtype=float)
    running = 1.0
    for rank_idx in range(m - 1, -1, -1):
        rank = rank_idx + 1
        running = min(running, sorted_p[rank_idx] * m / rank)
        adjusted[rank_idx] = running
    reject = adjusted <= alpha
    for sorted_pos, original_pos in enumerate(order):
        row = results[indices[original_pos]]
        row["p_value_corrected"] = round(float(min(adjusted[sorted_pos], 1.0)), 6)
        row["reject_corrected"] = bool(reject[sorted_pos])
    return results
