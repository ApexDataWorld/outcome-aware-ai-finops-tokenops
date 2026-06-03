from __future__ import annotations

import numpy as np


def is_pareto_efficient(costs, qualities) -> np.ndarray:
    costs = np.asarray(costs, dtype=float)
    qualities = np.asarray(qualities, dtype=float)
    efficient = np.ones(costs.shape[0], dtype=bool)
    for i in range(costs.shape[0]):
        dominated = (costs <= costs[i]) & (qualities >= qualities[i]) & ((costs < costs[i]) | (qualities > qualities[i]))
        if np.any(dominated):
            efficient[i] = False
    return efficient


def is_multiobjective_pareto_efficient(objectives: np.ndarray, maximize: list[bool]) -> np.ndarray:
    """Return Pareto-efficient points for mixed minimization/maximization objectives."""
    values = np.asarray(objectives, dtype=float).copy()
    for idx, should_maximize in enumerate(maximize):
        if should_maximize:
            values[:, idx] = -values[:, idx]
    efficient = np.ones(values.shape[0], dtype=bool)
    for i in range(values.shape[0]):
        dominated = np.all(values <= values[i], axis=1) & np.any(values < values[i], axis=1)
        if np.any(dominated):
            efficient[i] = False
    return efficient
