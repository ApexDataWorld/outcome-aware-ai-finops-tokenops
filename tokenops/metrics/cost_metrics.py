from __future__ import annotations

import numpy as np


def cgca(cost, correct, grounded) -> float:
    denom = float(np.sum(np.asarray(correct) * np.asarray(grounded)))
    return float("inf") if denom == 0 else float(np.sum(cost) / denom)


def escalation_adjusted_cost(model_cost, retrieval_cost, tool_cost, human_review_cost, rework_cost) -> float:
    return float(np.sum(model_cost) + np.sum(retrieval_cost) + np.sum(tool_cost) + np.sum(human_review_cost) + np.sum(rework_cost))


def cache_effective_savings(avoided_cost_from_cache: float, cache_operating_cost: float) -> float:
    return max(float(avoided_cost_from_cache - cache_operating_cost), 0.0)
