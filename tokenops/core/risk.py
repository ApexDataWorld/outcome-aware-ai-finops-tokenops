from __future__ import annotations

from tokenops.core.types import ModelTier, RiskTier


def infer_risk(workload_type: str, complexity: float) -> str:
    if workload_type == "tool_agent" or complexity >= 0.78:
        return "high"
    if workload_type in {"summarization", "rag_qa"} or complexity >= 0.45:
        return "medium"
    return "low"


def _risk_value(risk_tier: str | RiskTier) -> str:
    return risk_tier.value if isinstance(risk_tier, RiskTier) else str(risk_tier)


def get_risk_score(risk_tier: str | RiskTier) -> float:
    """Map a risk label to the scalar used by routing diagnostics.

    Peer-review motivation:
    Reviewer feedback asked that routing anomalies be explainable from the
    route score rather than from a vague "routing failed" claim.
    """

    return {
        "low": 0.15,
        "medium": 0.40,
        "medium_high": 0.65,
        "high": 0.90,
    }.get(_risk_value(risk_tier), 0.40)


def route_model_tier(
    task_complexity: float,
    risk_tier: str | RiskTier,
    low_max: float = 0.35,
    high_min: float = 0.70,
) -> ModelTier:
    """Route a request to an abstract model tier using risk and complexity.

    Peer-review motivation:
    Routing thresholds are now explicit config-controlled quantities so C3a can
    isolate routing behavior without context optimization.
    """

    combined = max(float(task_complexity), get_risk_score(risk_tier))
    if combined < low_max:
        return ModelTier.LIGHTWEIGHT_FLASH
    if combined >= high_min:
        return ModelTier.PREMIUM_REASONING
    return ModelTier.WORKHORSE


def explain_routing_decision(
    task_complexity: float,
    risk_tier: str | RiskTier,
    low_max: float = 0.35,
    high_min: float = 0.70,
) -> dict:
    """Explain a routing decision for reviewer-facing diagnostics.

    Peer-review motivation:
    Reviewers identified an anomaly where the routed C3 configuration increased
    classification workload cost even though classification tasks are short and
    low risk. This diagnostic exposes the routing mechanism: low-risk tasks can
    still route to WORKHORSE when task complexity exceeds the low routing
    threshold. Total workflow cost can then rise when lower correctness or schema
    failures trigger retries or premium escalation overhead.
    """

    risk_score = get_risk_score(risk_tier)
    combined = max(float(task_complexity), risk_score)
    tier = route_model_tier(task_complexity, risk_tier, low_max=low_max, high_min=high_min)
    driver = "task_complexity" if task_complexity >= risk_score else "risk_score"
    risk_value = _risk_value(risk_tier)
    note = ""
    if risk_value == "low":
        note = (
            "Classification-like low-risk tasks have low risk_score, but "
            "task_complexity may exceed the lightweight routing threshold. "
            "When complexity > low_max, the task routes to WORKHORSE instead "
            "of LIGHTWEIGHT_FLASH. Although WORKHORSE is cheaper per token than "
            "PREMIUM, lower correctness or schema failures can trigger retries "
            "or premium escalation, increasing total workflow cost for short tasks."
        )
    return {
        "task_complexity": round(float(task_complexity), 4),
        "risk_score": float(risk_score),
        "combined_score": round(float(combined), 4),
        "routing_driver": driver,
        "routed_to": tier.value,
        "low_max_threshold": float(low_max),
        "high_min_threshold": float(high_min),
        "note": note,
    }
