from __future__ import annotations

from tokenops.core.risk import route_model_tier


class RiskRouter:
    """Configurable risk router for abstract model-tier selection.

    Peer-review motivation:
    Routing thresholds must be observable and configurable to isolate C3a
    routing-only behavior from context optimization.
    """

    def __init__(self, low_max: float = 0.35, high_min: float = 0.70, confidence_threshold: float = 0.70):
        self.low_max = low_max
        self.high_min = high_min
        self.confidence_threshold = confidence_threshold

    def route(self, risk_tier: str, complexity: float) -> str:
        return route_model_tier(complexity, risk_tier, self.low_max, self.high_min).value

    def should_escalate(self, confidence: float, risk_tier: str, threshold: float | None = None) -> bool:
        return risk_tier == "high" and confidence < (self.confidence_threshold if threshold is None else threshold)
