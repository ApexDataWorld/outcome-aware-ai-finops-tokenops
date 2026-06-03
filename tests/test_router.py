from tokenops.core.routing import RiskRouter


def test_low_risk_routes_to_lightweight():
    assert RiskRouter().route("low", 0.2) == "lightweight_flash"


def test_high_risk_routes_to_premium():
    assert RiskRouter().route("high", 0.6) == "premium_reasoning"


def test_low_confidence_output_escalates():
    assert RiskRouter().should_escalate(0.5, "high", 0.72)


def test_low_risk_high_complexity_routes_to_workhorse():
    """Average-complexity low-risk tasks route to WORKHORSE."""
    from tokenops.core.risk import route_model_tier
    from tokenops.core.types import ModelTier, RiskTier

    assert route_model_tier(0.5, RiskTier.LOW, low_max=0.35, high_min=0.70) == ModelTier.WORKHORSE


def test_very_simple_low_risk_routes_to_lightweight():
    """Only very simple and low-risk tasks route to LIGHTWEIGHT_FLASH."""
    from tokenops.core.risk import route_model_tier
    from tokenops.core.types import ModelTier, RiskTier

    assert route_model_tier(0.20, RiskTier.LOW, low_max=0.35, high_min=0.70) == ModelTier.LIGHTWEIGHT_FLASH


def test_explain_routing_decision_classification_note():
    """Routing explanation should include reviewer-facing classification anomaly note."""
    from tokenops.core.risk import explain_routing_decision
    from tokenops.core.types import RiskTier

    result = explain_routing_decision(0.5, RiskTier.LOW)
    assert result["routed_to"] == "workhorse"
    assert result["routing_driver"] == "task_complexity"
    assert "classification" in result["note"].lower() or "low-risk" in result["note"].lower()
    assert "escalation" in result["note"].lower()
