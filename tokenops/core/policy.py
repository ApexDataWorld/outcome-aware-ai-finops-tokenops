from __future__ import annotations


class PolicyEngine:
    """Small policy wrapper for request-level governance checks."""

    def validate(self, trace: dict) -> tuple[bool, str]:
        if trace.get("risk_tier") == "high" and not trace.get("schema_valid", True):
            return False, "schema_invalid_high_risk"
        if trace.get("budget_exceeded", False):
            return False, "budget_exceeded"
        return True, ""
