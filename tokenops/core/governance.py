from __future__ import annotations

from tokenops.core.policy import PolicyEngine


class GovernanceValidator:
    def __init__(self):
        self.policy = PolicyEngine()

    def apply(self, trace: dict) -> dict:
        compliant, reason = self.policy.validate(trace)
        trace["policy_compliant"] = compliant
        if not compliant:
            trace["failure_reason"] = trace.get("failure_reason") or reason
        if trace.get("risk_tier") == "high" and trace.get("confidence", 1.0) < 0.72:
            trace["human_escalated"] = True
            trace["success"] = trace.get("correct", False) and trace.get("grounded", False)
        return trace
