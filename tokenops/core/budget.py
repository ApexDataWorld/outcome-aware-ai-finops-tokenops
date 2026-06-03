from __future__ import annotations


class BudgetController:
    def __init__(self, max_retries: int = 10, max_cost: float = 999.0, max_tool_calls: int = 999):
        self.max_retries = max_retries
        self.max_cost = max_cost
        self.max_tool_calls = max_tool_calls

    def exceeded(self, retry_count: int, cost: float, tool_calls: int) -> bool:
        return retry_count > self.max_retries or cost > self.max_cost or tool_calls > self.max_tool_calls

    def enforce(self, trace: dict) -> dict:
        trace["budget_exceeded"] = self.exceeded(
            trace.get("retry_count", 0),
            trace.get("cost_total", 0.0),
            trace.get("tool_calls_actual", 0),
        )
        if trace["budget_exceeded"]:
            trace["success"] = False
            trace["failure_reason"] = trace.get("failure_reason") or "budget_exceeded"
        return trace
