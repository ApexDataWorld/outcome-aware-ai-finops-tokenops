from tokenops.core.budget import BudgetController


def test_budget_stops_when_max_retries_exceeded():
    b = BudgetController(max_retries=1)
    assert b.exceeded(retry_count=2, cost=0.0, tool_calls=0)


def test_budget_stops_when_max_cost_exceeded():
    b = BudgetController(max_cost=0.01)
    assert b.exceeded(retry_count=0, cost=0.02, tool_calls=0)


def test_budget_flags_budget_exceeded():
    trace = {"retry_count": 2, "cost_total": 0.0, "tool_calls_actual": 0, "success": True}
    out = BudgetController(max_retries=1).enforce(trace)
    assert out["budget_exceeded"] is True
    assert out["success"] is False
