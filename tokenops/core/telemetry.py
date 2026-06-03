from __future__ import annotations

import json
from pathlib import Path


TRACE_FIELDS = [
    "request_id", "workload_type", "configuration", "task_complexity", "risk_tier", "model_tier",
    "input_tokens", "output_tokens", "total_tokens", "fixed_prompt_tokens", "context_tokens_total",
    "context_tokens_relevant", "context_tokens_irrelevant", "tool_calls_expected", "tool_calls_actual",
    "retry_count", "cache_type", "cache_hit", "cache_validated", "cost_model", "cost_retrieval",
    "cost_tool", "cost_human_review", "cost_rework", "cost_total", "latency_seconds", "success",
    "correct", "grounded", "policy_compliant", "human_escalated", "schema_valid", "budget_exceeded",
    "failure_reason", "escalation_reason", "governance_confidence", "confidence", "seed",
]


def write_jsonl(rows: list[dict], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps({k: row.get(k) for k in TRACE_FIELDS}, sort_keys=True) + "\n")
