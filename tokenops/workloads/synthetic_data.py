from __future__ import annotations

import numpy as np

from tokenops.core.types import Task
from tokenops.core.risk import infer_risk


def _make_task(i: int, workload: str, rng: np.random.Generator) -> Task:
    complexity = float(rng.beta(2.0, 2.0))
    if workload == "classification":
        base_in, out, fixed, ctx, rel, tools = rng.integers(80, 240), 24, 42, 0, 0, 0
    elif workload == "summarization":
        base_in, out, fixed, ctx, rel, tools = rng.integers(1500, 4200), rng.integers(180, 520), 110, 0, 0, 0
    elif workload == "rag_qa":
        ctx = int(rng.integers(800, 3200))
        rel = int(ctx * rng.uniform(0.35, 0.75))
        base_in, out, fixed, tools = rng.integers(120, 420) + ctx, rng.integers(70, 220), 130, 0
    else:
        ctx = int(rng.integers(300, 1200))
        rel = int(ctx * rng.uniform(0.45, 0.85))
        base_in, out, fixed, tools = rng.integers(350, 900) + ctx, rng.integers(80, 260), 160, int(rng.integers(1, 4))
        complexity = max(complexity, 0.55)
    entity = f"USER_SYNTH_{i % 700:03d}" if workload != "rag_qa" else f"DOC_{i % 300:04d}"
    policy = f"POLICY_v{1 + (i % 3)}"
    signature = f"{workload}_{i % 500:04d}"
    return Task(
        request_id=f"REQ_{i:06d}",
        workload_type=workload,
        task_complexity=complexity,
        risk_tier=infer_risk(workload, complexity),
        input_tokens=int(base_in),
        expected_output_tokens=int(out),
        fixed_prompt_tokens=int(fixed),
        context_tokens_total=int(ctx),
        context_tokens_relevant=int(rel),
        tool_calls_expected=int(tools),
        entity_key=entity,
        policy_version=policy,
        signature=signature,
    )


def generate_workloads(n: int = 10000, seed: int = 2026) -> list[Task]:
    rng = np.random.default_rng(seed)
    workloads = rng.choice(
        ["classification", "summarization", "rag_qa", "tool_agent"],
        size=n,
        p=[0.35, 0.25, 0.25, 0.15],
    )
    return [_make_task(i, str(w), rng) for i, w in enumerate(workloads)]
