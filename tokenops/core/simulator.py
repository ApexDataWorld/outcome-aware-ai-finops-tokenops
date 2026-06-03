from __future__ import annotations

import yaml
import numpy as np
import hashlib

from tokenops.core.budget import BudgetController
from tokenops.core.cache import TokenOpsCache
from tokenops.core.model_cascade import cascade_model
from tokenops.core.pricing import model_cost
from tokenops.core.routing import RiskRouter
from tokenops.core.types import GovernanceResult, Task


CONFIG_FILES = [
    "configs/configs_baseline.yaml",
    "configs/configs_budgeted.yaml",
    "configs/configs_context_optimized.yaml",
    "configs/configs_routed.yaml",
    "configs/configs_routed_only.yaml",
    "configs/configs_cached.yaml",
    "configs/configs_full_tokenops.yaml",
]


def load_yaml(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_configurations() -> list[dict]:
    return [load_yaml(p) for p in CONFIG_FILES]


class Simulator:
    def __init__(self, pricing: dict, global_config: dict, seed: int = 2026):
        self.pricing = pricing
        self.global_config = global_config
        self.seed = seed
        self.router = RiskRouter()

    def run(self, tasks: list[Task], config: dict) -> list[dict]:
        cache = TokenOpsCache()
        rows = []
        for idx, task in enumerate(tasks):
            rows.append(self._simulate_task(task, config, cache, self.seed + idx * 17))
        return rows

    def _simulate_task(self, task: Task, config: dict, cache: TokenOpsCache, seed: int) -> dict:
        config_offset = int(hashlib.sha256(config["configuration"].encode("utf-8")).hexdigest()[:8], 16) % 100000
        rng = np.random.default_rng(seed + config_offset)
        model = config.get("default_model", "premium_reasoning")
        router = RiskRouter(
            low_max=float(config.get("routing_low_max", 0.35)),
            high_min=float(config.get("routing_high_min", 0.70)),
            confidence_threshold=float(config.get("confidence_escalation_threshold", config.get("routing_threshold", 0.70))),
        )
        if config.get("routing"):
            model = router.route(task.risk_tier, task.task_complexity)

        context_total = task.context_tokens_total
        context_rel = task.context_tokens_relevant
        if config.get("context_optimization") and context_total:
            context_total = int(context_total * 0.62)
            context_rel = max(1, int(task.context_tokens_relevant * 0.92))
            context_rel = min(context_rel, context_total)
        context_irrel = max(context_total - context_rel, 0)

        input_tokens = task.input_tokens - task.context_tokens_total + context_total
        input_tokens = min(input_tokens, int(config.get("max_input_tokens", 999999)))
        tier = self.pricing[model]
        output_cap = min(int(config.get("max_output_tokens", tier["max_output_tokens"])), tier["max_output_tokens"])
        output_tokens = int(min(task.expected_output_tokens * rng.uniform(0.82, 1.12), output_cap))

        cache_hit = False
        cache_validated = False
        cache_type = "none"
        cost = model_cost(input_tokens, output_tokens, tier)
        if config.get("caching"):
            semantic_hit, cache_validated, _ = cache.get(task.signature, task.entity_key, task.policy_version)
            exact_likelihood = rng.random() < float(config.get("cache_threshold", 0.8)) * 0.18
            cache_hit = semantic_hit or exact_likelihood
            cache_validated = cache_validated or exact_likelihood
            cache_type = "semantic" if semantic_hit else ("prompt_prefix" if exact_likelihood else "miss")
            if cache_hit and cache_validated:
                output_tokens = max(8, int(output_tokens * 0.08))
                cost = cache.operating_cost

        complexity_penalty = 0.13 * task.task_complexity
        risk_penalty = {"low": 0.00, "medium": 0.025, "high": 0.055}[task.risk_tier]
        correct_p = np.clip(tier["base_correctness"] - complexity_penalty - risk_penalty, 0.05, 0.995)
        ground_p = np.clip(tier["base_groundedness"] - 0.35 * (context_irrel / context_total if context_total else 0) - risk_penalty, 0.05, 0.995)
        confidence = float(np.clip((correct_p + ground_p) / 2 + tier["confidence_bias"] + rng.normal(0, 0.03), 0, 1))
        if config.get("cascade"):
            cascaded = cascade_model(model, confidence, float(config.get("routing_threshold", 0.72)))
            if cascaded != model:
                model = cascaded
                tier = self.pricing[model]
                cost = model_cost(input_tokens, output_tokens, tier)
                correct_p = min(correct_p + 0.04, 0.995)
                ground_p = min(ground_p + 0.03, 0.995)
                confidence = min(confidence + 0.08, 1.0)

        schema_valid = bool(rng.random() > tier["schema_failure_probability"])
        retry_count = int(rng.poisson(tier["retry_probability"] * 3))
        tool_calls_actual = task.tool_calls_expected + retry_count
        correct = bool(rng.random() < correct_p)
        grounded = bool(rng.random() < ground_p)
        success = bool(correct and grounded and schema_valid)

        retrieval_cost = self.global_config["retrieval_cost_per_request"] if task.workload_type == "rag_qa" else 0.0
        tool_cost = tool_calls_actual * self.global_config["tool_cost_per_call"]
        gov = self._run_governance(config, task, correct, grounded, rng, confidence)
        human_escalated = gov.human_escalated
        human_cost = gov.cost_human_review
        rework_cost = gov.cost_rework
        policy_compliant = gov.policy_compliant
        escalation_reason = gov.escalation_reason
        governance_confidence = gov.governance_confidence
        budget_exceeded = False
        failure_reason = "" if success else "quality_or_schema_failure"
        if cache_hit and cache_validated:
            success = True
            correct = True
            grounded = True
            schema_valid = True
            budget_exceeded = False
            human_cost = 0.0
            rework_cost = 0.0
            human_escalated = False
            policy_compliant = True
            escalation_reason = ""
            governance_confidence = 1.0
            failure_reason = ""

        latency = tier["base_latency"] + tier["latency_per_token"] * (input_tokens + output_tokens) + retry_count * 0.15
        if cache_hit and cache_validated:
            latency *= 0.18

        # Keep row-level cost accounting auditable after cache/governance changes.
        total_cost = cost + retrieval_cost + tool_cost + human_cost + rework_cost

        trace = {
            "request_id": task.request_id,
            "workload_type": task.workload_type,
            "configuration": config["configuration"],
            "task_complexity": task.task_complexity,
            "risk_tier": task.risk_tier,
            "model_tier": model,
            "input_tokens": int(input_tokens),
            "output_tokens": int(output_tokens),
            "total_tokens": int(input_tokens + output_tokens),
            "fixed_prompt_tokens": task.fixed_prompt_tokens,
            "context_tokens_total": int(context_total),
            "context_tokens_relevant": int(context_rel),
            "context_tokens_irrelevant": int(context_irrel),
            "tool_calls_expected": task.tool_calls_expected,
            "tool_calls_actual": int(tool_calls_actual),
            "retry_count": int(retry_count),
            "cache_type": cache_type,
            "cache_hit": bool(cache_hit),
            "cache_validated": bool(cache_validated),
            "cost_model": float(cost),
            "cost_retrieval": float(retrieval_cost),
            "cost_tool": float(tool_cost),
            "cost_human_review": float(human_cost),
            "cost_rework": float(rework_cost),
            "cost_total": float(total_cost),
            "latency_seconds": float(latency),
            "success": bool(success),
            "correct": bool(correct),
            "grounded": bool(grounded),
            "policy_compliant": bool(policy_compliant),
            "human_escalated": bool(human_escalated),
            "schema_valid": bool(schema_valid),
            "budget_exceeded": bool(budget_exceeded),
            "failure_reason": failure_reason,
            "escalation_reason": escalation_reason,
            "governance_confidence": governance_confidence,
            "confidence": confidence,
            "seed": seed,
        }
        if config.get("budgeting"):
            trace = BudgetController(
                int(config.get("max_retries", 10)), float(config.get("max_cost", 999)), int(config.get("max_tool_calls", 999))
            ).enforce(trace)
        if config.get("caching") and success:
            cache.set(task.signature, task.entity_key, task.policy_version, {"success": True})
        return trace

    def _run_governance(
        self,
        cfg: dict,
        task: Task,
        correct: bool,
        grounded: bool,
        rng: np.random.Generator,
        confidence: float,
    ) -> GovernanceResult:
        """Run graduated governance check for one simulated execution.

        Peer-review motivation:
        Governance is not a binary gate in the simulator. It is a risk-sensitive,
        probabilistic control that can trigger human review or rework costs.
        This helper makes the governance mechanism explicit and aligns code with
        the paper's revised interpretation of governance confidence.
        """

        risk_score = {"low": 0.15, "medium": 0.40, "medium_high": 0.65, "high": 0.90}.get(task.risk_tier, 0.40)
        human_escalated = False
        human_cost = 0.0
        rework_cost = 0.0
        reason = ""
        governance_confidence = float(np.clip((1.0 - risk_score * 0.5 + confidence) / 2, 0.0, 1.0))

        if cfg.get("governance", False):
            if risk_score >= 0.65 and (not grounded or not correct):
                human_escalated = True
                human_cost = float(self.global_config["human_review_cost"])
                reason = "high_risk_low_quality"
                governance_confidence = min(governance_confidence, 0.40)
            elif risk_score >= 0.40 and not correct and rng.random() < 0.30:
                human_escalated = True
                human_cost = float(self.global_config["human_review_cost"]) * 0.5
                reason = "medium_risk_failed"
                governance_confidence = min(governance_confidence, 0.60)
            policy_compliant = True
        else:
            if not correct or not grounded:
                rework_cost = float(self.global_config["rework_cost"]) * 0.3
            policy_compliant = bool(rng.random() < 0.95)
            reason = "no_governance" if not policy_compliant else ""

        return GovernanceResult(
            policy_compliant=policy_compliant,
            human_escalated=human_escalated,
            escalation_reason=reason,
            governance_confidence=governance_confidence,
            cost_human_review=human_cost,
            cost_rework=rework_cost,
        )
