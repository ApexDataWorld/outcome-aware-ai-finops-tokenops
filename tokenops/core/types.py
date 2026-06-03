from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class RiskTier(str, Enum):
    """Risk labels used by routing diagnostics and trace generation."""

    LOW = "low"
    MEDIUM = "medium"
    MEDIUM_HIGH = "medium_high"
    HIGH = "high"


class ModelTier(str, Enum):
    """Abstract model-tier labels used by the synthetic benchmark."""

    LIGHTWEIGHT_FLASH = "lightweight_flash"
    WORKHORSE = "workhorse"
    PREMIUM_REASONING = "premium_reasoning"


@dataclass(frozen=True)
class Task:
    request_id: str
    workload_type: str
    task_complexity: float
    risk_tier: str
    input_tokens: int
    expected_output_tokens: int
    fixed_prompt_tokens: int
    context_tokens_total: int
    context_tokens_relevant: int
    tool_calls_expected: int
    entity_key: str
    policy_version: str
    signature: str


@dataclass
class GovernanceResult:
    """Graduated governance result for a TokenOps execution.

    Peer-review motivation:
    The paper originally described governance verification as a binary formal
    constraint, but the simulator uses probabilistic escalation and policy
    compliance behavior. This dataclass makes governance output explicit,
    continuous, and auditable.
    """

    policy_compliant: bool
    human_escalated: bool
    escalation_reason: str
    governance_confidence: float
    cost_human_review: float
    cost_rework: float
