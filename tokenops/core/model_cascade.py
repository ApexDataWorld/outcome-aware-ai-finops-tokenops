from __future__ import annotations


CASCADE_ORDER = ["lightweight_flash", "workhorse", "premium_reasoning"]


def cascade_model(model_tier: str, confidence: float, threshold: float = 0.72) -> str:
    if confidence >= threshold or model_tier == "premium_reasoning":
        return model_tier
    idx = CASCADE_ORDER.index(model_tier)
    return CASCADE_ORDER[min(idx + 1, len(CASCADE_ORDER) - 1)]
