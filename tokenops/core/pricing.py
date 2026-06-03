from __future__ import annotations

from pathlib import Path
import yaml


def load_pricing(path: str | Path = "configs/pricing.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)["model_tiers"]


def model_cost(input_tokens: int, output_tokens: int, tier: dict) -> float:
    cost = (input_tokens / 1000.0) * tier["input_price_per_1k"]
    cost += (output_tokens / 1000.0) * tier["output_price_per_1k"]
    return max(float(cost), 0.0)
