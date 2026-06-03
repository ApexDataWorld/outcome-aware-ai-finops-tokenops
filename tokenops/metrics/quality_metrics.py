from __future__ import annotations

import numpy as np


def success_rate(success) -> float:
    return float(np.mean(success)) if len(success) else 0.0


def groundedness_rate(grounded) -> float:
    return float(np.mean(grounded)) if len(grounded) else 0.0
