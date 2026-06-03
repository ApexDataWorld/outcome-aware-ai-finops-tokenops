from __future__ import annotations

import numpy as np


def p95_latency(latencies) -> float:
    return float(np.percentile(latencies, 95)) if len(latencies) else 0.0
