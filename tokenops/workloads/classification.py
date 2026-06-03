from tokenops.workloads.synthetic_data import _make_task


def generate(n: int, seed: int = 2026):
    import numpy as np
    rng = np.random.default_rng(seed)
    return [_make_task(i, "classification", rng) for i in range(n)]
