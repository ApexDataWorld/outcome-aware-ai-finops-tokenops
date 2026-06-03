import numpy as np

from tokenops.metrics.pareto import is_multiobjective_pareto_efficient, is_pareto_efficient


def test_dominated_configurations_identified():
    efficient = is_pareto_efficient([1, 2, 3], [0.9, 0.8, 0.7])
    assert efficient.tolist() == [True, False, False]


def test_non_dominated_configurations_retained():
    efficient = is_pareto_efficient([1, 2], [0.8, 0.9])
    assert efficient.tolist() == [True, True]


def test_multiobjective_pareto_mixed_directions():
    objectives = np.array([
        [1.0, 0.9, 0.9, 3.0],
        [2.0, 0.8, 0.8, 4.0],
        [1.2, 0.95, 0.92, 2.0],
    ])
    efficient = is_multiobjective_pareto_efficient(objectives, [False, True, True, False])
    assert efficient.tolist() == [True, False, True]
