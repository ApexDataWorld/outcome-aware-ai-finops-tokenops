import math

import pandas as pd

from tokenops.metrics.cost_metrics import cgca
from tokenops.metrics.token_metrics import prompt_tax, retrieval_waste_rate, tei_1m


def test_tei_formula():
    assert tei_1m([1, 0, 1], [100, 200, 200]) == 4000.0


def test_cgca_formula():
    assert cgca([1.0, 2.0, 3.0], [1, 1, 0], [1, 0, 1]) == 6.0


def test_cgca_zero_grounded_correct_safe():
    assert math.isinf(cgca([1.0], [0], [0]))


def test_raf_formula():
    actual, expected = 6, 4
    assert actual / expected == 1.5


def test_rwr_formula():
    assert retrieval_waste_rate([10, 20], [100, 100]) == 0.15


def test_prompt_tax_formula():
    assert prompt_tax([10, 20], [100, 200]) == 0.1


def test_cgca_warns_low_denominator():
    """CGCA should warn when grounded-correct denominator is too small."""
    import warnings
    from tokenops.metrics.token_metrics import compute_cgca

    df = pd.DataFrame({
        "correct": [True, False, False],
        "grounded": [True, False, False],
        "cost_total": [0.10, 0.25, 0.08],
    })
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        val = compute_cgca(df)
        assert len(caught) == 1
        assert "unstable" in str(caught[0].message).lower()
    assert abs(val - 0.43) < 0.01


def test_cgca_no_warn_above_threshold():
    """CGCA should not warn when grounded-correct denominator is large enough."""
    import warnings
    from tokenops.metrics.token_metrics import compute_cgca

    n = 50
    df = pd.DataFrame({"correct": [True] * n, "grounded": [True] * n, "cost_total": [0.01] * n})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        val = compute_cgca(df)
        cgca_warns = [x for x in caught if "cgca" in str(x.message).lower() or "unstable" in str(x.message).lower()]
        assert len(cgca_warns) == 0
    assert abs(val - 0.01) < 1e-6


def test_multiple_testing_correction_adds_keys():
    """FDR correction should add corrected p-value fields to every result."""
    from tokenops.metrics.statistics import apply_multiple_testing_correction

    results = [
        {"metric": "cost", "p_value": 0.001},
        {"metric": "success", "p_value": 0.08},
        {"metric": "groundedness", "p_value": 0.0001},
    ]
    corrected = apply_multiple_testing_correction(results, method="fdr_bh")
    for row in corrected:
        assert "p_value_corrected" in row
        assert "reject_corrected" in row
        assert "correction_method" in row
        assert row["correction_method"] == "fdr_bh"
    groundedness_result = next(row for row in corrected if row["metric"] == "groundedness")
    assert groundedness_result["reject_corrected"] is True


def test_eac_equals_model_only_when_no_escalation():
    """Without human review or rework, EAC should equal model-only cost."""
    from tokenops.metrics.token_metrics import compute_escalation_adjusted_cost, compute_model_only_cost

    df = pd.DataFrame({
        "cost_model": [0.10, 0.20],
        "cost_retrieval": [0.01, 0.02],
        "cost_tool": [0.005, 0.01],
        "cost_human_review": [0.0, 0.0],
        "cost_rework": [0.0, 0.0],
        "cost_total": [0.115, 0.23],
    })
    assert abs(compute_escalation_adjusted_cost(df) - compute_model_only_cost(df)) < 1e-6


def test_eac_exceeds_model_only_with_human_review_or_rework():
    """Human review and rework overhead should make EAC exceed model-only cost."""
    from tokenops.metrics.token_metrics import compute_escalation_adjusted_cost, compute_model_only_cost

    df = pd.DataFrame({
        "cost_model": [0.10, 0.20],
        "cost_retrieval": [0.01, 0.02],
        "cost_tool": [0.005, 0.01],
        "cost_human_review": [0.50, 0.0],
        "cost_rework": [0.0, 0.25],
        "cost_total": [0.615, 0.48],
    })
    gap = compute_escalation_adjusted_cost(df) - compute_model_only_cost(df)
    assert gap > 0
    assert abs(gap - (0.50 + 0.25) / 2) < 1e-4


def test_governance_result_is_probabilistic():
    """GovernanceResult should expose confidence and escalation fields."""
    from tokenops.core.types import GovernanceResult

    gr = GovernanceResult(True, False, "", 0.85, 0.0, 0.0)
    assert 0.0 <= gr.governance_confidence <= 1.0
    assert isinstance(gr.escalation_reason, str)


def test_sensitivity_oat_covers_all_params():
    """OAT sensitivity should cover all peer-review-required parameter slices."""
    import pytest
    from pathlib import Path

    oat_path = Path("results/tables/sensitivity_oat.csv")
    if not oat_path.exists():
        pytest.skip("sensitivity_oat.csv not generated yet -- run make sensitivity first")
    df = pd.read_csv(oat_path)
    expected = {
        "cache_threshold",
        "routing_low_max",
        "routing_high_min",
        "max_retries",
        "top_k_context",
        "output_cap",
        "confidence_escalation_threshold",
    }
    assert not (expected - set(df["parameter"].unique()))
