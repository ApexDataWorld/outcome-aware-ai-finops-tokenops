from tokenops.core.context_optimizer import context_token_counts, optimize_context
from tokenops.metrics.token_metrics import retrieval_waste_rate


def test_duplicate_and_irrelevant_context_reduced_and_rwr_decreases():
    chunks = [
        {"text": "relevant A", "tokens": 100, "relevant": True},
        {"text": "relevant A", "tokens": 100, "relevant": True},
        {"text": "relevant B", "tokens": 80, "relevant": True},
        {"text": "noise 1", "tokens": 200, "relevant": False},
        {"text": "noise 2", "tokens": 200, "relevant": False},
        {"text": "noise 3", "tokens": 200, "relevant": False},
    ]
    before_total, before_rel, before_irrel = context_token_counts(chunks)
    optimized = optimize_context(chunks, max_chunks=3)
    after_total, after_rel, after_irrel = context_token_counts(optimized)

    assert len(optimized) < len(chunks)
    assert after_irrel < before_irrel
    assert after_rel > 0
    assert retrieval_waste_rate([after_irrel], [after_total]) < retrieval_waste_rate([before_irrel], [before_total])
