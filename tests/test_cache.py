from tokenops.core.cache import TokenOpsCache


def test_exact_cache_hit_works():
    c = TokenOpsCache()
    c.set("sig", "entity", "v1", {"answer": 1})
    hit, valid, value = c.get("sig", "entity", "v1")
    assert hit and valid and value["answer"] == 1


def test_entity_mismatch_invalidates_semantic_cache():
    c = TokenOpsCache()
    c.set("sig", "entity_a", "v1", {})
    hit, valid, _ = c.get("sig", "entity_b", "v1")
    assert hit and not valid


def test_policy_version_mismatch_invalidates_cache():
    c = TokenOpsCache()
    c.set("sig", "entity", "v1", {})
    hit, valid, _ = c.get("sig", "entity", "v2")
    assert hit and not valid


def test_cache_savings_non_negative_when_valid_hit():
    assert TokenOpsCache(operating_cost=1.0).savings(0.25, True, True) == 0.0
