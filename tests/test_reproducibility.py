from tokenops.evaluation.runner import run_benchmark


def test_reproducibility_same_seed_identical_summary():
    first = run_benchmark(num_requests=50, seed=123, write_outputs=False)
    second = run_benchmark(num_requests=50, seed=123, write_outputs=False)
    assert first.to_json(orient="records", date_format="iso") == second.to_json(orient="records", date_format="iso")
