from tokenops.core.pricing import model_cost


def test_cost_calculation_uses_input_and_output_prices():
    tier = {"input_price_per_1k": 1.0, "output_price_per_1k": 2.0}
    assert model_cost(1000, 500, tier) == 2.0


def test_total_cost_non_negative():
    tier = {"input_price_per_1k": 1.0, "output_price_per_1k": 2.0}
    assert model_cost(0, 0, tier) >= 0
