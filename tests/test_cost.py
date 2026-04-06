from src.cost import calculate_cost, project_monthly_cost, load_pricing


class TestCalculateCost:
    def test_claude_sonnet_pricing(self):
        # Claude Sonnet 4: $3.00 input, $15.00 output per 1M
        pricing = {"input_per_1m": 3.00, "output_per_1m": 15.00}
        # 10,000 input + 2,000 output
        cost = calculate_cost(10_000, 2_000, pricing)
        # Expected: (10000/1M)*3.00 + (2000/1M)*15.00 = 0.03 + 0.03 = 0.06
        assert abs(cost - 0.06) < 1e-9

    def test_cheap_model(self):
        # GPT-4o-mini: $0.15 input, $0.60 output per 1M
        pricing = {"input_per_1m": 0.15, "output_per_1m": 0.60}
        cost = calculate_cost(10_000, 2_000, pricing)
        # Expected: (10000/1M)*0.15 + (2000/1M)*0.60 = 0.0015 + 0.0012 = 0.0027
        assert abs(cost - 0.0027) < 1e-9

    def test_expensive_model(self):
        # Claude Opus 4: $15.00 input, $75.00 output per 1M
        pricing = {"input_per_1m": 15.00, "output_per_1m": 75.00}
        cost = calculate_cost(10_000, 2_000, pricing)
        # Expected: (10000/1M)*15.00 + (2000/1M)*75.00 = 0.15 + 0.15 = 0.30
        assert abs(cost - 0.30) < 1e-9

    def test_zero_tokens(self):
        pricing = {"input_per_1m": 3.00, "output_per_1m": 15.00}
        assert calculate_cost(0, 0, pricing) == 0.0

    def test_large_volume(self):
        # 1M tokens each
        pricing = {"input_per_1m": 3.00, "output_per_1m": 15.00}
        cost = calculate_cost(1_000_000, 1_000_000, pricing)
        assert abs(cost - 18.00) < 1e-9


class TestProjectMonthlyCost:
    def test_default_scales(self):
        projections = project_monthly_cost(cost_per_conversation=0.01)
        assert len(projections) == 5
        assert 1_000 in projections
        assert 500_000 in projections

    def test_1k_dau(self):
        # $0.01/convo * 3 convos/day * 1000 users * 30 days = $900
        projections = project_monthly_cost(
            cost_per_conversation=0.01,
            conversations_per_user_per_day=3,
            scales=[1_000],
        )
        assert abs(projections[1_000] - 900.0) < 1e-9

    def test_100k_dau(self):
        # $0.05/convo * 3 convos/day * 100,000 users * 30 days = $450,000
        projections = project_monthly_cost(
            cost_per_conversation=0.05,
            conversations_per_user_per_day=3,
            scales=[100_000],
        )
        assert abs(projections[100_000] - 450_000.0) < 1e-9

    def test_custom_conversations_per_day(self):
        # $0.01/convo * 5 convos/day * 1000 users * 30 days = $1,500
        projections = project_monthly_cost(
            cost_per_conversation=0.01,
            conversations_per_user_per_day=5,
            scales=[1_000],
        )
        assert abs(projections[1_000] - 1_500.0) < 1e-9

    def test_custom_scales(self):
        projections = project_monthly_cost(
            cost_per_conversation=0.01,
            scales=[500, 2_000],
        )
        assert len(projections) == 2
        assert 500 in projections
        assert 2_000 in projections


class TestLoadPricing:
    def test_loads_all_models(self):
        models = load_pricing()
        assert "claude-sonnet-4" in models
        assert "gpt-4o" in models
        assert "llama-33-70b" in models

    def test_pricing_structure(self):
        models = load_pricing()
        for key, config in models.items():
            assert "pricing" in config, f"{key} missing pricing"
            assert "input_per_1m" in config["pricing"], f"{key} missing input pricing"
            assert "output_per_1m" in config["pricing"], f"{key} missing output pricing"
            assert config["pricing"]["input_per_1m"] >= 0
            assert config["pricing"]["output_per_1m"] >= 0
