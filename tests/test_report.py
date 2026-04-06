import json
import pytest
from pathlib import Path

from src.report import generate_report, _avg_cost_by_model, _avg_scores_by_model, _fmt_cost, _fmt_monthly


SAMPLE_RESULT = {
    "model_key": "claude-sonnet-4",
    "model_id": "claude-sonnet-4-20250514",
    "display_name": "Claude Sonnet 4",
    "provider": "anthropic",
    "scenario": "casual_chat",
    "system_prompt": "test",
    "temperature": 0.7,
    "max_tokens": 1024,
    "turns": [
        {
            "user_message": "Hey ALMA",
            "assistant_response": "Hey! How's it going?",
            "input_tokens": 50,
            "output_tokens": 20,
            "latency_ms": 500.0,
        },
        {
            "user_message": "Pretty good, you?",
            "assistant_response": "I'm doing well! What's on your mind today?",
            "input_tokens": 80,
            "output_tokens": 25,
            "latency_ms": 600.0,
        },
    ],
    "total_input_tokens": 130,
    "total_output_tokens": 45,
    "total_cost_usd": 0.001065,
    "avg_latency_ms": 550.0,
    "timestamp": "2025-04-05T00:00:00+00:00",
}

SAMPLE_SCORE = {
    "model_key": "claude-sonnet-4",
    "scenario": "casual_chat",
    "turn_scores": [
        {"turn_index": 0, "empathy": 8, "naturalness": 9, "helpfulness": 8, "engagement": 9, "overall": 8, "reasoning": "Good", "human_rating": None},
        {"turn_index": 1, "empathy": 8, "naturalness": 8, "helpfulness": 9, "engagement": 8, "overall": 8, "reasoning": "Good", "human_rating": None},
    ],
    "conversation_score": {"empathy": 8, "naturalness": 9, "helpfulness": 8, "engagement": 9, "overall": 8, "reasoning": "Good overall", "human_rating": None},
    "judge_model": "claude-sonnet-4-20250514",
}


class TestFormatters:
    def test_fmt_cost_small(self):
        assert _fmt_cost(0.001) == "$0.0010"

    def test_fmt_cost_large(self):
        assert _fmt_cost(0.05) == "$0.05"

    def test_fmt_monthly_thousands(self):
        assert _fmt_monthly(5_000) == "$5.0K"

    def test_fmt_monthly_millions(self):
        assert _fmt_monthly(1_500_000) == "$1.5M"

    def test_fmt_monthly_small(self):
        assert _fmt_monthly(500) == "$500"


class TestAggregation:
    def test_avg_cost_by_model(self):
        results = [SAMPLE_RESULT, {**SAMPLE_RESULT, "scenario": "emotional_support", "total_cost_usd": 0.002}]
        by_model = _avg_cost_by_model(results)
        assert "claude-sonnet-4" in by_model
        avg = by_model["claude-sonnet-4"]["avg_cost"]
        assert abs(avg - 0.0015325) < 1e-6

    def test_avg_scores_by_model(self):
        scores = [SAMPLE_SCORE]
        avgs = _avg_scores_by_model(scores)
        assert "claude-sonnet-4" in avgs
        assert avgs["claude-sonnet-4"]["overall"] == 8


class TestGenerateReport:
    def test_generates_with_results_only(self, tmp_path):
        (tmp_path / "claude-sonnet-4_casual_chat.json").write_text(json.dumps(SAMPLE_RESULT))

        report = generate_report(tmp_path)
        assert "# ALMA API Cost & Quality Report" in report
        assert "Cost Comparison" in report
        assert "Monthly Cost Projections" in report
        assert "Claude Sonnet 4" in report

    def test_generates_with_scores(self, tmp_path):
        (tmp_path / "claude-sonnet-4_casual_chat.json").write_text(json.dumps(SAMPLE_RESULT))
        (tmp_path / "claude-sonnet-4_casual_chat_scores.json").write_text(json.dumps(SAMPLE_SCORE))

        report = generate_report(tmp_path)
        assert "Quality Scores" in report
        assert "Cost vs Quality" in report
        assert "Recommendations" in report

    def test_includes_conversation_logs(self, tmp_path):
        (tmp_path / "claude-sonnet-4_casual_chat.json").write_text(json.dumps(SAMPLE_RESULT))

        report = generate_report(tmp_path)
        assert "<details>" in report
        assert "Hey ALMA" in report
        assert "How's it going?" in report

    def test_empty_directory(self, tmp_path):
        report = generate_report(tmp_path)
        assert "No results found" in report

    def test_multiple_models(self, tmp_path):
        result2 = {**SAMPLE_RESULT, "model_key": "gpt-4o-mini", "display_name": "GPT-4o Mini", "provider": "openai", "total_cost_usd": 0.0002}
        (tmp_path / "claude-sonnet-4_casual_chat.json").write_text(json.dumps(SAMPLE_RESULT))
        (tmp_path / "gpt-4o-mini_casual_chat.json").write_text(json.dumps(result2))

        report = generate_report(tmp_path)
        assert "Claude Sonnet 4" in report
        assert "GPT-4o Mini" in report
        assert "Executive Summary" in report
