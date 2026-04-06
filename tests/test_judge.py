import json
import pytest

from src.judge import (
    TurnScore,
    ConversationScore,
    JudgeResult,
    DIMENSIONS,
    _format_context,
    _format_full_conversation,
    save_judge_result,
)


class TestDataclasses:
    def test_turn_score_defaults(self):
        ts = TurnScore(
            turn_index=0,
            empathy=8, naturalness=7, helpfulness=9, engagement=8, overall=8,
            reasoning="Good response",
        )
        assert ts.human_rating is None
        assert ts.overall == 8

    def test_conversation_score_defaults(self):
        cs = ConversationScore(
            empathy=8, naturalness=7, helpfulness=9, engagement=8, overall=8,
            reasoning="Good conversation",
        )
        assert cs.human_rating is None

    def test_dimensions(self):
        assert "empathy" in DIMENSIONS
        assert "naturalness" in DIMENSIONS
        assert "overall" in DIMENSIONS
        assert len(DIMENSIONS) == 5


class TestFormatters:
    def test_format_context_first_turn(self):
        turns = [
            {"user_message": "Hey", "assistant_response": "Hello!"},
            {"user_message": "How are you?", "assistant_response": "Great!"},
        ]
        context = _format_context(turns, up_to=0)
        assert "User: Hey" in context
        assert "ALMA:" not in context

    def test_format_context_second_turn(self):
        turns = [
            {"user_message": "Hey", "assistant_response": "Hello!"},
            {"user_message": "How are you?", "assistant_response": "Great!"},
        ]
        context = _format_context(turns, up_to=1)
        assert "User: Hey" in context
        assert "ALMA: Hello!" in context
        assert "User: How are you?" in context

    def test_format_full_conversation(self):
        turns = [
            {"user_message": "Hey", "assistant_response": "Hello!"},
            {"user_message": "Bye", "assistant_response": "See you!"},
        ]
        full = _format_full_conversation(turns)
        assert "User: Hey" in full
        assert "ALMA: Hello!" in full
        assert "ALMA: See you!" in full


class TestSaveJudgeResult:
    def test_saves_json(self, tmp_path):
        result = JudgeResult(
            model_key="claude-sonnet-4",
            scenario="casual_chat",
            turn_scores=[
                TurnScore(0, 8, 7, 9, 8, 8, "Good"),
            ],
            conversation_score=ConversationScore(8, 7, 9, 8, 8, "Good overall"),
            judge_model="claude-sonnet-4-20250514",
        )

        path = save_judge_result(result, tmp_path)
        assert path.exists()
        assert path.name == "claude-sonnet-4_casual_chat_scores.json"

        data = json.loads(path.read_text())
        assert data["conversation_score"]["overall"] == 8
        assert len(data["turn_scores"]) == 1
        assert data["judge_model"] == "claude-sonnet-4-20250514"
