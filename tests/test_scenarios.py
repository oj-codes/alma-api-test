import pytest

from src.scenarios import load_scenario, get_user_messages, list_scenarios


class TestLoadScenario:
    def test_casual_chat(self):
        s = load_scenario("casual_chat")
        assert s["name"] == "casual_chat"
        assert len(s["turns"]) == 8

    def test_emotional_support(self):
        s = load_scenario("emotional_support")
        assert s["name"] == "emotional_support"
        assert len(s["turns"]) == 8

    def test_daily_checkin(self):
        s = load_scenario("daily_checkin")
        assert s["name"] == "daily_checkin"
        assert len(s["turns"]) == 6

    def test_deep_conversation(self):
        s = load_scenario("deep_conversation")
        assert s["name"] == "deep_conversation"
        assert len(s["turns"]) == 10

    def test_not_found(self):
        with pytest.raises(FileNotFoundError):
            load_scenario("nonexistent")


class TestGetUserMessages:
    def test_returns_strings(self):
        messages = get_user_messages("casual_chat")
        assert len(messages) == 8
        assert all(isinstance(m, str) for m in messages)


class TestListScenarios:
    def test_lists_all(self):
        scenarios = list_scenarios()
        assert "casual_chat" in scenarios
        assert "emotional_support" in scenarios
        assert "daily_checkin" in scenarios
        assert "deep_conversation" in scenarios
