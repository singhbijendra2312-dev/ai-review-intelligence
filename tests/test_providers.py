import json
import pytest
from unittest.mock import MagicMock, patch
from core.errors import LLMResponseError
from core.llm.openai_provider import OpenAIProvider
from core.llm.anthropic_provider import AnthropicProvider

VALID_RAW = {
    "summary": "Customers love the quality but report delivery delays.",
    "sentiment": "mixed",
    "issues": ["late delivery"],
    "highlights": ["great quality"],
}


class TestOpenAIProvider:
    @pytest.fixture
    def provider(self):
        with patch("core.llm.openai_provider.OpenAI"):
            return OpenAIProvider(api_key="sk-test", model="gpt-4o-mini")

    def _mock_response(self, provider, content: str) -> None:
        mock_response = MagicMock()
        mock_response.choices[0].message.content = content
        provider._client.chat.completions.create.return_value = mock_response

    def test_returns_dict_on_valid_response(self, provider):
        self._mock_response(provider, json.dumps(VALID_RAW))
        result = provider.analyze_reviews(["Great product!", "Late delivery."])
        assert result == VALID_RAW

    def test_calls_api_with_reviews_in_prompt(self, provider):
        self._mock_response(provider, json.dumps(VALID_RAW))
        provider.analyze_reviews(["review one"])
        call_kwargs = provider._client.chat.completions.create.call_args.kwargs
        content = call_kwargs["messages"][0]["content"]
        assert "review one" in content

    def test_raises_on_invalid_json(self, provider):
        self._mock_response(provider, "not valid json at all")
        with pytest.raises(LLMResponseError, match="invalid JSON"):
            provider.analyze_reviews(["review"])

    def test_raises_on_missing_keys(self, provider):
        self._mock_response(provider, json.dumps({"sentiment": "positive"}))
        with pytest.raises(LLMResponseError, match="missing keys"):
            provider.analyze_reviews(["review"])


class TestAnthropicProvider:
    @pytest.fixture
    def provider(self):
        with patch("core.llm.anthropic_provider.Anthropic"):
            return AnthropicProvider(api_key="sk-test", model="claude-haiku-4-5-20251001")

    def _mock_response(self, provider, content: str) -> None:
        mock_message = MagicMock()
        mock_message.content[0].text = content
        provider._client.messages.create.return_value = mock_message

    def test_returns_dict_on_valid_response(self, provider):
        self._mock_response(provider, json.dumps(VALID_RAW))
        result = provider.analyze_reviews(["Great product!", "Late delivery."])
        assert result == VALID_RAW

    def test_calls_api_with_reviews_in_prompt(self, provider):
        self._mock_response(provider, json.dumps(VALID_RAW))
        provider.analyze_reviews(["review one"])
        call_kwargs = provider._client.messages.create.call_args.kwargs
        content = call_kwargs["messages"][0]["content"]
        assert "review one" in content

    def test_raises_on_invalid_json(self, provider):
        self._mock_response(provider, "not valid json at all")
        with pytest.raises(LLMResponseError, match="invalid JSON"):
            provider.analyze_reviews(["review"])

    def test_raises_on_missing_keys(self, provider):
        self._mock_response(provider, json.dumps({"sentiment": "positive"}))
        with pytest.raises(LLMResponseError, match="missing keys"):
            provider.analyze_reviews(["review"])
