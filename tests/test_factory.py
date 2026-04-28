import pytest
from unittest.mock import MagicMock, patch
from config import Config
from core.llm.factory import build_provider


def test_build_anthropic_provider(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    cfg = Config()
    mock_instance = MagicMock()
    with patch("core.llm.anthropic_provider.AnthropicProvider", create=True) as MockProvider:
        MockProvider.return_value = mock_instance
        result = build_provider(cfg)
        MockProvider.assert_called_once_with(api_key="sk-test", model=cfg.anthropic_model)
        assert result == mock_instance


def test_build_openai_provider(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    cfg = Config()
    mock_instance = MagicMock()
    with patch("core.llm.openai_provider.OpenAIProvider", create=True) as MockProvider:
        MockProvider.return_value = mock_instance
        result = build_provider(cfg)
        MockProvider.assert_called_once_with(api_key="sk-test", model=cfg.openai_model)
        assert result == mock_instance


def test_unknown_provider_raises(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    cfg = Config()
    with pytest.raises(ValueError, match="gemini"):
        build_provider(cfg)
