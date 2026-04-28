import pytest
from config import Config


def test_validate_passes_for_anthropic(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    cfg = Config()
    cfg.validate()


def test_validate_passes_for_openai(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    cfg = Config()
    cfg.validate()


def test_validate_raises_for_missing_anthropic_key(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    cfg = Config()
    with pytest.raises(ValueError, match="ANTHROPIC_API_KEY"):
        cfg.validate()


def test_validate_raises_for_missing_openai_key(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    cfg = Config()
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        cfg.validate()


def test_validate_raises_for_unknown_provider(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    cfg = Config()
    with pytest.raises(ValueError, match="LLM_PROVIDER"):
        cfg.validate()


def test_defaults(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    monkeypatch.delenv("ANTHROPIC_MODEL", raising=False)
    monkeypatch.delenv("OPENAI_MODEL", raising=False)
    cfg = Config()
    assert cfg.anthropic_model == "claude-haiku-4-5-20251001"
    assert cfg.openai_model == "gpt-4o-mini"
