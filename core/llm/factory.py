from config import Config
from core.llm.base import BaseLLMProvider


def build_provider(cfg: Config) -> BaseLLMProvider:
    match cfg.llm_provider:
        case "anthropic":
            from core.llm.anthropic_provider import AnthropicProvider
            return AnthropicProvider(api_key=cfg.anthropic_api_key, model=cfg.anthropic_model)
        case "openai":
            from core.llm.openai_provider import OpenAIProvider
            return OpenAIProvider(api_key=cfg.openai_api_key, model=cfg.openai_model)
        case _:
            raise ValueError(f"Unknown LLM provider: {cfg.llm_provider!r}")
