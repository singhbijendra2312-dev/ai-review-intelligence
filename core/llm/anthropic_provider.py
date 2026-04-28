from core.llm.base import BaseLLMProvider


class AnthropicProvider(BaseLLMProvider):
    def __init__(self, api_key: str, model: str):
        self.api_key = api_key
        self.model = model

    def analyze_reviews(self, reviews: list[str]) -> dict:
        """Placeholder implementation."""
        raise NotImplementedError("Coming in Task 5")
