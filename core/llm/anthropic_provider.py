import json
from functools import lru_cache
from pathlib import Path

from anthropic import Anthropic

from core.errors import LLMResponseError
from core.llm.base import BaseLLMProvider

_REQUIRED_KEYS = {"summary", "sentiment", "issues", "highlights"}


@lru_cache(maxsize=None)
def _load_prompt(name: str) -> str:
    return (Path(__file__).parent.parent.parent / "prompts" / f"{name}.txt").read_text()


class AnthropicProvider(BaseLLMProvider):
    def __init__(self, api_key: str, model: str):
        self._client = Anthropic(api_key=api_key)
        self._model = model

    def analyze_reviews(self, reviews: list[str]) -> dict:
        template = _load_prompt("review_analysis")
        prompt = template.replace("{reviews_json}", json.dumps(reviews, ensure_ascii=False))
        message = self._client.messages.create(
            model=self._model,
            max_tokens=1024,
            messages=[{"role": "user", "content": prompt}],
        )
        raw = message.content[0].text
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise LLMResponseError(f"LLM returned invalid JSON: {exc}") from exc
        missing = _REQUIRED_KEYS - data.keys()
        if missing:
            raise LLMResponseError(f"LLM response missing keys: {missing}")
        return data
