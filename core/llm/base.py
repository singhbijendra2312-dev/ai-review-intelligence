from abc import ABC, abstractmethod


class BaseLLMProvider(ABC):
    @abstractmethod
    def analyze_reviews(self, reviews: list[str]) -> dict: ...
