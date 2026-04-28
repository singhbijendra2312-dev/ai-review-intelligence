from typing import Literal
from pydantic import BaseModel, Field


class ReviewRequest(BaseModel):
    reviews: list[str] = Field(..., min_length=1, max_length=50)


class ReviewAnalysis(BaseModel):
    summary: str
    sentiment: Literal["positive", "negative", "neutral", "mixed"]
    issues: list[str]
    highlights: list[str]
