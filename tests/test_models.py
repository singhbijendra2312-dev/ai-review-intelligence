import pytest
from pydantic import ValidationError
from core.models import ReviewAnalysis, ReviewRequest


class TestReviewRequest:
    def test_valid_request(self):
        req = ReviewRequest(reviews=["Great product!", "Terrible delivery."])
        assert len(req.reviews) == 2

    def test_empty_list_fails(self):
        with pytest.raises(ValidationError):
            ReviewRequest(reviews=[])

    def test_too_many_reviews_fails(self):
        with pytest.raises(ValidationError):
            ReviewRequest(reviews=["r"] * 51)

    def test_exactly_50_reviews_passes(self):
        req = ReviewRequest(reviews=["r"] * 50)
        assert len(req.reviews) == 50


class TestReviewAnalysis:
    def test_valid_sentiments(self):
        for sentiment in ("positive", "negative", "neutral", "mixed"):
            result = ReviewAnalysis(
                summary="ok", sentiment=sentiment, issues=[], highlights=[]
            )
            assert result.sentiment == sentiment

    def test_invalid_sentiment_fails(self):
        with pytest.raises(ValidationError):
            ReviewAnalysis(summary="ok", sentiment="great", issues=[], highlights=[])
