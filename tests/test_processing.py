import pytest
from pydantic import ValidationError
from core.processing.normalizer import normalize_analysis


def test_normalize_returns_review_analysis():
    raw = {
        "summary": "Mixed experience overall.",
        "sentiment": "mixed",
        "issues": ["late delivery"],
        "highlights": ["good quality"],
    }
    result = normalize_analysis(raw)
    assert result.summary == "Mixed experience overall."
    assert result.sentiment == "mixed"
    assert result.issues == ["late delivery"]
    assert result.highlights == ["good quality"]


def test_normalize_deduplicates_issues():
    raw = {
        "summary": "Issues with delivery.",
        "sentiment": "negative",
        "issues": ["late delivery", "Late Delivery", "late delivery"],
        "highlights": [],
    }
    result = normalize_analysis(raw)
    assert result.issues == ["late delivery"]


def test_normalize_lowercases_issues_and_highlights():
    raw = {
        "summary": "Mixed.",
        "sentiment": "mixed",
        "issues": ["LATE DELIVERY"],
        "highlights": ["GREAT QUALITY"],
    }
    result = normalize_analysis(raw)
    assert result.issues == ["late delivery"]
    assert result.highlights == ["great quality"]


def test_normalize_strips_blank_entries():
    raw = {
        "summary": "Good product.",
        "sentiment": "positive",
        "issues": ["  ", "late delivery", ""],
        "highlights": ["  "],
    }
    result = normalize_analysis(raw)
    assert result.issues == ["late delivery"]
    assert result.highlights == []


def test_normalize_strips_summary_whitespace():
    raw = {
        "summary": "  Great product.  ",
        "sentiment": "positive",
        "issues": [],
        "highlights": [],
    }
    result = normalize_analysis(raw)
    assert result.summary == "Great product."


def test_normalize_missing_issues_key_defaults_to_empty():
    raw = {
        "summary": "Good.",
        "sentiment": "positive",
        "highlights": ["great quality"],
    }
    result = normalize_analysis(raw)
    assert result.issues == []


def test_normalize_invalid_sentiment_raises():
    raw = {
        "summary": "ok",
        "sentiment": "great",
        "issues": [],
        "highlights": [],
    }
    with pytest.raises(ValidationError):
        normalize_analysis(raw)
