import pytest
from unittest.mock import MagicMock
from fastapi.testclient import TestClient
from api.main import create_app
from core.errors import LLMResponseError

MOCK_RAW = {
    "summary": "Customers appreciate product quality but report delivery issues.",
    "sentiment": "mixed",
    "issues": ["late delivery", "damaged packaging"],
    "highlights": ["good product quality"],
}


@pytest.fixture
def mock_provider():
    p = MagicMock()
    p.analyze_reviews.return_value = MOCK_RAW
    return p


@pytest.fixture
def client(mock_provider):
    return TestClient(create_app(provider=mock_provider))


def test_analyze_reviews_success(client):
    response = client.post(
        "/analyze-reviews", json={"reviews": ["Great product!", "Late delivery."]}
    )
    assert response.status_code == 200
    data = response.json()
    assert data["sentiment"] == "mixed"
    assert "late delivery" in data["issues"]
    assert "good product quality" in data["highlights"]
    assert isinstance(data["summary"], str)


def test_response_has_all_required_fields(client):
    response = client.post("/analyze-reviews", json={"reviews": ["review"]})
    assert response.status_code == 200
    assert set(response.json().keys()) == {"summary", "sentiment", "issues", "highlights"}


def test_empty_reviews_returns_422(client):
    response = client.post("/analyze-reviews", json={"reviews": []})
    assert response.status_code == 422


def test_too_many_reviews_returns_422(client):
    response = client.post("/analyze-reviews", json={"reviews": ["r"] * 51})
    assert response.status_code == 422


def test_all_blank_reviews_returns_422(client):
    response = client.post("/analyze-reviews", json={"reviews": ["  ", "", "   "]})
    assert response.status_code == 422


def test_llm_error_returns_502(mock_provider):
    mock_provider.analyze_reviews.side_effect = LLMResponseError("malformed response")
    client = TestClient(create_app(provider=mock_provider))
    response = client.post("/analyze-reviews", json={"reviews": ["Great product!"]})
    assert response.status_code == 502
    assert response.json()["detail"] == "malformed response"


def test_issues_are_deduplicated_and_lowercased(mock_provider):
    mock_provider.analyze_reviews.return_value = {
        "summary": "Issues noted.",
        "sentiment": "negative",
        "issues": ["LATE DELIVERY", "late delivery", "Late Delivery"],
        "highlights": [],
    }
    client = TestClient(create_app(provider=mock_provider))
    response = client.post("/analyze-reviews", json={"reviews": ["Late delivery again."]})
    assert response.status_code == 200
    assert response.json()["issues"] == ["late delivery"]
