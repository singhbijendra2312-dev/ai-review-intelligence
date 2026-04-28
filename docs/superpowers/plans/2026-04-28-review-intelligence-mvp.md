# AI Review Intelligence API — Phase 0+1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a working FastAPI service with a `POST /analyze-reviews` endpoint that uses pluggable LLM providers (Anthropic + OpenAI) to return structured review analysis (summary, sentiment, issues, highlights).

**Architecture:** Three-layer design — API layer validates I/O, LLM layer calls the configured provider with a single prompt returning structured JSON, processing layer normalises raw LLM output before returning. Config and provider are instantiated once at app startup via FastAPI's lifespan.

**Tech Stack:** Python 3.11, FastAPI, Pydantic v2, `anthropic` SDK, `openai` SDK, `python-dotenv`, pytest, httpx

**Working directory:** `/Users/bijendrasingh/Documents/AI/ai-review-intelligence/`

---

## File Map

| File | Responsibility |
|---|---|
| `config.py` | `Config` dataclass — reads env vars, `validate()` checks active provider key |
| `core/errors.py` | `LLMResponseError` exception |
| `core/models.py` | `ReviewRequest`, `ReviewAnalysis` Pydantic models |
| `core/llm/base.py` | `BaseLLMProvider` ABC with `analyze_reviews()` |
| `core/llm/factory.py` | `build_provider(cfg)` — match/case dispatch |
| `core/llm/openai_provider.py` | OpenAI implementation — JSON mode, `lru_cache` prompt loading |
| `core/llm/anthropic_provider.py` | Anthropic implementation — messages API, `lru_cache` prompt loading |
| `core/processing/normalizer.py` | `normalize_analysis(raw)` — dedup, lowercase, blank filter |
| `prompts/review_analysis.txt` | Single prompt template with `{reviews_json}` placeholder |
| `api/main.py` | `create_app(provider=None)` factory + module-level `app` for uvicorn |
| `api/routes/reviews.py` | `POST /analyze-reviews` route |
| `tests/test_config.py` | Config validation tests |
| `tests/test_models.py` | Pydantic model constraint tests |
| `tests/test_factory.py` | Factory dispatch + unknown provider tests |
| `tests/test_processing.py` | Normalizer unit tests |
| `tests/test_providers.py` | Both providers (SDKs mocked) |
| `tests/test_api.py` | Full API tests (provider mocked) |

---

### Task 1: Project Scaffold

**Files:**
- Create: `requirements.txt`
- Create: `.env.example`
- Create: `api/__init__.py`, `api/routes/__init__.py`
- Create: `core/__init__.py`, `core/llm/__init__.py`, `core/processing/__init__.py`
- Create: `tests/__init__.py`
- Create: `prompts/.gitkeep`

No TDD needed — pure scaffold.

- [ ] **Step 1: Create directory structure and empty `__init__.py` files**

Run from `/Users/bijendrasingh/Documents/AI/ai-review-intelligence/`:

```bash
mkdir -p api/routes core/llm core/processing tests prompts
touch api/__init__.py api/routes/__init__.py
touch core/__init__.py core/llm/__init__.py core/processing/__init__.py
touch tests/__init__.py prompts/.gitkeep
```

- [ ] **Step 2: Write `requirements.txt`**

```
fastapi>=0.110.0
uvicorn[standard]>=0.27.0
pydantic>=2.0.0
openai>=1.0.0
anthropic>=0.20.0
python-dotenv>=1.0.0
pytest>=7.4.0
httpx>=0.27.0
```

- [ ] **Step 3: Write `.env.example`**

```
LLM_PROVIDER=anthropic
ANTHROPIC_API_KEY=your-anthropic-key-here
ANTHROPIC_MODEL=claude-haiku-4-5-20251001
OPENAI_API_KEY=your-openai-key-here
OPENAI_MODEL=gpt-4o-mini
```

- [ ] **Step 4: Install dependencies and create `.env`**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Edit .env — set the API key for the provider you'll use
```

- [ ] **Step 5: Commit**

```bash
git add requirements.txt .env.example api/ core/ tests/ prompts/
git commit -m "feat: project scaffold — dirs, requirements, env template"
```

---

### Task 2: Config

**Files:**
- Create: `config.py`
- Create: `tests/test_config.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_config.py`:

```python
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
```

- [ ] **Step 2: Run test to verify it fails**

```bash
pytest tests/test_config.py -v
```

Expected: `ModuleNotFoundError: No module named 'config'`

- [ ] **Step 3: Write `config.py`**

```python
import os
from dataclasses import dataclass, field


@dataclass
class Config:
    llm_provider: str = field(default_factory=lambda: os.getenv("LLM_PROVIDER", "anthropic"))
    anthropic_api_key: str = field(default_factory=lambda: os.getenv("ANTHROPIC_API_KEY", ""))
    anthropic_model: str = field(
        default_factory=lambda: os.getenv("ANTHROPIC_MODEL", "claude-haiku-4-5-20251001")
    )
    openai_api_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", ""))
    openai_model: str = field(default_factory=lambda: os.getenv("OPENAI_MODEL", "gpt-4o-mini"))

    def validate(self) -> None:
        if self.llm_provider not in ("anthropic", "openai"):
            raise ValueError(
                f"Unknown LLM_PROVIDER: {self.llm_provider!r}. Must be 'anthropic' or 'openai'."
            )
        if self.llm_provider == "anthropic" and not self.anthropic_api_key:
            raise ValueError("ANTHROPIC_API_KEY is required when LLM_PROVIDER=anthropic")
        if self.llm_provider == "openai" and not self.openai_api_key:
            raise ValueError("OPENAI_API_KEY is required when LLM_PROVIDER=openai")
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
pytest tests/test_config.py -v
```

Expected: `6 passed`

- [ ] **Step 5: Commit**

```bash
git add config.py tests/test_config.py
git commit -m "feat: Config dataclass with per-provider startup validation"
```

---

### Task 3: Core Models & Errors

**Files:**
- Create: `core/errors.py`
- Create: `core/models.py`
- Create: `tests/test_models.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_models.py`:

```python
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
```

- [ ] **Step 2: Run test to verify it fails**

```bash
pytest tests/test_models.py -v
```

Expected: `ModuleNotFoundError: No module named 'core.models'`

- [ ] **Step 3: Write `core/errors.py`**

```python
class LLMResponseError(Exception):
    """Raised when the LLM returns a malformed or unexpected response."""
```

- [ ] **Step 4: Write `core/models.py`**

```python
from typing import Literal
from pydantic import BaseModel, Field


class ReviewRequest(BaseModel):
    reviews: list[str] = Field(..., min_length=1, max_length=50)


class ReviewAnalysis(BaseModel):
    summary: str
    sentiment: Literal["positive", "negative", "neutral", "mixed"]
    issues: list[str]
    highlights: list[str]
```

- [ ] **Step 5: Run tests to verify they pass**

```bash
pytest tests/test_models.py -v
```

Expected: `6 passed`

- [ ] **Step 6: Commit**

```bash
git add core/errors.py core/models.py tests/test_models.py
git commit -m "feat: ReviewRequest/ReviewAnalysis Pydantic models and LLMResponseError"
```

---

### Task 4: LLM Base + Factory

**Files:**
- Create: `core/llm/base.py`
- Create: `core/llm/factory.py`
- Create: `tests/test_factory.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_factory.py`:

```python
import pytest
from unittest.mock import MagicMock, patch
from config import Config
from core.llm.factory import build_provider


def test_build_anthropic_provider(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    cfg = Config()
    with patch("core.llm.factory.AnthropicProvider") as MockProvider:
        MockProvider.return_value = MagicMock()
        build_provider(cfg)
        MockProvider.assert_called_once_with(api_key="sk-test", model=cfg.anthropic_model)


def test_build_openai_provider(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    cfg = Config()
    with patch("core.llm.factory.OpenAIProvider") as MockProvider:
        MockProvider.return_value = MagicMock()
        build_provider(cfg)
        MockProvider.assert_called_once_with(api_key="sk-test", model=cfg.openai_model)


def test_unknown_provider_raises(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    cfg = Config()
    with pytest.raises(ValueError, match="gemini"):
        build_provider(cfg)
```

- [ ] **Step 2: Run test to verify it fails**

```bash
pytest tests/test_factory.py -v
```

Expected: `ModuleNotFoundError: No module named 'core.llm.factory'`

- [ ] **Step 3: Write `core/llm/base.py`**

```python
from abc import ABC, abstractmethod


class BaseLLMProvider(ABC):
    @abstractmethod
    def analyze_reviews(self, reviews: list[str]) -> dict: ...
```

- [ ] **Step 4: Write `core/llm/factory.py`**

```python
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
```

- [ ] **Step 5: Run tests to verify they pass**

```bash
pytest tests/test_factory.py -v
```

Expected: `3 passed`

- [ ] **Step 6: Commit**

```bash
git add core/llm/base.py core/llm/factory.py tests/test_factory.py
git commit -m "feat: BaseLLMProvider ABC and match/case provider factory"
```

---

### Task 5: Prompt File + Processing Layer

**Files:**
- Create: `prompts/review_analysis.txt`
- Create: `core/processing/normalizer.py`
- Create: `tests/test_processing.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_processing.py`:

```python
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
```

- [ ] **Step 2: Run test to verify it fails**

```bash
pytest tests/test_processing.py -v
```

Expected: `ModuleNotFoundError: No module named 'core.processing.normalizer'`

- [ ] **Step 3: Write `prompts/review_analysis.txt`**

```
You are a review analysis engine. Analyze the customer reviews below and return ONLY valid JSON.

Reviews:
{reviews_json}

Return this exact structure:
{
  "summary": "one or two sentences summarising the overall customer experience",
  "sentiment": "positive|negative|neutral|mixed",
  "issues": ["short phrase", ...],
  "highlights": ["short phrase", ...]
}

Rules:
- Extract ONLY what is explicitly stated in the provided reviews
- Do NOT invent issues or highlights not present in the text
- sentiment must be exactly one of: positive, negative, neutral, mixed
- issues: problems, complaints, or failures mentioned by customers (3-6 word phrases)
- highlights: positive aspects customers praised (3-6 word phrases)
- If no issues exist, return an empty array []
- If no highlights exist, return an empty array []
- Return ONLY the JSON object — no explanation, no markdown, no code fences
```

- [ ] **Step 4: Write `core/processing/normalizer.py`**

```python
from core.models import ReviewAnalysis


def normalize_analysis(raw: dict) -> ReviewAnalysis:
    issues = list(dict.fromkeys(
        i.lower().strip() for i in raw.get("issues", []) if i.strip()
    ))
    highlights = list(dict.fromkeys(
        h.lower().strip() for h in raw.get("highlights", []) if h.strip()
    ))
    return ReviewAnalysis(
        summary=raw["summary"].strip(),
        sentiment=raw["sentiment"],
        issues=issues,
        highlights=highlights,
    )
```

- [ ] **Step 5: Run tests to verify they pass**

```bash
pytest tests/test_processing.py -v
```

Expected: `7 passed`

- [ ] **Step 6: Commit**

```bash
git add prompts/review_analysis.txt core/processing/normalizer.py tests/test_processing.py
git commit -m "feat: review_analysis prompt template and normalizer processing layer"
```

---

### Task 6: OpenAI Provider

**Files:**
- Create: `core/llm/openai_provider.py`
- Create: `tests/test_providers.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_providers.py`:

```python
import json
import pytest
from unittest.mock import MagicMock, patch
from core.errors import LLMResponseError
from core.llm.openai_provider import OpenAIProvider

VALID_RAW = {
    "summary": "Customers love the quality but report delivery delays.",
    "sentiment": "mixed",
    "issues": ["late delivery"],
    "highlights": ["great quality"],
}


class TestOpenAIProvider:
    @pytest.fixture
    def provider(self):
        with patch("core.llm.openai_provider.OpenAI"):
            return OpenAIProvider(api_key="sk-test", model="gpt-4o-mini")

    def _mock_response(self, provider, content: str) -> None:
        mock_response = MagicMock()
        mock_response.choices[0].message.content = content
        provider._client.chat.completions.create.return_value = mock_response

    def test_returns_dict_on_valid_response(self, provider):
        self._mock_response(provider, json.dumps(VALID_RAW))
        result = provider.analyze_reviews(["Great product!", "Late delivery."])
        assert result == VALID_RAW

    def test_calls_api_with_reviews_in_prompt(self, provider):
        self._mock_response(provider, json.dumps(VALID_RAW))
        provider.analyze_reviews(["review one"])
        call_kwargs = provider._client.chat.completions.create.call_args.kwargs
        content = call_kwargs["messages"][0]["content"]
        assert "review one" in content

    def test_raises_on_invalid_json(self, provider):
        self._mock_response(provider, "not valid json at all")
        with pytest.raises(LLMResponseError, match="invalid JSON"):
            provider.analyze_reviews(["review"])

    def test_raises_on_missing_keys(self, provider):
        self._mock_response(provider, json.dumps({"sentiment": "positive"}))
        with pytest.raises(LLMResponseError, match="missing keys"):
            provider.analyze_reviews(["review"])
```

- [ ] **Step 2: Run test to verify it fails**

```bash
pytest tests/test_providers.py::TestOpenAIProvider -v
```

Expected: `ModuleNotFoundError: No module named 'core.llm.openai_provider'`

- [ ] **Step 3: Write `core/llm/openai_provider.py`**

```python
import json
from functools import lru_cache
from pathlib import Path

from openai import OpenAI

from core.errors import LLMResponseError
from core.llm.base import BaseLLMProvider

_REQUIRED_KEYS = {"summary", "sentiment", "issues", "highlights"}


@lru_cache(maxsize=None)
def _load_prompt(name: str) -> str:
    return Path(f"prompts/{name}.txt").read_text()


class OpenAIProvider(BaseLLMProvider):
    def __init__(self, api_key: str, model: str):
        self._client = OpenAI(api_key=api_key)
        self._model = model

    def analyze_reviews(self, reviews: list[str]) -> dict:
        template = _load_prompt("review_analysis")
        prompt = template.replace("{reviews_json}", json.dumps(reviews, ensure_ascii=False))
        response = self._client.chat.completions.create(
            model=self._model,
            response_format={"type": "json_object"},
            messages=[{"role": "user", "content": prompt}],
        )
        raw = response.choices[0].message.content
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise LLMResponseError(f"LLM returned invalid JSON: {exc}") from exc
        missing = _REQUIRED_KEYS - data.keys()
        if missing:
            raise LLMResponseError(f"LLM response missing keys: {missing}")
        return data
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
pytest tests/test_providers.py::TestOpenAIProvider -v
```

Expected: `4 passed`

- [ ] **Step 5: Commit**

```bash
git add core/llm/openai_provider.py tests/test_providers.py
git commit -m "feat: OpenAI provider with JSON mode and LLMResponseError handling"
```

---

### Task 7: Anthropic Provider

**Files:**
- Create: `core/llm/anthropic_provider.py`
- Modify: `tests/test_providers.py` (add `TestAnthropicProvider` class and import)

- [ ] **Step 1: Write the failing test**

Add the following import at the top of `tests/test_providers.py` (after the existing imports):

```python
from core.llm.anthropic_provider import AnthropicProvider
```

Then append this class at the bottom of `tests/test_providers.py`:

```python
class TestAnthropicProvider:
    @pytest.fixture
    def provider(self):
        with patch("core.llm.anthropic_provider.Anthropic"):
            return AnthropicProvider(api_key="sk-test", model="claude-haiku-4-5-20251001")

    def _mock_response(self, provider, content: str) -> None:
        mock_message = MagicMock()
        mock_message.content[0].text = content
        provider._client.messages.create.return_value = mock_message

    def test_returns_dict_on_valid_response(self, provider):
        self._mock_response(provider, json.dumps(VALID_RAW))
        result = provider.analyze_reviews(["Great product!", "Late delivery."])
        assert result == VALID_RAW

    def test_calls_api_with_reviews_in_prompt(self, provider):
        self._mock_response(provider, json.dumps(VALID_RAW))
        provider.analyze_reviews(["review one"])
        call_kwargs = provider._client.messages.create.call_args.kwargs
        content = call_kwargs["messages"][0]["content"]
        assert "review one" in content

    def test_raises_on_invalid_json(self, provider):
        self._mock_response(provider, "not valid json at all")
        with pytest.raises(LLMResponseError, match="invalid JSON"):
            provider.analyze_reviews(["review"])

    def test_raises_on_missing_keys(self, provider):
        self._mock_response(provider, json.dumps({"sentiment": "positive"}))
        with pytest.raises(LLMResponseError, match="missing keys"):
            provider.analyze_reviews(["review"])
```

- [ ] **Step 2: Run test to verify it fails**

```bash
pytest tests/test_providers.py::TestAnthropicProvider -v
```

Expected: `ModuleNotFoundError: No module named 'core.llm.anthropic_provider'`

- [ ] **Step 3: Write `core/llm/anthropic_provider.py`**

```python
import json
from functools import lru_cache
from pathlib import Path

from anthropic import Anthropic

from core.errors import LLMResponseError
from core.llm.base import BaseLLMProvider

_REQUIRED_KEYS = {"summary", "sentiment", "issues", "highlights"}


@lru_cache(maxsize=None)
def _load_prompt(name: str) -> str:
    return Path(f"prompts/{name}.txt").read_text()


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
```

- [ ] **Step 4: Run all provider tests to verify they pass**

```bash
pytest tests/test_providers.py -v
```

Expected: `8 passed`

- [ ] **Step 5: Commit**

```bash
git add core/llm/anthropic_provider.py tests/test_providers.py
git commit -m "feat: Anthropic provider with messages API and LLMResponseError handling"
```

---

### Task 8: API Layer

**Files:**
- Create: `api/routes/reviews.py`
- Create: `api/main.py`
- Create: `tests/test_api.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_api.py`:

```python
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
```

- [ ] **Step 2: Run test to verify it fails**

```bash
pytest tests/test_api.py -v
```

Expected: `ModuleNotFoundError: No module named 'api.main'`

- [ ] **Step 3: Write `api/routes/reviews.py`**

```python
from fastapi import APIRouter, HTTPException, Request

from core.errors import LLMResponseError
from core.models import ReviewAnalysis, ReviewRequest
from core.processing.normalizer import normalize_analysis

router = APIRouter()


@router.post("/analyze-reviews", response_model=ReviewAnalysis)
def analyze_reviews(body: ReviewRequest, request: Request) -> ReviewAnalysis:
    reviews = [r for r in body.reviews if r.strip()]
    if not reviews:
        raise HTTPException(status_code=422, detail="All reviews are blank")
    provider = request.app.state.provider
    try:
        raw = provider.analyze_reviews(reviews)
    except LLMResponseError as exc:
        raise HTTPException(status_code=502, detail=str(exc))
    return normalize_analysis(raw)
```

- [ ] **Step 4: Write `api/main.py`**

```python
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI

from core.llm.base import BaseLLMProvider

load_dotenv()


def create_app(provider: BaseLLMProvider | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if provider is None:
            from config import Config
            from core.llm.factory import build_provider
            cfg = Config()
            cfg.validate()
            app.state.provider = build_provider(cfg)
        else:
            app.state.provider = provider
        yield

    app = FastAPI(title="AI Review Intelligence API", lifespan=lifespan)
    from api.routes.reviews import router
    app.include_router(router)
    return app


app = create_app()
```

- [ ] **Step 5: Run the full test suite**

```bash
pytest tests/ -v
```

Expected: `37 passed` (config: 6, models: 6, factory: 3, processing: 7, providers: 8, api: 7)

- [ ] **Step 6: Commit**

```bash
git add api/main.py api/routes/reviews.py tests/test_api.py
git commit -m "feat: FastAPI app with POST /analyze-reviews and provider injection"
```

- [ ] **Step 7: Smoke test against the live API**

Start the server:

```bash
uvicorn api.main:app --reload
```

In a second terminal, send the example request from the project brief:

```bash
curl -s -X POST http://localhost:8000/analyze-reviews \
  -H "Content-Type: application/json" \
  -d '{
    "reviews": [
      "The delivery was late but the product quality is great.",
      "Amazing product but packaging was damaged.",
      "Very bad experience, product stopped working in 2 days."
    ]
  }' | python3 -m json.tool
```

Expected shape:
```json
{
  "summary": "...",
  "sentiment": "mixed",
  "issues": ["late delivery", "damaged packaging", "product malfunction"],
  "highlights": ["great product quality"]
}
```

Visit `http://localhost:8000/docs` for the interactive OpenAPI UI.

- [ ] **Step 8: Final commit**

```bash
git add .
git commit -m "chore: smoke test verified, all 37 tests green — Phase 0+1 complete"
```
