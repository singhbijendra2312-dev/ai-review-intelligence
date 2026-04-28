# AI Review Intelligence API — Phase 0+1 MVP Design

**Date:** 2026-04-28  
**Scope:** Phase 0 (setup) + Phase 1 (core `/analyze-reviews` endpoint)  
**Status:** Approved

---

## 1. Problem

Businesses need a simple API to send batches of customer reviews and receive structured intelligence: a summary, overall sentiment, extracted issues (complaints), and highlights (praise). The output must be strict JSON, derived only from the provided reviews — no hallucination.

---

## 2. Approach

Single LLM call per request (cheap, fast) with a dedicated processing layer between the LLM and the API. The processing layer normalises raw LLM output (dedup, lowercase, blank filtering) and is the natural home for Phase 2 enhancements (frequency counts, category grouping) with zero changes to the LLM or API layers.

---

## 3. Architecture

```
POST /analyze-reviews
        │
        ▼
┌─────────────────┐
│   API Layer     │  validates input, calls orchestrator, returns response
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│   LLM Layer     │  single analyze_reviews() call → raw dict
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Processing Layer│  dedup, normalize → ReviewAnalysis
└─────────────────┘
```

---

## 4. Project Layout

```
ai-review-intelligence/
├── api/
│   ├── main.py               # FastAPI app, lifespan startup validation
│   └── routes/
│       └── reviews.py        # POST /analyze-reviews
├── core/
│   ├── llm/
│   │   ├── base.py           # BaseLLMProvider ABC
│   │   ├── factory.py        # build_provider(cfg) — match/case
│   │   ├── anthropic_provider.py
│   │   └── openai_provider.py
│   ├── processing/
│   │   └── normalizer.py     # normalize_analysis(raw) → ReviewAnalysis
│   ├── models.py             # ReviewRequest, ReviewAnalysis Pydantic models
│   └── errors.py             # LLMResponseError
├── prompts/
│   └── review_analysis.txt   # single prompt template
├── tests/
│   ├── test_api.py
│   ├── test_processing.py
│   └── test_providers.py
├── config.py                 # Config dataclass, loaded from env
├── .env.example
└── requirements.txt
```

---

## 5. Data Models

```python
# core/models.py

class ReviewRequest(BaseModel):
    reviews: list[str] = Field(..., min_length=1, max_length=50)

class ReviewAnalysis(BaseModel):
    summary: str
    sentiment: Literal["positive", "negative", "neutral", "mixed"]
    issues: list[str]
    highlights: list[str]
```

Input validation (empty list, >50 reviews) is enforced by Pydantic — FastAPI returns 422 automatically.

---

## 6. LLM Layer

### Base class

```python
# core/llm/base.py
class BaseLLMProvider(ABC):
    @abstractmethod
    def analyze_reviews(self, reviews: list[str]) -> dict: ...
```

### Factory

```python
# core/llm/factory.py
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

### Provider contract

Both providers:
1. Load `prompts/review_analysis.txt` via `lru_cache`
2. Format prompt with `reviews_json = json.dumps(reviews)`
3. Call their SDK requesting JSON output
4. Parse response — raise `LLMResponseError` on invalid JSON or missing required keys
5. Return raw `dict` — normalizer handles the rest

**Anthropic:** uses `claude-haiku-4-5-20251001` default, messages API with `max_tokens=1024`  
**OpenAI:** uses `gpt-4o-mini` default, `response_format={"type": "json_object"}`

---

## 7. Processing Layer

```python
# core/processing/normalizer.py

def normalize_analysis(raw: dict) -> ReviewAnalysis:
    issues = list(dict.fromkeys(i.lower().strip() for i in raw.get("issues", []) if i.strip()))
    highlights = list(dict.fromkeys(h.lower().strip() for h in raw.get("highlights", []) if h.strip()))
    return ReviewAnalysis(
        summary=raw["summary"].strip(),
        sentiment=raw["sentiment"],
        issues=issues,
        highlights=highlights,
    )
```

`dict.fromkeys` preserves insertion order while deduplicating. Phase 2 frequency counts and category grouping extend this function with no changes to the LLM or API layers.

---

## 8. Prompt Design

File: `prompts/review_analysis.txt`

```
You are a review analysis engine. Analyze the customer reviews below and return ONLY valid JSON.

Reviews:
{reviews_json}

Return this exact structure:
{{
  "summary": "one or two sentences summarising the overall customer experience",
  "sentiment": "positive|negative|neutral|mixed",
  "issues": ["short phrase", ...],
  "highlights": ["short phrase", ...]
}}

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

---

## 9. Configuration

```python
# config.py
@dataclass
class Config:
    llm_provider: str        # "anthropic" | "openai"
    anthropic_api_key: str
    anthropic_model: str     # default: claude-haiku-4-5-20251001
    openai_api_key: str
    openai_model: str        # default: gpt-4o-mini
```

| Variable | Default | Purpose |
|---|---|---|
| `LLM_PROVIDER` | `anthropic` | Active provider |
| `ANTHROPIC_API_KEY` | — | Required if provider=anthropic |
| `ANTHROPIC_MODEL` | `claude-haiku-4-5-20251001` | Cheap + fast default |
| `OPENAI_API_KEY` | — | Required if provider=openai |
| `OPENAI_MODEL` | `gpt-4o-mini` | Cheap default |

Only the active provider's API key is validated at startup — if `LLM_PROVIDER=anthropic`, only `ANTHROPIC_API_KEY` is checked; `OPENAI_API_KEY` is ignored. Missing required key raises `ValueError` at boot, not at request time.

---

## 10. API Endpoint

```
POST /analyze-reviews
Content-Type: application/json

{
  "reviews": ["review1", "review2", ...]
}
```

**Response 200:**
```json
{
  "summary": "...",
  "sentiment": "mixed",
  "issues": ["late delivery", "damaged packaging"],
  "highlights": ["good product quality"]
}
```

**Error responses:**

| Code | Cause |
|---|---|
| 422 | Empty list, >50 reviews, blank-only reviews |
| 502 | LLM returned malformed JSON or invalid sentiment value |
| 500 | Unexpected error |

---

## 11. Error Handling

| Scenario | Behaviour |
|---|---|
| Empty `reviews` list | 422 — Pydantic, no LLM call |
| `reviews` > 50 items | 422 — Pydantic, no LLM call |
| All reviews are blank strings | 422 — caught in route before LLM call |
| LLM returns invalid JSON | `LLMResponseError` → 502 |
| LLM returns invalid sentiment | Pydantic rejects in `normalize_analysis` → 502 |
| Missing API key at startup | `ValueError` — app fails fast at boot |
| Unknown `LLM_PROVIDER` | `ValueError` — app fails fast at boot |

No retries in Phase 1. Structured review analysis output is reliable enough that a retry mechanism adds complexity without proportional value.

---

## 12. Testing

**`test_api.py`** — happy path, empty list, >50 reviews, all-blank reviews, malformed LLM response (provider mocked)  
**`test_processing.py`** — dedup, lowercase normalisation, blank string filtering, mixed sentiment passthrough, missing keys  
**`test_providers.py`** — both AnthropicProvider and OpenAIProvider (SDKs mocked), valid JSON response, malformed JSON raises `LLMResponseError`

---

## 13. Out of Scope (Phase 1)

- Sentiment score (0–1 float)
- Issue frequency counts
- Category grouping (delivery / product / service)
- API key authentication
- Rate limiting
- Usage logging
- Billing

These are Phase 2 and Phase 3 concerns. Phase 2 will extend the processing layer; Phase 3 will add middleware.

---

## 14. Cost & Accuracy Notes

**Cost reduction:**
- Default to Haiku (Anthropic) or gpt-4o-mini (OpenAI) — 10–20× cheaper than flagship models with minimal quality loss for extraction tasks
- Single call per request (not 4 parallel calls)

**Accuracy improvement (future):**
- Add 2–3 few-shot examples to the prompt for complex mixed-sentiment batches
- Post-process issues with a small stopword list to reduce noise phrases
