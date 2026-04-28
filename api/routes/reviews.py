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
