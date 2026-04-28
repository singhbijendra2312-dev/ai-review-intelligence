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
