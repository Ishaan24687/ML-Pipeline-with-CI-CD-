"""FastAPI service for the news classifier.

Loads the persisted model lazily on first request and exposes:
    GET  /health   -> liveness + whether a model artifact is present
    POST /predict  -> {"text": "..."} -> predicted label + top-k confidences

Run with:
    uvicorn newsclf.serve:app --reload
    # or: python -m newsclf.serve
"""

from __future__ import annotations

import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .config import settings

app = FastAPI(title="newsclf", version="0.1.0")

# Cached model artifact, loaded on first prediction.
_artifact: dict | None = None


def get_artifact() -> dict:
    """Lazily load and cache the persisted model artifact."""
    global _artifact
    if _artifact is None:
        if not settings.model_path.exists():
            raise RuntimeError(
                f"No model at {settings.model_path}. "
                "Train one first with `python -m newsclf.train`."
            )
        _artifact = joblib.load(settings.model_path)
    return _artifact


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, description="News article text to classify")
    top_k: int = Field(5, ge=1, le=20, description="How many ranked labels to return")


class LabelScore(BaseModel):
    label: str
    confidence: float


class PredictResponse(BaseModel):
    label: str
    confidence: float
    top_k: list[LabelScore]


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_present": settings.model_path.exists()}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    try:
        artifact = get_artifact()
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    pipeline = artifact["pipeline"]
    target_names = artifact["target_names"]

    probs = pipeline.predict_proba([req.text])[0]
    ranked = sorted(
        zip(target_names, probs), key=lambda pair: pair[1], reverse=True
    )
    top = ranked[: req.top_k]

    return PredictResponse(
        label=top[0][0],
        confidence=float(top[0][1]),
        top_k=[LabelScore(label=name, confidence=float(p)) for name, p in top],
    )


def main() -> None:
    import uvicorn

    uvicorn.run("newsclf.serve:app", host="127.0.0.1", port=8000, reload=False)


if __name__ == "__main__":
    main()
