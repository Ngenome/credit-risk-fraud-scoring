from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from app.cache import PredictionCache
from src.pipeline import CreditRiskPipeline

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
LOGGER = logging.getLogger(__name__)


class CreditRiskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    annual_income: float = Field(..., ge=0)
    debt_to_income: float = Field(..., ge=0, le=1)
    loan_amount: float = Field(..., ge=0)
    credit_score: int = Field(..., ge=300, le=850)
    num_recent_inquiries: int = Field(..., ge=0)
    account_age_months: int = Field(..., ge=0)
    prior_default: int = Field(..., ge=0, le=1)
    transaction_amount: float = Field(..., ge=0)
    device_risk_score: float = Field(..., ge=0, le=1)
    loan_purpose: str = Field(..., min_length=2, max_length=64)
    employment_status: str = Field(..., min_length=2, max_length=64)
    ip_country: str = Field(..., min_length=2, max_length=2)


class PredictionResponse(BaseModel):
    risk_probability: float
    risk_band: str
    model_version: str
    cached: bool


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: str | None
    cache_enabled: bool


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    model_path = Path(os.getenv("MODEL_PATH", "models/credit_risk_pipeline.joblib"))
    app.state.pipeline = CreditRiskPipeline.load(model_path)
    app.state.cache = PredictionCache.from_env()
    LOGGER.info(
        "credit_risk_service_started",
        extra={
            "model_path": str(model_path),
            "model_version": app.state.pipeline.metadata.model_version,
            "cache_enabled": app.state.cache.client is not None,
        },
    )
    try:
        yield
    finally:
        await app.state.cache.close()


app = FastAPI(
    title="Credit Risk and Fraud Scoring API",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    pipeline = _get_pipeline()
    cache = _get_cache()
    return HealthResponse(
        status="ok",
        model_loaded=True,
        model_version=pipeline.metadata.model_version,
        cache_enabled=cache.client is not None,
    )


@app.post("/score", response_model=PredictionResponse)
async def score_credit_risk(request: CreditRiskRequest) -> PredictionResponse:
    pipeline = _get_pipeline()
    cache = _get_cache()
    profile = _model_dump(request)

    cached_payload = await cache.get(profile)
    if cached_payload is not None:
        return PredictionResponse(**cached_payload, cached=True)

    try:
        probability = float(pipeline.predict_proba(profile)[0])
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        LOGGER.exception("prediction_failed")
        raise HTTPException(status_code=500, detail="Prediction failed.") from exc

    payload = {
        "risk_probability": round(probability, 6),
        "risk_band": _risk_band(probability),
        "model_version": pipeline.metadata.model_version,
    }
    await cache.set(profile, payload)
    return PredictionResponse(**payload, cached=False)


def _get_pipeline() -> CreditRiskPipeline:
    pipeline = getattr(app.state, "pipeline", None)
    if not isinstance(pipeline, CreditRiskPipeline):
        raise HTTPException(status_code=503, detail="Model is not loaded.")
    return pipeline


def _get_cache() -> PredictionCache:
    cache = getattr(app.state, "cache", None)
    if not isinstance(cache, PredictionCache):
        raise HTTPException(status_code=503, detail="Cache is not initialized.")
    return cache


def _risk_band(probability: float) -> str:
    if probability >= 0.75:
        return "high"
    if probability >= 0.4:
        return "medium"
    return "low"


def _model_dump(model: BaseModel) -> dict[str, Any]:
    if hasattr(model, "model_dump"):
        return model.model_dump()
    return model.dict()
