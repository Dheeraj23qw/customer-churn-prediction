"""HTTP API for churn scoring.

Run: uvicorn churn_predictor.api:app --host 0.0.0.0 --port 8000
"""

import logging
import time
import uuid
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from . import config
from .predict import InvalidCustomerError, load_model_assets, model_metadata, predict_batch, predict_churn, tuned_threshold
from .schemas import Customer

log = logging.getLogger("churn_predictor.api")
logging.basicConfig(level=logging.INFO, format='{"ts":"%(asctime)s","level":"%(levelname)s","msg":%(message)s}')


@asynccontextmanager
async def lifespan(_: FastAPI):
    load_model_assets()  # fail at startup, not on the first request
    yield


app = FastAPI(title="Customer Churn Predictor", version="1.0.0", lifespan=lifespan)


class PredictRequest(BaseModel):
    customer: Customer
    threshold: float | None = Field(default=None, gt=0, le=1, description="Override the tuned decision threshold")


class PredictResponse(BaseModel):
    churn_probability: float
    churn_prediction: int
    risk_level: str
    threshold_used: float
    key_factors: list[str]
    model_version: str


class BatchRequest(BaseModel):
    customers: list[Customer] = Field(min_length=1, max_length=config.MAX_BATCH_ROWS)
    threshold: float | None = Field(default=None, gt=0, le=1)


class BatchItem(BaseModel):
    churn_probability: float
    churn_prediction: int
    risk_level: str


class BatchResponse(BaseModel):
    results: list[BatchItem]
    threshold_used: float
    model_version: str


@app.middleware("http")
async def access_log(request: Request, call_next):
    # Logs method, path, status and latency only: never customer records.
    rid = request.headers.get("x-request-id") or uuid.uuid4().hex
    start = time.perf_counter()
    response = await call_next(request)
    ms = (time.perf_counter() - start) * 1000
    response.headers["x-request-id"] = rid
    log.info('"%s %s %d %.1fms rid=%s"', request.method, request.url.path, response.status_code, ms, rid)
    return response


def _version() -> str:
    return model_metadata().get("model_version", "unversioned")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/v1/model")
def model_info():
    _, metrics, _ = load_model_assets()
    m = metrics or {}
    return {
        "model_version": _version(),
        "threshold": tuned_threshold(),
        "test_roc_auc": m.get("test_roc_auc"),
        "at_threshold": {k: v for k, v in (m.get("optimal_threshold") or {}).items() if k != "confusion_matrix"},
        "metadata": model_metadata(),
    }


@app.post("/v1/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    try:
        res = predict_churn(req.customer.model_dump(), req.threshold)
    except InvalidCustomerError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    return PredictResponse(**res, model_version=_version())


@app.post("/v1/predict/batch", response_model=BatchResponse)
def predict_many(req: BatchRequest):
    df = pd.DataFrame([c.model_dump() for c in req.customers])
    try:
        out = predict_batch(df, req.threshold)
    except InvalidCustomerError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    return BatchResponse(
        results=[
            BatchItem(churn_probability=float(p), churn_prediction=int(c), risk_level=r)
            for p, c, r in zip(out["Churn_Probability"], out["Churn_Prediction"], out["Risk_Level"], strict=True)
        ],
        threshold_used=req.threshold if req.threshold is not None else tuned_threshold(),
        model_version=_version(),
    )
