"""Serving endpoint: always predicts with whatever model currently holds the
'champion' alias in the MLflow Model Registry.

The model is loaded once at startup and cached in memory — a promotion in
run_cycle.py does NOT automatically propagate here. Call POST /reload (or
restart the process) to pick up a newly promoted champion. See DECISIONS.md
for why this is a deliberate simplification, not an oversight.

Run: uvicorn src.serving.app:app --reload
"""
import time
from contextlib import asynccontextmanager

import mlflow
import mlflow.sklearn
import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Response
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, field_validator

from src.champion_challenger.data import load_eval_set

MODEL_NAME = "champion_challenger_model"
CHAMPION_ALIAS = "champion"

mlflow.set_tracking_uri("sqlite:///mlflow.db")

FEATURE_NAMES = list(load_eval_set()[0].columns)

_state = {"model": None, "version": None}

# The 3 basic metrics the spec calls for: request count, latency, served
# model version. No alerting rules — see DECISIONS.md.
REQUEST_COUNT = Counter(
    "http_requests_total", "Total HTTP requests", ["method", "path", "status"]
)
REQUEST_LATENCY = Histogram(
    "http_request_duration_seconds", "HTTP request latency in seconds", ["method", "path"]
)
SERVED_MODEL_VERSION = Gauge(
    "served_model_version", "Registry version of the model currently being served"
)


def _load_champion() -> None:
    client = MlflowClient()
    try:
        mv = client.get_model_version_by_alias(MODEL_NAME, CHAMPION_ALIAS)
    except MlflowException:
        _state["model"] = None
        _state["version"] = None
        return
    _state["model"] = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@{CHAMPION_ALIAS}")
    _state["version"] = mv.version
    SERVED_MODEL_VERSION.set(int(mv.version))


@asynccontextmanager
async def lifespan(app: FastAPI):
    _load_champion()
    yield


app = FastAPI(title="Champion-Challenger Serving", lifespan=lifespan)


@app.middleware("http")
async def track_request_metrics(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    duration = time.perf_counter() - start
    path = request.url.path
    REQUEST_LATENCY.labels(method=request.method, path=path).observe(duration)
    REQUEST_COUNT.labels(method=request.method, path=path, status=response.status_code).inc()
    return response


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


class PredictRequest(BaseModel):
    features: list[float]

    @field_validator("features")
    @classmethod
    def check_length(cls, v: list[float]) -> list[float]:
        if len(v) != len(FEATURE_NAMES):
            raise ValueError(f"expected {len(FEATURE_NAMES)} features, got {len(v)}")
        return v


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/model-info")
def model_info():
    if _state["version"] is None:
        raise HTTPException(503, "no champion model registered yet")
    return {"model_name": MODEL_NAME, "champion_version": _state["version"]}


@app.post("/predict")
def predict(req: PredictRequest):
    if _state["model"] is None:
        raise HTTPException(503, "no champion model registered yet")
    X = pd.DataFrame([req.features], columns=FEATURE_NAMES)
    pred = int(_state["model"].predict(X)[0])
    proba = _state["model"].predict_proba(X)[0].tolist()
    return {
        "prediction": pred,
        "label": "fraud" if pred == 1 else "legitimate",
        "probabilities": proba,
        "served_by_model_version": _state["version"],
    }


@app.post("/reload")
def reload_champion():
    """Force-refresh the cached model from the registry's current champion alias."""
    _load_champion()
    if _state["version"] is None:
        raise HTTPException(503, "no champion model registered yet")
    return {"reloaded": True, "champion_version": _state["version"]}
