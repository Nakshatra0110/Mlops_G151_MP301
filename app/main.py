"""MP301 Hostel Mess Food Waste API.

Request rules live in app/schemas.py. The Stage 2 champion model
(mp301_waste_model, version 1, a Ridge pipeline) is loaded from
models/model.joblib. There is no fallback prediction: if the model file is
missing or invalid the service refuses to start. Requests handled without
startup get a 503. Every prediction writes exactly one JSON line to stdout.
"""
from __future__ import annotations

import json
import logging
import sys
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import List

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse

from app.schemas import (
    FEATURES,
    PARAMS,
    ROOT,
    BatchPredictRequest,
    BatchPredictResponse,
    HealthResponse,
    PredictRequest,
    PredictResponse,
)

MODEL_PATH = ROOT / PARAMS.get("paths", {}).get("model_out", "models/model.joblib")
CHAMPION_LABEL = "mp301_waste_model@champion"


# --------------------------------------------------------------------------- #
# Structured JSON logging: one JSON object per line on stdout
# --------------------------------------------------------------------------- #
class JsonFormatter(logging.Formatter):
    """Formats each log record as a single JSON line (request inputs are not logged)."""

    EXTRA_KEYS = ("prediction", "model", "status", "latency_ms", "batch_size", "error")

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "event": record.getMessage(),
        }
        for key in self.EXTRA_KEYS:
            if hasattr(record, key):
                payload[key] = getattr(record, key)
        return json.dumps(payload, ensure_ascii=False)


class _StdoutHandler(logging.StreamHandler):
    """Always writes to the current sys.stdout (also works under pytest capture)."""

    def __init__(self) -> None:
        super().__init__(sys.stdout)

    @property
    def stream(self):  # type: ignore[override]
        return sys.stdout

    @stream.setter
    def stream(self, value) -> None:
        pass


logger = logging.getLogger("mp301.api")
logger.setLevel(logging.INFO)
if not logger.handlers:
    _handler = _StdoutHandler()
    _handler.setFormatter(JsonFormatter())
    logger.addHandler(_handler)
logger.propagate = False


# --------------------------------------------------------------------------- #
# Model loading (no silent fallback)
# --------------------------------------------------------------------------- #
class ModelUnavailableError(RuntimeError):
    """The Stage 2 champion model could not be loaded."""


_MODEL = None


def get_model():
    """Return the champion model, loading it on first use. Raises if unavailable."""
    global _MODEL
    if _MODEL is not None:
        return _MODEL
    if not MODEL_PATH.exists():
        raise ModelUnavailableError(
            f"Champion model not found at {MODEL_PATH}. "
            "Commit models/model.joblib (Stage 2 champion) before starting the API."
        )
    try:
        model = joblib.load(MODEL_PATH)
    except Exception as exc:
        raise ModelUnavailableError(
            f"Could not load model from {MODEL_PATH}: {type(exc).__name__}: {exc}"
        ) from exc
    if not callable(getattr(model, "predict", None)):
        raise ModelUnavailableError(f"{MODEL_PATH} does not contain a model with predict()")
    names = getattr(model, "feature_names_in_", None)
    if names is not None and set(names) != set(FEATURES):
        raise ModelUnavailableError(
            f"Model was trained on {sorted(map(str, names))} but the API expects {sorted(FEATURES)}"
        )
    _MODEL = model
    logger.info("model_loaded", extra={"model": CHAMPION_LABEL, "status": "ok"})
    return _MODEL


def _require_model():
    try:
        return get_model()
    except ModelUnavailableError as exc:
        logger.error("model_unavailable", extra={"status": "error", "error": str(exc)})
        raise HTTPException(status_code=503, detail="Model unavailable")


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        get_model()  # fail fast: do not start without the champion model
    except ModelUnavailableError as exc:
        logger.error("startup_aborted_model_unavailable", extra={"status": "error", "error": str(exc)})
        raise
    yield


app = FastAPI(title="MP301 Hostel Mess Food Waste API", version="1.0", lifespan=lifespan)


def _predict_values(model, frame: pd.DataFrame) -> List[float]:
    try:
        return [float(v) for v in np.asarray(model.predict(frame), dtype=float).ravel()]
    except Exception as exc:  # model/feature mismatch etc.
        logger.error(
            "prediction_failed",
            extra={"status": "error", "error": type(exc).__name__, "model": CHAMPION_LABEL},
        )
        raise HTTPException(status_code=500, detail="Prediction failed")


def _log_prediction(value: float, latency_ms: float, batch_size: int | None = None) -> None:
    extra = {
        "prediction": round(value, 4),
        "model": CHAMPION_LABEL,
        "status": "ok",
        "latency_ms": round(latency_ms, 2),
    }
    if batch_size is not None:
        extra["batch_size"] = batch_size
    logger.info("prediction", extra=extra)


@app.get("/health", response_model=HealthResponse, responses={503: {"model": HealthResponse}})
def health():
    try:
        get_model()
    except ModelUnavailableError as exc:
        logger.error("model_unavailable", extra={"status": "error", "error": str(exc)})
        return JSONResponse(status_code=503, content={"status": "model_unavailable"})
    return HealthResponse(status="ok")


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest) -> PredictResponse:
    start = time.perf_counter()
    model = _require_model()
    frame = pd.DataFrame([request.model_dump()], columns=FEATURES)
    value = _predict_values(model, frame)[0]
    _log_prediction(value, (time.perf_counter() - start) * 1000)
    return PredictResponse(prediction=value)


@app.post("/predict/batch", response_model=BatchPredictResponse)
def predict_batch(request: BatchPredictRequest) -> BatchPredictResponse:
    start = time.perf_counter()
    model = _require_model()
    frame = pd.DataFrame([r.model_dump() for r in request.records], columns=FEATURES)
    values = _predict_values(model, frame)
    per_row_ms = (time.perf_counter() - start) * 1000 / len(values)
    for value in values:  # one JSON line per prediction
        _log_prediction(value, per_row_ms, batch_size=len(values))
    return BatchPredictResponse(predictions=values)
