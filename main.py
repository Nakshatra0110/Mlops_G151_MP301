"""FastAPI application serving the trained model."""
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException

from app.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    HealthResponse,
    PredictionRequest,
    PredictionResponse,
)

logger = logging.getLogger("uvicorn.error")

# TODO: point this to wherever your teammate saves the trained model
MODEL_PATH = Path(os.getenv("MODEL_PATH", "models/model.joblib"))
MODEL_VERSION = os.getenv("MODEL_VERSION", "1.0.0")

state = {"model": None}


@asynccontextmanager
async def lifespan(app: FastAPI):
    if MODEL_PATH.exists():
        state["model"] = joblib.load(MODEL_PATH)
        logger.info("Model loaded from %s", MODEL_PATH)
    else:
        logger.warning("Model file not found at %s", MODEL_PATH)
    yield
    state["model"] = None


app = FastAPI(
    title="MLOps Prediction Service",
    description="Serves model predictions with validated inputs.",
    version="1.0.0",
    lifespan=lifespan,
)


def get_model():
    if state["model"] is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return state["model"]


@app.get("/", include_in_schema=False)
def root():
    return {"message": "Prediction service is running. See /docs"}


@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(status="ok", model_loaded=state["model"] is not None)


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    model = get_model()
    df = pd.DataFrame([request.model_dump()])
    try:
        pred = model.predict(df)[0]
    except Exception as e:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail=f"Prediction error: {e}")
    return PredictionResponse(prediction=float(pred), model_version=MODEL_VERSION)


@app.post("/predict/batch", response_model=BatchPredictionResponse)
def predict_batch(request: BatchPredictionRequest):
    model = get_model()
    df = pd.DataFrame([r.model_dump() for r in request.records])
    try:
        preds = model.predict(df)
    except Exception as e:
        logger.exception("Batch prediction failed")
        raise HTTPException(status_code=500, detail=f"Prediction error: {e}")
    return BatchPredictionResponse(
        predictions=[
            PredictionResponse(prediction=float(p), model_version=MODEL_VERSION)
            for p in preds
        ]
    )
