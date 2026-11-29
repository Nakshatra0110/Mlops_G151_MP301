"""Pydantic schemas and validation rules for the prediction service.

TODO: replace the placeholder features (age, income, score, category)
with the real input features of your team's model.
"""
from typing import List

from pydantic import BaseModel, ConfigDict, Field, field_validator

ALLOWED_CATEGORIES = {"a", "b", "c"}  # TODO: your real categories


class PredictionRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",  # reject unknown fields
        json_schema_extra={
            "example": {"age": 30, "income": 50000, "score": 0.7, "category": "a"}
        },
    )

    age: int = Field(..., ge=0, le=120, description="Age in years")
    income: float = Field(..., gt=0, description="Annual income")
    score: float = Field(..., ge=0.0, le=1.0, description="Normalized score (0-1)")
    category: str = Field(..., min_length=1, max_length=50)

    @field_validator("category")
    @classmethod
    def category_must_be_allowed(cls, v: str) -> str:
        v = v.strip().lower()
        if v not in ALLOWED_CATEGORIES:
            raise ValueError(f"category must be one of {sorted(ALLOWED_CATEGORIES)}")
        return v


class BatchPredictionRequest(BaseModel):
    records: List[PredictionRequest] = Field(..., min_length=1, max_length=100)


class PredictionResponse(BaseModel):
    prediction: float
    model_version: str = "1.0.0"


class BatchPredictionResponse(BaseModel):
    predictions: List[PredictionResponse]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
