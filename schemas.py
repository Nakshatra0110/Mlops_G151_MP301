"""Pydantic schemas and validation rules for the MP301 prediction API."""
from __future__ import annotations

import sys
from pathlib import Path

from typing import List

from pydantic import BaseModel, ConfigDict, Field, field_validator

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from src.mp301.config_ml import load_params  # noqa: E402

    PARAMS = load_params()
except Exception:  # only the API limits default; the model itself is never faked
    PARAMS = {"api": {"max_cooked_kg": 1500, "min_plate_size_cm": 10}}

API_CFG = PARAMS.get("api", {})

# Feature order used when training the Stage 2 champion (Ridge pipeline).
FEATURES = [
    "students_registered",
    "attendance_pct",
    "menu_rating",
    "temp_c",
    "cooked_kg",
    "plate_size_cm",
    "meal",
    "hostel",
]

# Levels seen in training (meal and hostel are clean, see Stage 2 findings).
ALLOWED_MEALS = ("breakfast", "lunch", "dinner")
ALLOWED_HOSTELS = ("Boys Hostel 1", "Boys Hostel 2", "Girls Hostel")

MAX_BATCH_SIZE = 100


class PredictRequest(BaseModel):
    """One mess meal. Invalid values are rejected with 422 before the model runs.

    Ranges also block the known data problems from Stage 2: the -999 temperature
    sentinel and the x10 plate-size unit mix-up (e.g. 269 cm) are not accepted.
    """

    model_config = ConfigDict(
        extra="forbid",  # unknown fields are errors, not silently ignored
        json_schema_extra={
            "example": {
                "students_registered": 220,
                "attendance_pct": 85.0,
                "menu_rating": 3.8,
                "temp_c": 27.5,
                "cooked_kg": 140.0,
                "plate_size_cm": 27.0,
                "meal": "lunch",
                "hostel": "Boys Hostel 1",
            }
        },
    )

    students_registered: int = Field(..., ge=0, description="Students registered for the mess")
    attendance_pct: float = Field(..., ge=0, le=100, description="Attendance in percent")
    menu_rating: float = Field(..., ge=0, le=5, description="Menu rating, 0 to 5")
    temp_c: float = Field(..., ge=-50, le=60, description="Temperature in Celsius")
    cooked_kg: float = Field(
        ..., ge=0, le=API_CFG.get("max_cooked_kg", 1500), description="Food cooked, kg"
    )
    plate_size_cm: float = Field(
        ...,
        ge=API_CFG.get("min_plate_size_cm", 10),
        le=100,
        description="Plate diameter in cm",
    )
    meal: str = Field(..., min_length=1, description="breakfast, lunch or dinner")
    hostel: str = Field(..., min_length=1, description="Boys Hostel 1/2 or Girls Hostel")

    @field_validator("meal")
    @classmethod
    def _check_meal(cls, v: str) -> str:
        v = v.strip().lower()
        if v not in ALLOWED_MEALS:
            raise ValueError(f"meal must be one of {list(ALLOWED_MEALS)}")
        return v

    @field_validator("hostel")
    @classmethod
    def _check_hostel(cls, v: str) -> str:
        lookup = {h.lower(): h for h in ALLOWED_HOSTELS}
        key = " ".join(v.split()).lower()
        if key not in lookup:
            raise ValueError(f"hostel must be one of {list(ALLOWED_HOSTELS)}")
        return lookup[key]


class PredictResponse(BaseModel):
    prediction: float = Field(..., description="Predicted food waste in kg")


class BatchPredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    records: List[PredictRequest] = Field(
        ..., min_length=1, max_length=MAX_BATCH_SIZE, description="1 to 100 meals"
    )


class BatchPredictResponse(BaseModel):
    predictions: List[float] = Field(..., description="Predicted waste in kg, same order as records")


class HealthResponse(BaseModel):
    status: str
