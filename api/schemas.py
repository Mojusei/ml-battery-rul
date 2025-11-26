# api/schemas.py
"""Pydantic-модели для валидации запросов и ответов."""

from pydantic import BaseModel, Field


class BatteryInput(BaseModel):
    cycle: int = Field(..., ge=1)
    voltage: float = Field(..., ge=0.0)
    current: float = Field(..., ge=0.0)
    temperature: float
    charge_time: float = Field(..., ge=0.0)
    discharge_time: float = Field(..., ge=0.0)
    internal_resistance: float = Field(..., ge=0.0)
    ambient_humidity: float = Field(..., ge=0.0, le=100.0)
    c_rate: float = Field(..., ge=0.0)
    soh_input: float = Field(..., ge=0.0, le=100.0)


class PredictionResponse(BaseModel):
    capacity_ah: float
    message: str = "OK"
