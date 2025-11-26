# api/main.py
"""Точка входа FastAPI-сервиса."""

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from src.models.models_predict import predict_soh
from api.schemas import BatteryInput, PredictionResponse

app = FastAPI(
    title="Battery SoH Predictor",
    description="Прогнозирование ёмкости литий-ионных аккумуляторов",
    version="0.1.0"
)


@app.post("/predict", response_model=PredictionResponse)
async def predict(input_data: BatteryInput):
    try:
        capacity = predict_soh(
            cycle=input_data.cycle,
            voltage=input_data.voltage,
            current=input_data.current,
            temperature=input_data.temperature,
            charge_time=input_data.charge_time,
            discharge_time=input_data.discharge_time,
            internal_resistance=input_data.internal_resistance,
            ambient_humidity=input_data.ambient_humidity,
            c_rate=input_data.c_rate,
            soh_input=input_data.soh_input
        )
        return PredictionResponse(capacity_ah=round(capacity, 4))
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"error": str(e), "message": "Prediction failed"}
        )


@app.get("/health")
async def health_check():
    return {"status": "OK"}
