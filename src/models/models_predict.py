# src/models/models_predict.py
"""Модуль для предсказания SoH с загруженной моделью."""


import joblib
import pandas as pd
from config.paths import MODELS_DIR

MODEL_PATH = MODELS_DIR / "best_model.joblib"
_model = None


def get_model():
    """Ленивая загрузка модели (singleton)."""
    global _model
    if _model is None:
        _model = joblib.load(MODEL_PATH)
    return _model


def predict_soh(cycle: int, voltage: float, current: float, temperature: float,
                charge_time: float, discharge_time: float,
                internal_resistance: float, ambient_humidity: float,
                c_rate: float, soh_input: float) -> float:
    """Делает предсказание ёмкости на основе входных признаков.

    Args:
        Все признаки из датасета (кроме BatteryID, BatchID).

    Returns:
        float: Предсказанная ёмкость (Ah).
    """
    model = get_model()
    X = pd.DataFrame([{
        "Cycle": cycle,
        "Voltage": voltage,
        "Current": current,
        "Temperature": temperature,
        "ChargeTime": charge_time,
        "DischargeTime": discharge_time,
        "InternalResistance": internal_resistance,
        "AmbientHumidity": ambient_humidity,
        "C_Rate": c_rate,
        "SOH": soh_input,
    }])
    return model.predict(X)[0]
