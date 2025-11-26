# src/data/data_load.py
"""Загрузка и препроцессинг данных"""

from pathlib import Path
import pandas as pd
from typing import Tuple


def load_battery_data(data_path: Path) -> pd.DataFrame:
    """Загружает датасет из CSV-файла.

    Args:
        data_path (Path): Путь к файлу battery_dataset.csv.

    Returns:
        pd.DataFrame: Загруженный датафрейм.
    """
    return pd.read_csv(data_path)


def prepare_features_and_target(
    df: pd.DataFrame,
    target_col: str = "Capacity"
) -> Tuple[pd.DataFrame, pd.Series]:
    """Подготавливает признаки и целевую переменную.

    Args:
        df (pd.DataFrame): Исходный датафрейм.
        target_col (str): Имя целевой переменной. По умолчанию "Capacity".

    Returns:
        Tuple[pd.DataFrame, pd.Series]: Признаки X и целевая переменная y.
    """
    # Числовые признаки (исключаем ID и категориальные)
    feature_cols = [
        "Cycle",
        "Voltage",
        "Current",
        "Temperature",
        "ChargeTime",
        "DischargeTime",
        "InternalResistance",
        "AmbientHumidity",
        "C_Rate",
        "SOH"
    ]
    X = df[feature_cols].copy()
    y = df[target_col].copy()
    return X, y
