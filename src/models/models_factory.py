# src/models/models_factory.py
"""Фабрика регрессоров с поддержкой масштабирования
и универсальной настройки."""

from typing import Dict
from sklearn.base import RegressorMixin
from sklearn.linear_model import (
    LinearRegression,
    Ridge,
    Lasso,
    ElasticNet,
)
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
)
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from config.globals import RANDOM_STATE


def _needs_scaling(model: RegressorMixin) -> bool:
    """Определяет, требует ли модель масштабирования признаков."""
    model_name = model.__class__.__name__
    return model_name in {
        "LinearRegression",
        "Ridge",
        "Lasso",
        "ElasticNet",
        "SVR",
        "KNeighborsRegressor",
    }


def make_model_pipeline(model: RegressorMixin) -> Pipeline:
    """Создаёт pipeline с масштабированием, если модель требует."""
    steps = []
    if _needs_scaling(model):
        steps.append(("scaler", StandardScaler()))
    steps.append(("model", model))
    return Pipeline(steps)


def get_model_registry() -> Dict[str, Pipeline]:
    """Возвращает словарь моделей, готовых к обучению.

    Все модели обёрнуты в Pipeline при необходимости масштабирования.
    Это гарантирует корректную работу без дополнительных усилий.

    Returns:
        Dict[str, Pipeline]: Имя → pipeline модели.
    """
    models = {
        # Линейные модели
        "LinearRegression":
            LinearRegression(),
        "Ridge":
            Ridge(
                alpha=1.0,
                random_state=RANDOM_STATE
                ),
        "Lasso":
            Lasso(
                alpha=0.1,
                random_state=RANDOM_STATE,
                max_iter=5000
                ),
        "ElasticNet":
            ElasticNet(
                alpha=0.1,
                l1_ratio=0.5,
                random_state=RANDOM_STATE,
                max_iter=5000
                ),
        # Деревья и ансамбли
        "DecisionTree":
            DecisionTreeRegressor(
                max_depth=10,
                random_state=RANDOM_STATE
                ),
        "RandomForest":
            RandomForestRegressor(
                n_estimators=100,
                random_state=RANDOM_STATE,
                n_jobs=-1,
                ),
        "GradientBoosting":
            GradientBoostingRegressor(
                n_estimators=100,
                random_state=RANDOM_STATE,
                ),
        # SVR и KNN
        "SVR":
            SVR(
                C=1.0,
                epsilon=0.1,
                kernel="rbf"
                ),
        "KNeighbors":
            KNeighborsRegressor(
                n_neighbors=5,
                n_jobs=-1
                ),
        # XGBoost
        "XGBoost":
            XGBRegressor(
                n_estimators=200,
                random_state=RANDOM_STATE,
                n_jobs=-1,
                ),
    }

    # Оборачиваем каждую модель в pipeline
    return {
        name: make_model_pipeline(model)
        for name, model in models.items()
    }
