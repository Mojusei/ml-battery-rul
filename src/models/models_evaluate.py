# src/models/models_evaluate.py
"""Оценка моделей с кросс-валидацией и сохранением лучшей модели."""

import joblib
import pandas as pd
from math import sqrt

from typing import Dict, Any, List
from pathlib import Path
from sklearn.model_selection import (
    train_test_split,
    KFold
)
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    mean_absolute_percentage_error,
    max_error
)
from sklearn.model_selection import cross_val_score

from config.globals import RANDOM_STATE
from config.paths import MODELS_DIR


def compute_holdout_metrics(
    y_true: pd.Series,
    y_pred: pd.Series,
) -> Dict[str, float]:
    """Вычисляет метрики качества на hold-out тестовом наборе.

    Args:
        y_true (pd.Series): Истинные значения.
        y_pred (pd.Series): Предсказанные значения.

    Returns:
        Dict[str, float]: Словарь с метриками:
            - MAE (Ah)
            - RMSE (Ah)
            - R²
            - MAPE (%)
            - Max Error (Ah)
    """
    return {
        "MAE (Ah)": mean_absolute_error(y_true, y_pred),
        "RMSE (Ah)": sqrt(mean_squared_error(y_true, y_pred)),
        "R²": r2_score(y_true, y_pred),
        "MAPE (%)": mean_absolute_percentage_error(y_true, y_pred) * 100,
        "Max Error (Ah)": max_error(y_true, y_pred),
    }


def perform_cv(
    model: Any,
    X: pd.DataFrame,
    y: pd.Series,
    cv_folds: int = 5,
    random_state: int = RANDOM_STATE,
) -> Dict[str, float]:
    """Выполняет кросс-валидацию и возвращает усреднённые метрики.

    Args:
        model (Any): Модель с интерфейсом sklearn (fit/predict).
        X (pd.DataFrame): Признаки.
        y (pd.Series): Целевая переменная.
        cv_folds (int): Число фолдов. По умолчанию 5.
        random_state (int): Фиксатор случайности. По умолчанию 42.

    Returns:
        Dict[str, float]: Словарь с метриками:
            - CV MAE (Ah)
            - CV R²
    """

    cv = KFold(n_splits=cv_folds, shuffle=True, random_state=random_state)

    mae_scores = -cross_val_score(
        model, X, y, cv=cv, scoring="neg_mean_absolute_error"
    )
    r2_scores = cross_val_score(model, X, y, cv=cv, scoring="r2")

    return {
        "CV MAE (Ah)": mae_scores.mean(),
        "CV R²": r2_scores.mean(),
    }


def train_and_predict(
    model: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
) -> pd.Series:
    """Обучает модель и возвращает предсказания на тестовом наборе.

    Args:
        model (Any): Модель с интерфейсом sklearn (fit/predict).
        X_train (pd.DataFrame): Обучающие признаки.
        y_train (pd.Series): Обучающая цель.
        X_test (pd.DataFrame): Тестовые признаки.

    Returns:
        pd.Series: Предсказанные значения на X_test.
    """
    model.fit(X_train, y_train)
    return model.predict(X_test)


def save_model(model: Any, save_path: Path) -> None:
    """Сохраняет модель с помощью joblib.

    Args:
        model (Any): Обученная модель.
        save_path (Path): Путь для сохранения модели.
    """
    save_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, save_path)
    print(f"Лучшая модель сохранена в: {save_path}")


def evaluate_models_with_cv(
    X: pd.DataFrame,
    y: pd.Series,
    models: Dict[str, Any],
    cv_folds: int = 5,
    test_size: float = 0.2,
    random_state: int = 42,
    save_best_to: Path = MODELS_DIR / "best_model.joblib",
) -> pd.DataFrame:
    """Сравнивает несколько моделей с кросс-валидацией и hold-out оценкой.

    Для каждой модели вычисляются метрики MAE, RMSE, R², MAPE (%) и Max Error
    на удерживаемом тестовом наборе. Также выполняется кросс-валидация
    по MAE и R² на обучающей части. Лучшая модель (по MAE на тесте)
    сохраняется через joblib, если указан путь.

    Args:
        X (pd.DataFrame): Признаки (features).
        y (pd.Series): Целевая переменная (например, Capacity).
        models (Dict[str, Any]): Словарь вида {"имя_модели": объект_модели}.
            Модель должна иметь методы fit() и predict().
        cv_folds (int): Число фолдов для кросс-валидации. По умолчанию 5.
        test_size (float): Доля тестовой выборки. По умолчанию 0.2.
        random_state (int): Фиксирует случайность для воспроизводимости.
        save_best_to (Path, optional): Путь для сохранения лучшей модели.

    Returns:
        pd.DataFrame: Таблица с результатами сравнения. Колонки:
            - Model
            - MAE (Ah)
            - RMSE (Ah)
            - R²
            - MAPE (%)
            - Max Error (Ah)
            - CV MAE (Ah)
            - CV R²
            Отсортирована по возрастанию MAE (Ah).
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    results: List[Dict[str, Any]] = []
    best_model = None
    best_mae = float("inf")

    for name, model in models.items():
        # Обучение и предсказание на hold-out тесте
        y_pred = train_and_predict(model, X_train, y_train, X_test)
        holdout_metrics = compute_holdout_metrics(y_test, y_pred)

        # Кросс-валидация на обучающей части
        cv_metrics = perform_cv(
            model, X_train, y_train, cv_folds, random_state
            )

        # Сбор результатов
        record: Dict[str, Any] = {"Model": name}
        record.update(holdout_metrics)
        record.update(cv_metrics)
        results.append(record)

        # Отслеживаем модель с наименьшим MAE на тесте
        if holdout_metrics["MAE (Ah)"] < best_mae:
            best_mae = holdout_metrics["MAE (Ah)"]
            best_model = model

    results_df = pd.DataFrame(results).sort_values("MAE (Ah)")

    # Сохранение лучшей модели
    save_model(best_model, save_best_to)

    return results_df
