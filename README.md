# Battery State of Health (SoH) Prediction

> Прогнозирование ёмкости и состояния здоровья (SoH) литий-ионных аккумуляторов с помощью машинного обучения.

Этот проект демонстрирует построение  регрессионной модели для оценки износа аккумуляторов на основе параметров циклов заряда-разряда. Решение ориентировано на применение в системах мониторинга (BMS), предиктивного обслуживания и анализа данных из IoT-устройств. 
Решение пока еще не полностью готово, но планируется доработка

---

## 🎯 Цель

Прогнозировать **оставшуюся ёмкость (Capacity, Ah)** и **State of Health (SoH, %)** аккумулятора на основе:
- Номера цикла,
- Напряжения, тока, температуры,
- Времени заряда/разряда,
- Внутреннего сопротивления и других параметров.

Модель может использоваться для:
- Оценки износа без разборки батареи,
- Планирования замены аккумуляторов,
- Интеграции в embedded-системы или облачные сервисы.

---

## 📊 Данные

- **Источник**: [Battery State of Health Dataset (Kaggle)](https://www.kaggle.com/datasets/freshersstaff/battery-state-of-health-dataset)
- **Формат**: CSV
- **Объём**: 2 000+ записей
- **Батареи**: 4 партии (BatchA–D)
- **Признаки**: `Cycle`, `Voltage`, `Current`, `Temperature`, `ChargeTime`, `DischargeTime`, `InternalResistance`, `AmbientHumidity`, `C_Rate`
- **Целевые переменные**: `Capacity` (Ah), `SOH` (%)

---

## 🧠 Моделирование

- **Тип задачи**: Регрессия
- **Сравнённые модели**:
  - Linear Regression
  - Ridge
  - Lasso
  - ElasticNet
  - Random Forest
  - Gradient Boosting
  - XGBoost
  - SVR
  - KNN
- **Метрики оценки**:
  - MAE (Ah) — основная метрика (интерпретируема в физических единицах),
  - RMSE,
  - R²,
  - MAPE (%),
  - Max Error (Ah).
- **Валидация**: Кросс-валидация (5-fold) + hold-out тест
- **Лучшая модель**: **Linear Regression**  
  → MAE ≈ **0.03 Ah**, R² > **0.98**  
  → Простота, интерпретируемость и отсутствие переобучения на линейно деградирующих данных.

---

## 📂 Структура проекта

```text
ml-battery-soh/
├── config/                # Централизованные пути
├── data/
│   └── raw/               # Исходный датасет (battery_dataset.csv)
├── notebooks/
│   ├── 01_eda_battery_dataset.ipynb      # Разведочный анализ
│   └── 02_model_comparison_cv.ipynb      # Обучение и сравнение моделей
├── src/
│   └── modeling/
│       ├── data_loader.py       # Загрузка данных
│       ├── model_factory.py     # Создание моделей
│       └── evaluate.py          # Оценка с CV и метриками
├── models/
│   └── best_model.joblib        # Сохранённая лучшая модель
├── api/                       # (опционально) FastAPI-сервис
├── pyproject.toml             # Зависимости (Poetry)
└── README.md
```

---

## 🚀 Как запустить

1.  Установите зависимости:

```bash
poetry install --with dev
```

2. Поместите датасет в `data/raw/battery_dataset.csv`.

3. Запустите ноутбуки в VSCode/Jupyter:
- `01_eda_battery_dataset.ipynb` — исследование данных,
- `02_model_comparison_cv.ipynb` — обучение и выбор модели.

4. Результат:  
- Графики метрик,  
- Сохранённая модель в `models/best_model.joblib`.

---

## 🔌 Интеграция: 
Модель готова к интеграции:
- Через FastAPI (см. `api/`)
- В пакетные скрипты (пример в `src/modeling/predict.py`).

Пример предсказания:
```python
from src.modeling.predict import predict_soh

capacity = predict_soh(
    cycle=100,
    voltage=3.6,
    current=1.2,
    temperature=25.0,
    charge_time=90.0,
    discharge_time=80.0,
    internal_resistance=0.08,
    ambient_humidity=50.0,
    c_rate=1.0,
    soh_input=90.0
)
# → capacity ≈ 2.25 Ah
```

---

## 📈 Почему линейная регрессия — лучший выбор?     
- Деградация ёмкости почти линейна по циклам,
- Данные чистые и лабораторные (минимум шума),
- Сложные модели (XGBoost, RF) переобучаются на незначимые флуктуации,
- Линейная модель — интерпретируема, быстра и стабильна.

---

## 📄 Лицензия
MIT License — свободно используйте, модифицируйте и распространяйте.