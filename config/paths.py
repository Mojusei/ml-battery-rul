# config/paths.py
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
MODELS_DIR = PROJECT_ROOT / "models"

# Пути по умолчанию
DEFAULT_DATA_PATH = RAW_DATA_DIR / "battery_dataset.csv"
