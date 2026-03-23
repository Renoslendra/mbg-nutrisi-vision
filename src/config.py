"""Konstanta, path, dan konfigurasi nutrisi untuk MBG Nutrition Analyzer."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Load .env (dari root project, diam-diam — tidak error jika tidak ada)
# ---------------------------------------------------------------------------
_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(_ROOT / ".env", override=False)


# ---------------------------------------------------------------------------
# Environment detection
# ---------------------------------------------------------------------------
# Kaggle menyediakan env var KAGGLE_KERNEL_RUN_TYPE saat notebook berjalan.
IS_KAGGLE: bool = "KAGGLE_KERNEL_RUN_TYPE" in os.environ

# Mode production — nonaktifkan fitur debug
PRODUCTION: bool = os.environ.get("PRODUCTION", "false").lower() == "true"


# ---------------------------------------------------------------------------
# Path
# ---------------------------------------------------------------------------
ROOT_DIR = _ROOT

# Di Kaggle, output training disimpan di /kaggle/working/ agar bisa diunduh.
TRAIN_OUTPUT_DIR: Path = Path("/kaggle/working") if IS_KAGGLE else ROOT_DIR

DATA_YAML_PATH = ROOT_DIR / "data.yaml"

# Model weights — bisa dikonfigurasi via MODEL_WEIGHTS_PATH di .env
_weights_env = os.environ.get("MODEL_WEIGHTS_PATH", "").strip()
DEFAULT_WEIGHTS_PATH: Path = (
    (ROOT_DIR / _weights_env).resolve()
    if _weights_env
    else ROOT_DIR / "best perbaikan.pt"
)

# Corrections directory
_corrections_env = os.environ.get("CORRECTIONS_DIR", "corrections").strip()
CORRECTIONS_CSV_PATH = ROOT_DIR / _corrections_env / "manual_corrections.csv"


# ---------------------------------------------------------------------------
# LLM Vision — OpenRouter
# ---------------------------------------------------------------------------
OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"

# API key — wajib diisi via .env atau environment variable
OPENROUTER_API_KEY: str = os.environ.get("OPENROUTER_API_KEY", "")

# Model default
DEFAULT_LLM_MODEL: str = os.environ.get("LLM_MODEL", "google/gemini-2.0-flash-001")

# Daftar model yang tersedia untuk dipilih di UI
AVAILABLE_LLM_MODELS: list[str] = [
    "google/gemini-2.0-flash-001",
    "google/gemini-2.5-flash-preview",
    "openai/gpt-4o-mini",
    "openai/gpt-4o",
]


# ---------------------------------------------------------------------------
# FastAPI Server
# ---------------------------------------------------------------------------
APP_HOST: str = os.environ.get("APP_HOST", "0.0.0.0")
APP_PORT: int = int(os.environ.get("APP_PORT", "8000"))
APP_DEBUG: bool = os.environ.get("APP_DEBUG", "true").lower() == "true"

# CORS origins — pisahkan dengan koma di .env
_cors_raw = os.environ.get("CORS_ORIGINS", "*")
CORS_ORIGINS: list[str] = (
    ["*"]
    if _cors_raw.strip() == "*"
    else [o.strip() for o in _cors_raw.split(",") if o.strip()]
)


# ---------------------------------------------------------------------------
# Inferensi YOLO — Default Parameters
# ---------------------------------------------------------------------------
YOLO_CONFIDENCE: float = float(os.environ.get("YOLO_CONFIDENCE", "0.25"))
YOLO_RESCUE_CONF: float = float(os.environ.get("YOLO_RESCUE_CONF", "0.12"))
YOLO_MIN_CONF_POST: float = float(os.environ.get("YOLO_MIN_CONF_POST", "0.35"))
YOLO_HIGH_RECALL: bool = os.environ.get("YOLO_HIGH_RECALL", "true").lower() == "true"
PORTION_SCALE_FACTOR: float = float(os.environ.get("PORTION_SCALE_FACTOR", "1.0"))


# ---------------------------------------------------------------------------
# Nutrisi per 100 g untuk setiap kategori makanan MBG
# ---------------------------------------------------------------------------
NUTRITION_PER_100G = {
    "buah": {
        "kalori_kcal": 60.0,
        "protein_g": 0.8,
        "karbohidrat_g": 15.0,
        "lemak_g": 0.2,
        "serat_g": 2.0,
    },
    "lauk": {
        "kalori_kcal": 220.0,
        "protein_g": 18.0,
        "karbohidrat_g": 5.0,
        "lemak_g": 14.0,
        "serat_g": 0.0,
    },
    "susu": {
        "kalori_kcal": 61.0,
        "protein_g": 3.2,
        "karbohidrat_g": 4.8,
        "lemak_g": 3.3,
        "serat_g": 0.0,
    },
    "makanan_pokok": {
        "kalori_kcal": 175.0,
        "protein_g": 3.5,
        "karbohidrat_g": 38.0,
        "lemak_g": 0.3,
        "serat_g": 0.5,
    },
    "sayur": {
        "kalori_kcal": 35.0,
        "protein_g": 2.0,
        "karbohidrat_g": 6.0,
        "lemak_g": 0.3,
        "serat_g": 2.5,
    },
}


# ---------------------------------------------------------------------------
# Bobot default per 1 komponen makanan pada porsi MBG (gram)
# ---------------------------------------------------------------------------
BASE_GRAMS: dict[str, float] = {
    "buah": 80.0,
    "lauk": 90.0,
    "susu": 200.0,
    "makanan_pokok": 150.0,
    "sayur": 70.0,
}

# ---------------------------------------------------------------------------
# Rasio area bbox terhadap gambar sebagai acuan porsi normal
# ---------------------------------------------------------------------------
BASE_AREA_RATIO: dict[str, float] = {
    "buah": 0.10,
    "lauk": 0.12,
    "susu": 0.10,
    "makanan_pokok": 0.20,
    "sayur": 0.12,
}
