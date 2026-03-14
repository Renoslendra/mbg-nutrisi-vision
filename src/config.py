"""Konstanta, path, dan konfigurasi nutrisi untuk MBG Nutrition Analyzer."""

from __future__ import annotations

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Environment detection
# ---------------------------------------------------------------------------
# Kaggle menyediakan env var KAGGLE_KERNEL_RUN_TYPE saat notebook berjalan.
IS_KAGGLE: bool = "KAGGLE_KERNEL_RUN_TYPE" in os.environ

# ---------------------------------------------------------------------------
# Path
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent

# Di Kaggle, output training disimpan di /kaggle/working/ agar bisa diunduh.
TRAIN_OUTPUT_DIR: Path = Path("/kaggle/working") if IS_KAGGLE else ROOT_DIR

DATA_YAML_PATH = ROOT_DIR / "data.yaml"
DEFAULT_WEIGHTS_PATH = TRAIN_OUTPUT_DIR / "runs" / "detect" / "mbg_yolo11x" / "weights" / "best.pt"
CORRECTIONS_CSV_PATH = ROOT_DIR / "corrections" / "manual_corrections.csv"

# ---------------------------------------------------------------------------
# Nutrisi per 100 g untuk setiap kategori makanan MBG
# ---------------------------------------------------------------------------
NUTRITION_PER_100G = {
    "buah": {"kalori_kcal": 60.0, "protein_g": 0.8, "karbohidrat_g": 15.0, "lemak_g": 0.2, "serat_g": 2.0},
    "lauk": {"kalori_kcal": 220.0, "protein_g": 18.0, "karbohidrat_g": 5.0, "lemak_g": 14.0, "serat_g": 0.0},
    "susu": {"kalori_kcal": 61.0, "protein_g": 3.2, "karbohidrat_g": 4.8, "lemak_g": 3.3, "serat_g": 0.0},
    "makanan_pokok": {
        "kalori_kcal": 175.0,
        "protein_g": 3.5,
        "karbohidrat_g": 38.0,
        "lemak_g": 0.3,
        "serat_g": 0.5,
    },
    "sayur": {"kalori_kcal": 35.0, "protein_g": 2.0, "karbohidrat_g": 6.0, "lemak_g": 0.3, "serat_g": 2.5},
}

# ---------------------------------------------------------------------------
# Bobot default per 1 komponen makanan pada porsi MBG (gram)
# ---------------------------------------------------------------------------
BASE_GRAMS = {
    "buah": 80.0,
    "lauk": 90.0,
    "susu": 200.0,
    "makanan_pokok": 150.0,
    "sayur": 70.0,
}

# ---------------------------------------------------------------------------
# Rasio area bbox terhadap gambar sebagai acuan porsi normal
# ---------------------------------------------------------------------------
BASE_AREA_RATIO = {
    "buah": 0.10,
    "lauk": 0.12,
    "susu": 0.10,
    "makanan_pokok": 0.20,
    "sayur": 0.12,
}
