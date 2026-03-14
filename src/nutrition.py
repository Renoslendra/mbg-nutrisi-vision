"""Estimasi berat gram dan komputasi nutrisi per deteksi."""

from __future__ import annotations

from typing import Dict, List, Tuple

import pandas as pd

from src.config import BASE_AREA_RATIO, BASE_GRAMS, NUTRITION_PER_100G
from src.models import Detection


def estimate_grams(class_name: str, area_ratio: float, scale_factor: float) -> float:
    base_grams = BASE_GRAMS.get(class_name, 80.0)
    base_ratio = BASE_AREA_RATIO.get(class_name, 0.12)

    if base_ratio <= 0:
        base_ratio = 0.12

    ratio_factor = area_ratio / base_ratio
    ratio_factor = min(max(ratio_factor, 0.4), 2.5)

    return base_grams * ratio_factor * scale_factor


def compute_nutrition(
    detections: List[Detection], scale_factor: float
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    rows = []
    totals = {
        "gram": 0.0,
        "kalori_kcal": 0.0,
        "protein_g": 0.0,
        "karbohidrat_g": 0.0,
        "lemak_g": 0.0,
        "serat_g": 0.0,
    }

    for det in detections:
        nutr = NUTRITION_PER_100G.get(det.class_name)
        if nutr is None:
            continue

        grams = estimate_grams(det.class_name, det.area_ratio, scale_factor)
        scale = grams / 100.0

        row = {
            "kelas": det.class_name,
            "confidence": round(det.confidence, 3),
            "estimasi_gram": round(grams, 1),
            "kalori_kcal": nutr["kalori_kcal"] * scale,
            "protein_g": nutr["protein_g"] * scale,
            "karbohidrat_g": nutr["karbohidrat_g"] * scale,
            "lemak_g": nutr["lemak_g"] * scale,
            "serat_g": nutr["serat_g"] * scale,
        }
        rows.append(row)

        totals["gram"] += grams
        for key in ["kalori_kcal", "protein_g", "karbohidrat_g", "lemak_g", "serat_g"]:
            totals[key] += row[key]

    detail_df = pd.DataFrame(rows)

    if not detail_df.empty:
        num_cols = ["kalori_kcal", "protein_g", "karbohidrat_g", "lemak_g", "serat_g"]
        detail_df[num_cols] = detail_df[num_cols].round(2)

    for key in totals:
        totals[key] = round(totals[key], 2)

    return detail_df, totals
