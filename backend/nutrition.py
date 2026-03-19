from __future__ import annotations

from typing import Dict, List, Tuple

from .detector import Detection

NUTRITION_PER_100G = {
    "buah": {"kalori_kcal": 60.0, "protein_g": 0.8, "karbohidrat_g": 15.0, "lemak_g": 0.2, "serat_g": 2.0},
    "lauk": {"kalori_kcal": 220.0, "protein_g": 18.0, "karbohidrat_g": 5.0, "lemak_g": 14.0, "serat_g": 0.0},
    "susu": {"kalori_kcal": 61.0, "protein_g": 3.2, "karbohidrat_g": 4.8, "lemak_g": 3.3, "serat_g": 0.0},
    "makanan_pokok": {"kalori_kcal": 175.0, "protein_g": 3.5, "karbohidrat_g": 38.0, "lemak_g": 0.3, "serat_g": 0.5},
    "sayur": {"kalori_kcal": 35.0, "protein_g": 2.0, "karbohidrat_g": 6.0, "lemak_g": 0.3, "serat_g": 2.5},
}

BASE_GRAMS = {"buah": 80.0, "lauk": 90.0, "susu": 200.0, "makanan_pokok": 150.0, "sayur": 70.0}
BASE_AREA_RATIO = {"buah": 0.10, "lauk": 0.12, "susu": 0.10, "makanan_pokok": 0.20, "sayur": 0.12}


def estimate_grams(class_name: str, area_ratio: float, scale_factor: float) -> float:
    base = BASE_GRAMS.get(class_name, 80.0)
    base_ratio = BASE_AREA_RATIO.get(class_name, 0.12) or 0.12
    factor = min(max(area_ratio / base_ratio, 0.4), 2.5)
    return base * factor * scale_factor


def compute_nutrition(
    detections: List[Detection], scale_factor: float
) -> Tuple[List[Dict], Dict[str, float], str]:
    items: List[Dict] = []
    totals = {"kalori_kcal": 0.0, "protein_g": 0.0, "karbohidrat_g": 0.0, "lemak_g": 0.0, "serat_g": 0.0}
    total_gram = 0.0

    for d in detections:
        nutr = NUTRITION_PER_100G.get(d.class_name)
        if not nutr:
            continue
        grams = estimate_grams(d.class_name, d.area_ratio, scale_factor)
        scale = grams / 100.0
        item = {
            "class_name": d.class_name,
            "confidence": round(d.confidence, 3),
            "estimasi_gram": round(grams, 1),
            "nutrition": {k: round(v * scale, 2) for k, v in nutr.items()},
        }
        items.append(item)
        total_gram += grams
        for k in totals:
            totals[k] += nutr[k] * scale

    totals = {k: round(v, 2) for k, v in totals.items()}

    # Generate summary
    summary = _generate_summary(totals)
    return items, totals, summary


def _generate_summary(totals: Dict[str, float]) -> str:
    kcal = totals["kalori_kcal"]
    protein = totals["protein_g"]
    fiber = totals["serat_g"]
    carb = totals["karbohidrat_g"]
    fat = totals["lemak_g"]

    notes = []
    if kcal < 450:
        notes.append("Energi total masih relatif rendah untuk porsi makan utama.")
    elif kcal <= 750:
        notes.append("Energi total berada di rentang moderat untuk satu porsi makan.")
    else:
        notes.append("Energi total cukup tinggi, cocok untuk kebutuhan energi besar.")

    if protein < 20:
        notes.append("Protein masih rendah; dapat ditingkatkan dengan lauk berprotein tinggi.")
    elif protein <= 35:
        notes.append("Protein sudah cukup untuk membantu kebutuhan harian.")
    else:
        notes.append("Protein tergolong tinggi dan baik untuk pemulihan otot.")

    if fiber < 5:
        notes.append("Serat relatif rendah, tambahkan sayur/buah bila memungkinkan.")
    else:
        notes.append("Serat cukup baik untuk membantu pencernaan.")

    notes.append(
        f"Perkiraan komposisi makro: karbohidrat {carb:.1f} g, protein {protein:.1f} g, lemak {fat:.1f} g."
    )
    return "\n".join(f"• {n}" for n in notes)
