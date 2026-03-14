"""Visualisasi deteksi dan ringkasan gizi naratif."""

from __future__ import annotations

from typing import Dict, List

from PIL import Image, ImageDraw, ImageFont

from src.models import Detection


COLOR_MAP = {
    "buah": (255, 127, 14),
    "lauk": (214, 39, 40),
    "makanan_pokok": (31, 119, 180),
    "sayur": (44, 160, 44),
}


def draw_detections(image: Image.Image, detections: List[Detection]) -> Image.Image:
    canvas = image.copy().convert("RGB")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    for det in detections:
        x1, y1, x2, y2 = det.bbox_xyxy
        color = COLOR_MAP.get(det.class_name, (255, 255, 0))
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)

        label = f"{det.class_name} ({det.confidence:.2f})"
        tx, ty, tx2, ty2 = draw.textbbox((x1, y1), label, font=font)
        draw.rectangle([tx, ty, tx2 + 4, ty2 + 2], fill=color)
        draw.text((x1 + 2, y1), label, fill=(0, 0, 0), font=font)

    return canvas


def generate_llm_style_summary(totals: Dict[str, float]) -> str:
    kcal = totals["kalori_kcal"]
    protein = totals["protein_g"]
    carb = totals["karbohidrat_g"]
    fat = totals["lemak_g"]
    fiber = totals["serat_g"]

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

    macro_ratio_text = (
        f"Perkiraan komposisi makro: karbohidrat {carb:.1f} g, "
        f"protein {protein:.1f} g, lemak {fat:.1f} g."
    )

    return "\n".join([f"- {n}" for n in notes] + [f"- {macro_ratio_text}"])
