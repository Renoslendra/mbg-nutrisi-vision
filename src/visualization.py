"""Visualisasi deteksi dan ringkasan gizi naratif."""

from __future__ import annotations

from typing import Dict, List

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.models import Detection


COLOR_MAP = {
    "buah": (255, 127, 14),
    "lauk": (214, 39, 40),
    "makanan_pokok": (31, 119, 180),
    "sayur": (44, 160, 44),
    "susu": (148, 103, 189),
}


def draw_detections(image: Image.Image, detections: List[Detection]) -> Image.Image:
    """Gambar bounding box dan label di atas gambar."""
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


def draw_masks_overlay(
    image: Image.Image,
    detections: List[Detection],
    alpha: float = 0.40,
) -> Image.Image:
    """Gambar mask semi-transparan (GrabCut) + bounding box di atas gambar.

    Deteksi tanpa mask_polygon tetap ditampilkan dengan bbox biasa.

    Args:
        image: Gambar sumber (PIL RGB).
        detections: Daftar Detection — mask_polygon opsional.
        alpha: Opasitas warna mask (0.0 = tembus pandang, 1.0 = solid).

    Returns:
        Gambar komposit RGB.
    """
    base = image.copy().convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw_ov = ImageDraw.Draw(overlay)

    for det in detections:
        color = COLOR_MAP.get(det.class_name, (255, 255, 0))
        fill_rgba = (*color, int(alpha * 255))

        if det.mask_polygon and len(det.mask_polygon) >= 3:
            # Gambar polygon mask dari GrabCut
            pts = [tuple(p) for p in det.mask_polygon]
            draw_ov.polygon(pts, fill=fill_rgba, outline=(*color, 255))
        else:
            # Fallback: fill bbox jika tidak ada mask
            x1, y1, x2, y2 = det.bbox_xyxy
            draw_ov.rectangle([x1, y1, x2, y2], fill=fill_rgba, outline=(*color, 255))

    # Komposit overlay + base
    composite = Image.alpha_composite(base, overlay).convert("RGB")

    # Gambar label di atas composite
    draw_label = ImageDraw.Draw(composite)
    font = ImageFont.load_default()
    for det in detections:
        x1, y1 = det.bbox_xyxy[0], det.bbox_xyxy[1]
        color = COLOR_MAP.get(det.class_name, (255, 255, 0))
        label = f"{det.class_name} ({det.confidence:.2f})"
        tx, ty, tx2, ty2 = draw_label.textbbox((x1, y1), label, font=font)
        draw_label.rectangle([tx, ty, tx2 + 4, ty2 + 2], fill=color)
        draw_label.text((x1 + 2, y1), label, fill=(0, 0, 0), font=font)

    return composite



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
