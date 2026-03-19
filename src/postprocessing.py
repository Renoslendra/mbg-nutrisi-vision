"""Post-processing deteksi: slot filter, NMS, koreksi semantik tray MBG."""

from __future__ import annotations

from typing import Dict, List, Tuple

from PIL import Image

from src.heuristics import _is_fruit_like_crop, _is_milk_like_crop, _is_egg_like_crop
from src.models import Detection


# ---------------------------------------------------------------------------
# Utilitas geometri
# ---------------------------------------------------------------------------

def _bbox_iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1, (bx2 - bx1) * (by2 - by1))

    union = area_a + area_b - inter_area
    if union <= 0:
        return 0.0
    return inter_area / union


def _slot_id(det: Detection, image_size: Tuple[int, int]) -> str:
    """Tentukan slot tray MBG 5-slot berdasarkan posisi centroid bbox."""
    w, h = image_size
    x1, y1, x2, y2 = det.bbox_xyxy
    cx = (x1 + x2) / 2 / max(w, 1)
    cy = (y1 + y2) / 2 / max(h, 1)

    if cy < 0.48 and cx < 0.55:
        return "top_left"
    if cy < 0.48 and cx >= 0.55:
        return "top_right"
    if cy >= 0.48 and cx < 0.33:
        return "bottom_left"
    if cy >= 0.48 and cx < 0.66:
        return "bottom_mid"
    return "bottom_right"


# ---------------------------------------------------------------------------
# Koreksi semantik berdasarkan posisi slot tray
# ---------------------------------------------------------------------------

def semantic_slot_correction(image: Image.Image, det: Detection, slot_id: str) -> Detection:
    cls = det.class_name

    # Aturan khusus tray MBG 5 slot agar label lebih stabil.
    if slot_id == "top_left":
        if _is_milk_like_crop(image, det.bbox_xyxy):
            cls = "susu"
    elif slot_id == "top_right":
        if cls in {"makanan_pokok", "susu"} and _is_fruit_like_crop(image, det.bbox_xyxy):
            cls = "buah"
    elif slot_id == "bottom_mid":
        if cls in {"buah", "susu"}:
            cls = "makanan_pokok"
    elif slot_id == "bottom_left":
        if cls in {"buah", "susu", "sayur"}:
            cls = "lauk"
    elif slot_id == "bottom_right":
        if cls in {"buah", "susu", "makanan_pokok"}:
            cls = "sayur"

    return Detection(
        class_id=det.class_id,
        class_name=cls,
        confidence=det.confidence,
        bbox_xyxy=det.bbox_xyxy,
        area_ratio=det.area_ratio,
    )


# ---------------------------------------------------------------------------
# Pipeline post-processing utama
# ---------------------------------------------------------------------------

def postprocess_upload_detections(
    image: Image.Image,
    detections: List[Detection],
    min_conf: float,
    use_slot_filter: bool,
    use_semantic_slot_rules: bool,
) -> List[Detection]:
    if not detections:
        return detections

    img_w, img_h = image.size
    border_margin_x = int(0.02 * img_w)
    border_margin_y = int(0.02 * img_h)

    filtered: List[Detection] = []
    for det in detections:
        x1, y1, x2, y2 = det.bbox_xyxy

        # Buang objek terlalu kecil atau confidence rendah.
        if det.confidence < min_conf:
            continue
        if det.area_ratio < 0.01:
            continue

        # Buang deteksi menempel tepi gambar yang sering jadi false positive.
        touching_border = (
            x1 <= border_margin_x
            or y1 <= border_margin_y
            or x2 >= (img_w - border_margin_x)
            or y2 >= (img_h - border_margin_y)
        )
        if touching_border and det.confidence < 0.75:
            continue

        cls = det.class_name
        if cls == "makanan_pokok":
            if _is_milk_like_crop(image, det.bbox_xyxy):
                cls = "susu"

        filtered.append(
            Detection(
                class_id=det.class_id,
                class_name=cls,
                confidence=det.confidence,
                bbox_xyxy=det.bbox_xyxy,
                area_ratio=det.area_ratio,
            )
        )

    # NMS ringan untuk menghapus box duplikat.
    filtered = sorted(filtered, key=lambda d: d.confidence, reverse=True)
    deduped: List[Detection] = []
    for det in filtered:
        if any(_bbox_iou(det.bbox_xyxy, kept.bbox_xyxy) > 0.55 for kept in deduped):
            continue
        deduped.append(det)

    if not use_slot_filter:
        return deduped

    # Maksimal 1 objek per slot tray agar tidak ngawur jadi 6+ objek.
    best_by_slot: Dict[str, Detection] = {}
    for det in deduped:
        sid = _slot_id(det, image.size)
        prev = best_by_slot.get(sid)
        if prev is None or det.confidence > prev.confidence:
            best_by_slot[sid] = det

    slot_result = list(best_by_slot.values())

    if use_semantic_slot_rules:
        corrected: List[Detection] = []
        for det in slot_result:
            sid = _slot_id(det, image.size)
            corrected.append(semantic_slot_correction(image, det, sid))
        return corrected

    return slot_result


def auto_correct_detections(
    detections: List[Detection], image: Image.Image, egg_target_class: str
) -> List[Detection]:
    """Koreksi umum: telur sering salah terbaca sebagai buah."""
    corrected: List[Detection] = []
    for det in detections:
        new_class = det.class_name

        if det.class_name == "buah" and _is_egg_like_crop(image, det.bbox_xyxy):
            new_class = egg_target_class

        corrected.append(
            Detection(
                class_id=det.class_id,
                class_name=new_class,
                confidence=det.confidence,
                bbox_xyxy=det.bbox_xyxy,
                area_ratio=det.area_ratio,
            )
        )
    return corrected
