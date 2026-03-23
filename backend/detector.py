from __future__ import annotations

import base64
import io
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

try:
    from ultralytics import YOLO  # type: ignore[import]
except Exception:
    YOLO = None

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_WEIGHTS_PATH = ROOT_DIR / "best perbaikan.pt"

VALID_FOOD_CLASSES = {"buah", "lauk", "makanan_pokok", "sayur", "susu"}

COLOR_MAP = {
    "buah": (255, 127, 14),
    "lauk": (214, 39, 40),
    "makanan_pokok": (31, 119, 180),
    "sayur": (44, 160, 44),
    "susu": (148, 103, 189),
}


@dataclass
class Detection:
    class_id: int
    class_name: str
    confidence: float
    bbox_xyxy: Tuple[int, int, int, int]
    area_ratio: float


# ---------------------------------------------------------------------------
# Heuristic helpers (migrated from app.py)
# ---------------------------------------------------------------------------


def _is_egg_like_crop(image: Image.Image, bbox: Tuple[int, int, int, int]) -> bool:
    x1, y1, x2, y2 = bbox
    w, h = max(x2 - x1, 1), max(y2 - y1, 1)
    aspect = w / h
    if not (0.8 <= aspect <= 1.8):
        return False
    crop = image.crop(bbox).convert("RGB")
    arr = np.array(crop)
    if arr.size == 0:
        return False
    r, g, b = arr.reshape(-1, 3).mean(axis=0)
    warm_brown = r > 115 and g > 85 and b < 120 and r >= g and (r - b) > 15
    pale_egg = r > 155 and g > 145 and b > 120 and abs(r - g) < 30
    return bool(warm_brown or pale_egg)


def _is_milk_like_crop(image: Image.Image, bbox: Tuple[int, int, int, int]) -> bool:
    x1, y1, x2, y2 = bbox
    w, h = max(x2 - x1, 1), max(y2 - y1, 1)
    aspect = w / h
    if not (1.0 <= aspect <= 3.2):
        return False
    crop = image.crop(bbox).convert("RGB")
    arr = np.array(crop)
    if arr.size == 0:
        return False
    r, g, b = arr.reshape(-1, 3).mean(axis=0)
    blue_dominant = b > r and b > g and b > 120
    bright_pack = (r + g + b) / 3 > 120
    white_pack = r > 155 and g > 155 and b > 155
    return bool((blue_dominant and bright_pack) or (white_pack and b > 130))


def _is_fruit_like_crop(image: Image.Image, bbox: Tuple[int, int, int, int]) -> bool:
    x1, y1, x2, y2 = bbox
    w, h = max(x2 - x1, 1), max(y2 - y1, 1)
    aspect = w / h
    if not (0.5 <= aspect <= 2.2):
        return False
    crop = image.crop(bbox).convert("RGB")
    arr = np.array(crop)
    if arr.size == 0:
        return False
    px = arr.reshape(-1, 3).astype(float)
    r, g, b = px[:, 0], px[:, 1], px[:, 2]
    score = (
        np.mean((r > 130) & (g > 70) & (g < 200) & (b < 130) & (r > g))
        + np.mean((r > 90) & (g > 50) & (b < 90) & (r > g) & (r > b + 15))
        + np.mean((r > 130) & (g > 120) & (b < 140) & (np.abs(r - g) < 60))
        + np.mean((g > r + 5) & (g > b + 5) & (g > 70))
        + np.mean((r > 120) & (r > g + 20) & (r > b + 20))
        + np.mean((r > 80) & (b > 60) & (r > g) & (b > g))
    )
    bonus = 0.05 if 0.7 <= aspect <= 1.5 else 0.0
    return bool((score + bonus) > 0.12)


def _bbox_iou(a: Tuple, b: Tuple) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    aa = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    ab = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    union = aa + ab - inter
    return inter / union if union > 0 else 0.0


def _slot_id(det: Detection, w: int, h: int) -> str:
    cx = (det.bbox_xyxy[0] + det.bbox_xyxy[2]) / 2 / max(w, 1)
    cy = (det.bbox_xyxy[1] + det.bbox_xyxy[3]) / 2 / max(h, 1)
    if cy < 0.48 and cx < 0.55:
        return "top_left"
    if cy < 0.48:
        return "top_right"
    if cx < 0.33:
        return "bottom_left"
    if cx < 0.66:
        return "bottom_mid"
    return "bottom_right"


def _semantic_slot_correction(
    image: Image.Image, det: Detection, slot: str
) -> Detection:
    cls = det.class_name
    if slot == "top_left" and cls != "susu":
        cls = "susu"
    elif slot == "top_right" and cls != "buah":
        if _is_fruit_like_crop(image, det.bbox_xyxy) or cls in {
            "makanan_pokok",
            "susu",
            "lauk",
        }:
            cls = "buah"
    elif slot == "bottom_mid" and cls in {"buah", "susu"}:
        cls = "makanan_pokok"
    elif slot == "bottom_left" and cls in {"buah", "susu", "sayur"}:
        cls = "lauk"
    elif slot == "bottom_right" and cls in {"buah", "susu", "makanan_pokok"}:
        cls = "sayur"
    return Detection(det.class_id, cls, det.confidence, det.bbox_xyxy, det.area_ratio)


def _rescue_missing_slots(image: Image.Image, dets: List[Detection]) -> List[Detection]:
    w, h = image.size
    occupied = {_slot_id(d, w, h) for d in dets}
    rescued = list(dets)
    if "top_left" not in occupied:
        bbox = (int(0.02 * w), int(0.02 * h), int(0.50 * w), int(0.45 * h))
        if _is_milk_like_crop(image, bbox):
            ar = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]) / max(w * h, 1)
            rescued.append(Detection(4, "susu", 0.75, bbox, ar))
    if "top_right" not in occupied:
        bbox = (int(0.55 * w), int(0.02 * h), int(0.98 * w), int(0.45 * h))
        if _is_fruit_like_crop(image, bbox):
            ar = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]) / max(w * h, 1)
            rescued.append(Detection(0, "buah", 0.70, bbox, ar))
    return rescued


# ---------------------------------------------------------------------------
# YOLO Inference
# ---------------------------------------------------------------------------


def run_inference(
    image: Image.Image,
    weight_path: Path,
    conf: float,
    class_names: List[str],
    high_recall: bool = True,
    rescue_conf: float = 0.12,
) -> List[Detection]:
    if YOLO is None:
        raise RuntimeError("ultralytics not installed")
    if not weight_path.exists():
        raise FileNotFoundError(f"Model not found: {weight_path}")

    model = YOLO(str(weight_path))
    results = model.predict(image, conf=conf, verbose=False, iou=0.45)
    if not results:
        return []

    w, h = image.size
    img_area = max(w * h, 1)

    def _extract(res) -> List[Detection]:
        out: List[Detection] = []
        if res.boxes is None:
            return out
        for box in res.boxes:
            xyxy = [int(v) for v in box.xyxy[0].tolist()]
            cid = int(box.cls.item())
            cf = float(box.conf.item())
            ar = max((xyxy[2] - xyxy[0]) * (xyxy[3] - xyxy[1]), 1) / img_area
            cn = class_names[cid] if 0 <= cid < len(class_names) else f"class_{cid}"
            out.append(Detection(cid, cn, cf, (xyxy[0], xyxy[1], xyxy[2], xyxy[3]), ar))
        return out

    dets = _extract(results[0])

    if high_recall:
        low = min(max(rescue_conf, 0.05), conf)
        r2 = model.predict(image, conf=low, verbose=False, iou=0.60, augment=True)
        if r2:
            for cand in _extract(r2[0]):
                if all(_bbox_iou(cand.bbox_xyxy, d.bbox_xyxy) < 0.45 for d in dets):
                    dets.append(cand)
    return dets


# ---------------------------------------------------------------------------
# Post-processing
# ---------------------------------------------------------------------------


def postprocess(
    image: Image.Image,
    detections: List[Detection],
    min_conf: float,
    tray_slot_filter: bool,
    semantic_slot: bool,
    auto_egg_fix: bool,
    egg_target: str,
) -> List[Detection]:
    if not detections:
        return detections

    w, h = image.size
    mx, my = int(0.02 * w), int(0.02 * h)

    filtered: List[Detection] = []
    for d in detections:
        if d.confidence < min_conf or d.area_ratio < 0.01:
            continue
        x1, y1, x2, y2 = d.bbox_xyxy
        border = x1 <= mx or y1 <= my or x2 >= w - mx or y2 >= h - my
        if border and d.confidence < 0.75:
            continue
        cls = d.class_name
        if cls == "makanan_pokok" and _is_milk_like_crop(image, d.bbox_xyxy):
            cls = "susu"
        filtered.append(
            Detection(d.class_id, cls, d.confidence, d.bbox_xyxy, d.area_ratio)
        )

    # NMS
    filtered.sort(key=lambda d: d.confidence, reverse=True)
    deduped: List[Detection] = []
    for d in filtered:
        if not any(_bbox_iou(d.bbox_xyxy, k.bbox_xyxy) > 0.55 for k in deduped):
            deduped.append(d)

    # Egg fix
    if auto_egg_fix:
        corrected = []
        for d in deduped:
            cn = d.class_name
            if cn == "buah" and _is_egg_like_crop(image, d.bbox_xyxy):
                cn = egg_target
            corrected.append(
                Detection(d.class_id, cn, d.confidence, d.bbox_xyxy, d.area_ratio)
            )
        deduped = corrected

    if not tray_slot_filter:
        return deduped

    # Slot filter
    best: Dict[str, Detection] = {}
    for d in deduped:
        sid = _slot_id(d, w, h)
        if sid not in best or d.confidence > best[sid].confidence:
            best[sid] = d
    result = list(best.values())

    if semantic_slot:
        result = [
            _semantic_slot_correction(image, d, _slot_id(d, w, h)) for d in result
        ]

    result = _rescue_missing_slots(image, result)
    return result


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------


def draw_detections(image: Image.Image, detections: List[Detection]) -> Image.Image:
    canvas = image.copy().convert("RGB")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    for d in detections:
        x1, y1, x2, y2 = d.bbox_xyxy
        color = COLOR_MAP.get(d.class_name, (255, 255, 0))
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
        label = f"{d.class_name} ({d.confidence:.2f})"
        tx, ty, tx2, ty2 = draw.textbbox((x1, y1), label, font=font)
        draw.rectangle([tx, ty, tx2 + 4, ty2 + 2], fill=color)
        draw.text((x1 + 2, y1), label, fill=(0, 0, 0), font=font)
    return canvas


def image_to_b64(image: Image.Image, max_size: int = 1024) -> str:
    img = image.copy()
    img.thumbnail((max_size, max_size))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode()
