"""Wrapper inferensi YOLO menggunakan ultralytics."""

from __future__ import annotations

from pathlib import Path
from typing import List

from PIL import Image

from src.models import Detection
from src.postprocessing import _bbox_iou

try:
    from ultralytics import YOLO  # type: ignore[import]
except Exception:
    YOLO = None


def run_yolo_inference(
    image: Image.Image, weight_path: Path, conf: float, class_names: List[str]
) -> List[Detection]:
    return run_yolo_inference_with_options(
        image=image,
        weight_path=weight_path,
        conf=conf,
        class_names=class_names,
        high_recall_mode=False,
        rescue_conf=0.12,
    )


def run_yolo_inference_with_options(
    image: Image.Image,
    weight_path: Path,
    conf: float,
    class_names: List[str],
    high_recall_mode: bool,
    rescue_conf: float,
) -> List[Detection]:
    if YOLO is None:
        raise RuntimeError(
            "Paket ultralytics belum terpasang. Jalankan: pip install ultralytics"
        )
    if not weight_path.exists():
        raise FileNotFoundError(f"File model tidak ditemukan: {weight_path}")

    model = YOLO(str(weight_path))
    results = model.predict(image, conf=conf, verbose=False, iou=0.45)

    if not results:
        return []

    def _extract_from_result(res_obj) -> List[Detection]:
        boxes = res_obj.boxes
        width, height = image.size
        img_area = max(width * height, 1)
        extracted: List[Detection] = []
        if boxes is None:
            return extracted

        for box in boxes:
            xyxy = box.xyxy[0].tolist()
            x1, y1, x2, y2 = [int(v) for v in xyxy]

            class_id = int(box.cls.item())
            conf_score = float(box.conf.item())
            area_ratio = max((x2 - x1) * (y2 - y1), 1) / img_area

            class_name = (
                class_names[class_id]
                if 0 <= class_id < len(class_names)
                else f"class_{class_id}"
            )
            extracted.append(
                Detection(
                    class_id=class_id,
                    class_name=class_name,
                    confidence=conf_score,
                    bbox_xyxy=(x1, y1, x2, y2),
                    area_ratio=area_ratio,
                )
            )
        return extracted

    detections: List[Detection] = _extract_from_result(results[0])

    if high_recall_mode:
        low_conf = min(max(rescue_conf, 0.05), conf)
        rescue_results = model.predict(
            image, conf=low_conf, verbose=False, iou=0.60, augment=True
        )
        if rescue_results:
            rescue_dets = _extract_from_result(rescue_results[0])
            merged = list(detections)
            for cand in rescue_dets:
                if all(
                    _bbox_iou(cand.bbox_xyxy, cur.bbox_xyxy) < 0.45 for cur in merged
                ):
                    merged.append(cand)
            detections = merged

    return detections
