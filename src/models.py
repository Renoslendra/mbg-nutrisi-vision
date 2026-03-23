"""Data model Detection dan fungsi serialisasi."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple


@dataclass
class Detection:
    class_id: int
    class_name: str
    confidence: float
    bbox_xyxy: Tuple[int, int, int, int]
    area_ratio: float
    # Kontur polygon dari GrabCut segmentation [[x,y], ...].
    # None jika segmentasi belum dijalankan.
    mask_polygon: Optional[List[List[int]]] = field(default=None, repr=False)


def detection_to_dict(det: Detection) -> dict:
    """Konversi Detection ke dict agar bisa disimpan di session_state."""
    return {
        "class_id": det.class_id,
        "class_name": det.class_name,
        "confidence": det.confidence,
        "bbox_xyxy": list(det.bbox_xyxy),
        "area_ratio": det.area_ratio,
        "mask_polygon": det.mask_polygon,
    }


def detection_from_dict(payload: dict) -> Detection:
    """Rekonstruksi Detection dari dict."""
    return Detection(
        class_id=int(payload["class_id"]),
        class_name=str(payload["class_name"]),
        confidence=float(payload["confidence"]),
        bbox_xyxy=(
            int(payload["bbox_xyxy"][0]),
            int(payload["bbox_xyxy"][1]),
            int(payload["bbox_xyxy"][2]),
            int(payload["bbox_xyxy"][3]),
        ),
        area_ratio=float(payload["area_ratio"]),
        mask_polygon=payload.get("mask_polygon"),
    )
