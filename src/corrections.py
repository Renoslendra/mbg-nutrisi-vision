"""Active learning: menyimpan koreksi label ke CSV."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import List, Tuple

import pandas as pd

from src.config import CORRECTIONS_CSV_PATH
from src.models import Detection


def append_corrections_to_csv(
    source_label: str,
    image_size: Tuple[int, int],
    detections: List[Detection],
) -> Path:
    CORRECTIONS_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    file_exists = CORRECTIONS_CSV_PATH.exists()

    rows = []
    now_iso = datetime.now().isoformat(timespec="seconds")
    img_w, img_h = image_size

    for idx, det in enumerate(detections):
        x1, y1, x2, y2 = det.bbox_xyxy
        rows.append(
            {
                "timestamp": now_iso,
                "source_label": source_label,
                "object_index": idx,
                "class_name": det.class_name,
                "confidence": round(det.confidence, 6),
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "image_width": img_w,
                "image_height": img_h,
            }
        )

    df = pd.DataFrame(rows)
    df.to_csv(CORRECTIONS_CSV_PATH, mode="a", header=not file_exists, index=False)
    return CORRECTIONS_CSV_PATH
