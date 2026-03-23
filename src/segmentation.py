"""Segmentasi instance menggunakan GrabCut (OpenCV).

Tahap ini memperhalus area deteksi dari bounding box menjadi
pixel-level mask, sehingga estimasi berat porsi lebih akurat.

Pipeline:
    YOLO bbox  →  GrabCut  →  binary mask  →  area_ratio (mask-based)
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from src.models import Detection

# ---------------------------------------------------------------------------
# Konstanta GrabCut
# ---------------------------------------------------------------------------
_GRABCUT_ITER = 5  # Jumlah iterasi GrabCut (5 sudah cukup stabil)
_MARGIN_RATIO = 0.08  # Margin dalam bbox sebagai "definite background"


# ---------------------------------------------------------------------------
# Fungsi inti GrabCut
# ---------------------------------------------------------------------------


def grabcut_segment(
    image: Image.Image,
    bbox_xyxy: Tuple[int, int, int, int],
) -> Optional[np.ndarray]:
    """Hasilkan binary mask objek dalam bbox menggunakan GrabCut.

    Args:
        image: Gambar input (PIL RGB).
        bbox_xyxy: Koordinat bounding box (x1, y1, x2, y2).

    Returns:
        Binary mask (uint8, 0/1) dengan ukuran sama seperti ``image``,
        atau ``None`` jika bbox terlalu kecil untuk diproses.
    """
    img_w, img_h = image.size
    x1, y1, x2, y2 = bbox_xyxy

    # Clamp ke batas gambar
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(img_w - 1, x2), min(img_h - 1, y2)

    bw, bh = x2 - x1, y2 - y1
    if bw < 8 or bh < 8:
        return None  # Terlalu kecil untuk GrabCut

    # Konversi PIL → BGR (OpenCV)
    img_bgr = cv2.cvtColor(np.array(image.convert("RGB")), cv2.COLOR_RGB2BGR)

    # GrabCut membutuhkan rect dalam format (x, y, w, h)
    rect = (x1, y1, bw, bh)
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    mask_gc = np.zeros((img_h, img_w), np.uint8)

    try:
        cv2.grabCut(
            img_bgr,
            mask_gc,
            rect,
            bgd_model,
            fgd_model,
            _GRABCUT_ITER,
            cv2.GC_INIT_WITH_RECT,
        )
    except cv2.error:
        return None  # GrabCut gagal pada beberapa edge case

    # Piksel yang probable/definite foreground → 1, lainnya → 0
    binary_mask = np.where(
        (mask_gc == cv2.GC_FGD) | (mask_gc == cv2.GC_PR_FGD), 1, 0
    ).astype(np.uint8)

    return binary_mask


def mask_area_ratio(binary_mask: np.ndarray, total_pixels: int) -> float:
    """Hitung rasio area mask terhadap total piksel gambar."""
    if total_pixels <= 0:
        return 0.0
    return float(binary_mask.sum()) / total_pixels


def mask_to_polygon(binary_mask: np.ndarray) -> Optional[List[List[int]]]:
    """Ekstrak kontur terbesar dari binary mask sebagai list [[x, y], ...].

    Digunakan untuk visualisasi overlay.
    """
    contours, _ = cv2.findContours(
        binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return None

    # Ambil kontur terbesar (area maksimum)
    largest = max(contours, key=cv2.contourArea)

    # Sederhanakan polygon agar tidak terlalu banyak titik
    epsilon = 0.01 * cv2.arcLength(largest, True)
    approx = cv2.approxPolyDP(largest, epsilon, True)

    return approx.reshape(-1, 2).astype(int).tolist()


# ---------------------------------------------------------------------------
# Pipeline: perhalus semua deteksi dengan GrabCut
# ---------------------------------------------------------------------------


def refine_detections_with_masks(
    image: Image.Image,
    detections: List[Detection],
) -> List[Detection]:
    """Jalankan GrabCut pada setiap Detection dan update area_ratio + mask_polygon.

    Args:
        image: Gambar sumber (PIL RGB).
        detections: Daftar Detection dari YOLO.

    Returns:
        Daftar Detection baru dengan ``area_ratio`` dari mask (lebih akurat)
        dan ``mask_polygon`` terisi untuk visualisasi.
    """
    img_w, img_h = image.size
    total_pixels = max(img_w * img_h, 1)
    refined: List[Detection] = []

    for det in detections:
        mask = grabcut_segment(image, det.bbox_xyxy)

        if mask is None or mask.sum() == 0:
            # GrabCut gagal → pertahankan area_ratio bbox asli
            refined.append(det)
            continue

        seg_ratio = mask_area_ratio(mask, total_pixels)
        polygon = mask_to_polygon(mask)

        refined.append(
            Detection(
                class_id=det.class_id,
                class_name=det.class_name,
                confidence=det.confidence,
                bbox_xyxy=det.bbox_xyxy,
                area_ratio=seg_ratio,  # Lebih akurat dari bbox area
                mask_polygon=polygon,  # Untuk overlay visualisasi
            )
        )

    return refined
