"""Fungsi heuristik berbasis warna/bentuk crop untuk koreksi kelas deteksi."""

from __future__ import annotations

from typing import Tuple

import numpy as np
from PIL import Image


def _is_egg_like_crop(image: Image.Image, bbox_xyxy: Tuple[int, int, int, int]) -> bool:
    x1, y1, x2, y2 = bbox_xyxy
    w = max(x2 - x1, 1)
    h = max(y2 - y1, 1)
    aspect = w / h

    # Telur biasanya oval (rasio tidak terlalu ekstrem) dan area tidak terlalu besar.
    if not (0.8 <= aspect <= 1.8):
        return False

    crop = image.crop((x1, y1, x2, y2)).convert("RGB")
    arr = np.array(crop)
    if arr.size == 0:
        return False

    # Ambil mean warna untuk mendeteksi warna coklat telur rebus/ceplok.
    r, g, b = arr.reshape(-1, 3).mean(axis=0)

    warm_brown = r > 115 and g > 85 and b < 120 and r >= g and (r - b) > 15
    pale_egg = r > 155 and g > 145 and b > 120 and abs(r - g) < 30
    return bool(warm_brown or pale_egg)


def _is_milk_like_crop(image: Image.Image, bbox_xyxy: Tuple[int, int, int, int]) -> bool:
    x1, y1, x2, y2 = bbox_xyxy
    w = max(x2 - x1, 1)
    h = max(y2 - y1, 1)
    aspect = w / h

    # Kemasan susu umumnya berbentuk kotak/persegi panjang.
    if not (1.0 <= aspect <= 3.2):
        return False

    crop = image.crop((x1, y1, x2, y2)).convert("RGB")
    arr = np.array(crop)
    if arr.size == 0:
        return False

    mean_rgb = arr.reshape(-1, 3).mean(axis=0)
    r, g, b = mean_rgb

    # Kombinasi putih + biru dominan untuk kemasan susu UHT.
    blue_dominant = b > r and b > g and b > 120
    bright_pack = (r + g + b) / 3 > 120
    # Beberapa kemasan didominasi putih sehingga biru tidak terlalu dominan.
    white_pack = r > 155 and g > 155 and b > 155
    return bool((blue_dominant and bright_pack) or (white_pack and b > 130))


def _is_fruit_like_crop(image: Image.Image, bbox_xyxy: Tuple[int, int, int, int]) -> bool:
    x1, y1, x2, y2 = bbox_xyxy
    w = max(x2 - x1, 1)
    h = max(y2 - y1, 1)
    aspect = w / h

    # Buah di tray biasanya cenderung compact/oval.
    if not (0.7 <= aspect <= 1.9):
        return False

    crop = image.crop((x1, y1, x2, y2)).convert("RGB")
    arr = np.array(crop)
    if arr.size == 0:
        return False

    pixels = arr.reshape(-1, 3)
    r = pixels[:, 0]
    g = pixels[:, 1]
    b = pixels[:, 2]

    # Oranye/kuning/hijau umum pada buah MBG (jeruk/pisang/dll).
    orange_ratio = np.mean((r > 130) & (g > 80) & (g < 190) & (b < 120) & (r > g))
    yellow_ratio = np.mean((r > 140) & (g > 130) & (b < 140))
    green_ratio = np.mean((g > r + 10) & (g > b + 10) & (g > 90))

    return bool((orange_ratio + yellow_ratio + green_ratio) > 0.20)
