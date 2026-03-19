from __future__ import annotations

import base64
import io
from typing import List

import requests
from PIL import Image

from .detector import Detection, VALID_FOOD_CLASSES

OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_LLM_MODEL = "google/gemini-2.0-flash-001"


def _img_b64(image: Image.Image, max_size: int = 512) -> str:
    img = image.copy()
    img.thumbnail((max_size, max_size))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=80)
    return base64.b64encode(buf.getvalue()).decode()


def classify_crop(crop: Image.Image, api_key: str, model: str = DEFAULT_LLM_MODEL) -> str:
    b64 = _img_b64(crop, 384)
    prompt = (
        "Kamu adalah sistem klasifikasi makanan Indonesia untuk program Makan Bergizi Gratis (MBG).\n\n"
        "Lihat gambar makanan ini dan tentukan SATU kategori yang paling tepat.\n\n"
        "KATEGORI (pilih SATU):\n"
        "- buah → buah-buahan segar: jeruk, pisang, apel, melon, semangka, pepaya, mangga, anggur\n"
        "- lauk → protein hewani/nabati: ayam goreng, ikan, telur, tempe, tahu, daging, nugget, sosis\n"
        "- makanan_pokok → karbohidrat utama: nasi putih, nasi goreng, mie, roti, kentang, bubur, lontong\n"
        "- sayur → sayuran masakan: kangkung, bayam, sop sayur, capcay, tumis buncis, wortel\n"
        "- susu → minuman susu kemasan: susu kotak UHT, susu botol\n\n"
        "Jawab HANYA dengan satu kata kategori."
    )
    try:
        resp = requests.post(
            OPENROUTER_API_URL,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": model,
                "messages": [{"role": "user", "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                ]}],
                "max_tokens": 20,
                "temperature": 0.0,
            },
            timeout=30,
        )
        resp.raise_for_status()
        raw = resp.json()["choices"][0]["message"]["content"].strip().lower()
        for word in raw.replace("_", " ").replace("-", " ").split():
            if word in VALID_FOOD_CLASSES:
                return word
        if "makanan" in raw and "pokok" in raw:
            return "makanan_pokok"
        return ""
    except Exception:
        return ""


def reclassify_all(
    image: Image.Image, detections: List[Detection], api_key: str, model: str = DEFAULT_LLM_MODEL
) -> List[Detection]:
    if not api_key or not detections:
        return detections
    result: List[Detection] = []
    names = list(VALID_FOOD_CLASSES)
    for d in detections:
        x1, y1, x2, y2 = d.bbox_xyxy
        w, h = image.size
        mx, my = int((x2 - x1) * 0.15), int((y2 - y1) * 0.15)
        crop = image.crop((max(0, x1 - mx), max(0, y1 - my), min(w, x2 + mx), min(h, y2 + my)))
        llm_cls = classify_crop(crop, api_key, model)
        nc = llm_cls if llm_cls else d.class_name
        cid = names.index(nc) if nc in names else d.class_id
        result.append(Detection(cid, nc, d.confidence, d.bbox_xyxy, d.area_ratio))
    return result


def verify_detections(
    image: Image.Image, detections: List[Detection], api_key: str, model: str = DEFAULT_LLM_MODEL
) -> List[Detection]:
    if not api_key or not detections:
        return detections
    verified: List[Detection] = []
    for d in detections:
        x1, y1, x2, y2 = d.bbox_xyxy
        w, h = image.size
        mx, my = int((x2 - x1) * 0.1), int((y2 - y1) * 0.1)
        crop = image.crop((max(0, x1 - mx), max(0, y1 - my), min(w, x2 + mx), min(h, y2 + my)))
        nc = classify_crop(crop, api_key, model) or d.class_name
        verified.append(Detection(d.class_id, nc, d.confidence, d.bbox_xyxy, d.area_ratio))
    return verified


def full_image_analysis(
    image: Image.Image, api_key: str, model: str = DEFAULT_LLM_MODEL
) -> List[Detection]:
    b64 = _img_b64(image, 768)
    w, h = image.size
    prompt = (
        "Kamu adalah sistem analisis makanan Indonesia.\n"
        "Lihat gambar piring/tray makanan ini.\n"
        "Identifikasi SEMUA komponen makanan yang terlihat.\n"
        "Kategori: buah, lauk, makanan_pokok, sayur, susu.\n\n"
        "Jawab HANYA dengan daftar kategori, satu per baris."
    )
    try:
        resp = requests.post(
            OPENROUTER_API_URL,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": model,
                "messages": [{"role": "user", "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                ]}],
                "max_tokens": 100,
                "temperature": 0.0,
            },
            timeout=30,
        )
        resp.raise_for_status()
        raw = resp.json()["choices"][0]["message"]["content"].strip().lower()
    except Exception:
        return []

    found: List[str] = []
    for line in raw.splitlines():
        line = line.strip().strip("-•● ")
        if line in VALID_FOOD_CLASSES:
            found.append(line)
        elif "makanan" in line and "pokok" in line:
            found.append("makanan_pokok")
    if not found:
        return []

    names = list(VALID_FOOD_CLASSES)
    dets: List[Detection] = []
    n = len(found)
    for i, cls in enumerate(found):
        col, row = i % 3, i // 3
        cols, rows = min(n, 3), (n + 2) // 3
        bx1 = int(col / cols * w)
        by1 = int(row / rows * h)
        bx2 = int((col + 1) / cols * w)
        by2 = int((row + 1) / rows * h)
        ar = (bx2 - bx1) * (by2 - by1) / max(w * h, 1)
        cid = names.index(cls) if cls in names else 0
        dets.append(Detection(cid, cls, 0.90, (bx1, by1, bx2, by2), ar))
    return dets
