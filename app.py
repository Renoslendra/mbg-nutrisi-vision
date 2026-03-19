<<<<<<< HEAD
from __future__ import annotations

import base64
from dataclasses import dataclass
from datetime import datetime
import hashlib
import io
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import requests

import numpy as np
import pandas as pd
import streamlit as st
import yaml
from PIL import Image, ImageDraw, ImageFont

try:
    from ultralytics import YOLO
except Exception:
    YOLO = None


ROOT_DIR = Path(__file__).resolve().parent
DATA_YAML_PATH = ROOT_DIR / "data.yaml"
DEFAULT_WEIGHTS_PATH = ROOT_DIR / "best perbaikan.pt"
CORRECTIONS_CSV_PATH = ROOT_DIR / "corrections" / "manual_corrections.csv"

OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_LLM_MODEL = "google/gemini-2.0-flash-001"
VALID_FOOD_CLASSES = {"buah", "lauk", "makanan_pokok", "sayur", "susu"}

NUTRITION_PER_100G = {
    "buah": {"kalori_kcal": 60.0, "protein_g": 0.8, "karbohidrat_g": 15.0, "lemak_g": 0.2, "serat_g": 2.0},
    "lauk": {"kalori_kcal": 220.0, "protein_g": 18.0, "karbohidrat_g": 5.0, "lemak_g": 14.0, "serat_g": 0.0},
    "susu": {"kalori_kcal": 61.0, "protein_g": 3.2, "karbohidrat_g": 4.8, "lemak_g": 3.3, "serat_g": 0.0},
    "makanan_pokok": {
        "kalori_kcal": 175.0,
        "protein_g": 3.5,
        "karbohidrat_g": 38.0,
        "lemak_g": 0.3,
        "serat_g": 0.5,
    },
    "sayur": {"kalori_kcal": 35.0, "protein_g": 2.0, "karbohidrat_g": 6.0, "lemak_g": 0.3, "serat_g": 2.5},
}

# Bobot default per 1 komponen makanan pada porsi MBG (gram).
BASE_GRAMS = {
    "buah": 80.0,
    "lauk": 90.0,
    "susu": 200.0,
    "makanan_pokok": 150.0,
    "sayur": 70.0,
}

# Rasio area bbox terhadap gambar sebagai acuan porsi normal.
BASE_AREA_RATIO = {
    "buah": 0.10,
    "lauk": 0.12,
    "susu": 0.10,
    "makanan_pokok": 0.20,
    "sayur": 0.12,
}


@dataclass
class Detection:
    class_id: int
    class_name: str
    confidence: float
    bbox_xyxy: Tuple[int, int, int, int]
    area_ratio: float


def detection_to_dict(det: Detection) -> dict:
    return {
        "class_id": det.class_id,
        "class_name": det.class_name,
        "confidence": det.confidence,
        "bbox_xyxy": list(det.bbox_xyxy),
        "area_ratio": det.area_ratio,
    }


def detection_from_dict(payload: dict) -> Detection:
    return Detection(
        class_id=int(payload["class_id"]),
        class_name=str(payload["class_name"]),
        confidence=float(payload["confidence"]),
        bbox_xyxy=tuple(int(v) for v in payload["bbox_xyxy"]),
        area_ratio=float(payload["area_ratio"]),
    )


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

    warm_brown = (r > 115 and g > 85 and b < 120 and r >= g and (r - b) > 15)
    pale_egg = (r > 155 and g > 145 and b > 120 and abs(r - g) < 30)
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
    if not (0.5 <= aspect <= 2.2):
        return False

    crop = image.crop((x1, y1, x2, y2)).convert("RGB")
    arr = np.array(crop)
    if arr.size == 0:
        return False

    pixels = arr.reshape(-1, 3).astype(float)
    r = pixels[:, 0]
    g = pixels[:, 1]
    b = pixels[:, 2]

    # Oranye terang (jeruk segar).
    orange_ratio = np.mean((r > 130) & (g > 70) & (g < 200) & (b < 130) & (r > g))
    # Oranye gelap/coklat (jeruk di foto low-light/redup).
    dark_orange_ratio = np.mean((r > 90) & (g > 50) & (b < 90) & (r > g) & (r > b + 15))
    # Kuning (pisang, melon kuning).
    yellow_ratio = np.mean((r > 130) & (g > 120) & (b < 140) & (abs(r - g) < 60))
    # Hijau (apel hijau, melon hijau, dll).
    green_ratio = np.mean((g > r + 5) & (g > b + 5) & (g > 70))
    # Merah (apel merah, semangka, stroberi).
    red_ratio = np.mean((r > 120) & (r > g + 20) & (r > b + 20))
    # Ungu/pink muda (buah naga, anggur).
    purple_ratio = np.mean((r > 80) & (b > 60) & (r > g) & (b > g))

    fruit_score = orange_ratio + dark_orange_ratio + yellow_ratio + green_ratio + red_ratio + purple_ratio

    # Cek roundness — buah cenderung bulat/oval.
    roundness_bonus = 0.0
    if 0.7 <= aspect <= 1.5:
        roundness_bonus = 0.05  # bonus kecil untuk bentuk yang compact

    return bool((fruit_score + roundness_bonus) > 0.12)


def semantic_slot_correction(image: Image.Image, det: Detection, slot_id: str) -> Detection:
    cls = det.class_name

    # Aturan khusus tray MBG 5 slot — lebih agresif agar label stabil.
    if slot_id == "top_left":
        # Slot kiri atas SELALU susu di tray MBG.
        # Jika model deteksi apapun di sini yang bukan susu, koreksi.
        if cls != "susu":
            if _is_milk_like_crop(image, det.bbox_xyxy):
                cls = "susu"
            elif cls in {"makanan_pokok", "buah", "sayur"}:
                # Bahkan tanpa color check, di tray MBG top_left = susu.
                cls = "susu"
    elif slot_id == "top_right":
        # Slot kanan atas SELALU buah di tray MBG.
        # Agresif: jika bukan buah, koreksi tanpa butuh color check.
        if cls != "buah":
            if _is_fruit_like_crop(image, det.bbox_xyxy):
                cls = "buah"
            elif cls in {"makanan_pokok", "susu", "lauk"}:
                # Di tray MBG, top_right selalu buah — override langsung.
                cls = "buah"
    elif slot_id == "bottom_mid":
        # Tengah bawah hampir selalu makanan pokok (nasi/karbo).
        if cls in {"buah", "susu"}:
            cls = "makanan_pokok"
    elif slot_id == "bottom_left":
        # Kiri bawah umumnya lauk.
        if cls in {"buah", "susu", "sayur"}:
            cls = "lauk"
    elif slot_id == "bottom_right":
        # Kanan bawah umumnya sayur.
        if cls in {"buah", "susu", "makanan_pokok"}:
            cls = "sayur"

    return Detection(
        class_id=det.class_id,
        class_name=cls,
        confidence=det.confidence,
        bbox_xyxy=det.bbox_xyxy,
        area_ratio=det.area_ratio,
    )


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
    w, h = image_size
    x1, y1, x2, y2 = det.bbox_xyxy
    cx = (x1 + x2) / 2 / max(w, 1)
    cy = (y1 + y2) / 2 / max(h, 1)

    # Template tray MBG 5 slot.
    if cy < 0.48 and cx < 0.55:
        return "top_left"
    if cy < 0.48 and cx >= 0.55:
        return "top_right"
    if cy >= 0.48 and cx < 0.33:
        return "bottom_left"
    if cy >= 0.48 and cx < 0.66:
        return "bottom_mid"
    return "bottom_right"


def _rescue_missing_slots(image: Image.Image, detections: List[Detection]) -> List[Detection]:
    """Rescue: jika ada slot tray yang kosong, tambahkan deteksi sintetis."""
    w, h = image.size
    occupied_slots = set()
    for det in detections:
        sid = _slot_id(det, image.size)
        occupied_slots.add(sid)

    rescued = list(detections)

    # --- Rescue top_left (susu) ---
    if "top_left" not in occupied_slots:
        # Estimasi area top_left: x 0-55%, y 0-48%
        tl_x1 = int(0.02 * w)
        tl_y1 = int(0.02 * h)
        tl_x2 = int(0.50 * w)
        tl_y2 = int(0.45 * h)
        area_ratio = (tl_x2 - tl_x1) * (tl_y2 - tl_y1) / max(w * h, 1)

        # Cek apakah ada indikasi susu di area ini.
        if _is_milk_like_crop(image, (tl_x1, tl_y1, tl_x2, tl_y2)):
            rescued.append(Detection(
                class_id=4,  # susu (synthetic)
                class_name="susu",
                confidence=0.75,
                bbox_xyxy=(tl_x1, tl_y1, tl_x2, tl_y2),
                area_ratio=area_ratio,
            ))

    # --- Rescue top_right (buah) ---
    if "top_right" not in occupied_slots:
        tr_x1 = int(0.55 * w)
        tr_y1 = int(0.02 * h)
        tr_x2 = int(0.98 * w)
        tr_y2 = int(0.45 * h)
        area_ratio = (tr_x2 - tr_x1) * (tr_y2 - tr_y1) / max(w * h, 1)

        if _is_fruit_like_crop(image, (tr_x1, tr_y1, tr_x2, tr_y2)):
            rescued.append(Detection(
                class_id=0,  # buah (synthetic)
                class_name="buah",
                confidence=0.70,
                bbox_xyxy=(tr_x1, tr_y1, tr_x2, tr_y2),
                area_ratio=area_ratio,
            ))

    return rescued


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
        box_area_ratio = det.area_ratio

        # Buang objek terlalu kecil atau confidence rendah.
        if det.confidence < min_conf:
            continue
        if box_area_ratio < 0.01:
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
        slot_result = corrected

    # Rescue: tambahkan deteksi susu sintetis jika top_left kosong.
    slot_result = _rescue_missing_slots(image, slot_result)

    return slot_result


def auto_correct_detections(detections: List[Detection], image: Image.Image, egg_target_class: str) -> List[Detection]:
    corrected: List[Detection] = []
    for det in detections:
        new_class = det.class_name

        # Koreksi umum: telur sering salah terbaca sebagai buah.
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


# ---------------------------------------------------------------------------
# LLM Vision Verification
# ---------------------------------------------------------------------------

def _image_to_base64(image: Image.Image, max_size: int = 512) -> str:
    """Resize dan encode gambar ke base64 JPEG untuk dikirim ke LLM."""
    img = image.copy()
    img.thumbnail((max_size, max_size))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=80)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def classify_crop_with_llm(
    crop: Image.Image,
    api_key: str,
    model: str = DEFAULT_LLM_MODEL,
) -> str:
    """Klasifikasi satu crop gambar menggunakan LLM Vision sebagai classifier utama."""
    img_b64 = _image_to_base64(crop, max_size=384)

    prompt = (
        "Kamu adalah sistem klasifikasi makanan Indonesia untuk program Makan Bergizi Gratis (MBG).\n\n"
        "Lihat gambar makanan ini dan tentukan SATU kategori yang paling tepat.\n\n"
        "KATEGORI (pilih SATU):\n"
        "- buah → buah-buahan segar: jeruk, pisang, apel, melon, semangka, pepaya, mangga, anggur\n"
        "- lauk → protein hewani/nabati: ayam goreng, ikan, telur (rebus/dadar/ceplok), tempe, tahu, daging, nugget, sosis\n"
        "- makanan_pokok → karbohidrat utama: nasi putih, nasi goreng, mie, roti, kentang, bubur, lontong\n"
        "- sayur → sayuran dalam bentuk masakan: kangkung, bayam, sop sayur, capcay, tumis buncis, wortel, jagung rebus dalam sayur\n"
        "- susu → minuman susu dalam kemasan: susu kotak UHT, susu botol, kemasan susu\n\n"
        "PERHATIKAN dengan teliti:\n"
        "- Buah SELALU dalam bentuk utuh/potong SEGAR (bukan dimasak)\n"
        "- Sayur SELALU dalam bentuk masakan/tumisan/sup (bukan mentah)\n"
        "- Nasi putih itu makanan_pokok, BUKAN sayur atau lauk\n"
        "- Telur (apapun bentuknya) itu lauk, BUKAN buah\n"
        "- Pisang/jeruk/apel itu buah, BUKAN makanan_pokok\n"
        "- Kemasan kotak berwarna/berlabel itu kemungkinan besar susu\n\n"
        "Jawab HANYA dengan satu kata kategori. Tidak perlu penjelasan."
    )

    try:
        resp = requests.post(
            OPENROUTER_API_URL,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": model,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"},
                            },
                        ],
                    }
                ],
                "max_tokens": 20,
                "temperature": 0.0,
            },
            timeout=30,
        )
        resp.raise_for_status()
        raw = resp.json()["choices"][0]["message"]["content"].strip().lower()
        # Bersihkan jawaban LLM — ambil kata pertama yang cocok
        for word in raw.replace("_", " ").replace("-", " ").split():
            if word in VALID_FOOD_CLASSES:
                return word
        # Cek partial match (misal "makanan_pokok" bisa jadi "makanan pokok")
        if "makanan" in raw and "pokok" in raw:
            return "makanan_pokok"
        return ""  # gagal classify
    except Exception:
        return ""  # gagal classify


def reclassify_all_with_llm(
    image: Image.Image,
    detections: List[Detection],
    api_key: str,
    model: str = DEFAULT_LLM_MODEL,
) -> List[Detection]:
    """Klasifikasi ulang SEMUA deteksi YOLO menggunakan LLM sebagai classifier utama.
    
    YOLO hanya dipakai untuk bounding box (lokalisasi).
    LLM Vision yang menentukan kelas setiap objek.
    """
    if not api_key or not detections:
        return detections

    reclassified: List[Detection] = []
    for det in detections:
        x1, y1, x2, y2 = det.bbox_xyxy
        w, h = image.size
        # Tambah margin 15% supaya crop lebih kontekstual
        margin_x = int((x2 - x1) * 0.15)
        margin_y = int((y2 - y1) * 0.15)
        crop_box = (
            max(0, x1 - margin_x),
            max(0, y1 - margin_y),
            min(w, x2 + margin_x),
            min(h, y2 + margin_y),
        )
        crop = image.crop(crop_box)
        llm_class = classify_crop_with_llm(crop, api_key, model)

        # Jika LLM berhasil classify, gunakan label LLM. Kalau gagal, fallback ke YOLO.
        new_class = llm_class if llm_class else det.class_name
        class_id = list(VALID_FOOD_CLASSES).index(new_class) if new_class in VALID_FOOD_CLASSES else det.class_id

        reclassified.append(
            Detection(
                class_id=class_id,
                class_name=new_class,
                confidence=det.confidence,
                bbox_xyxy=det.bbox_xyxy,
                area_ratio=det.area_ratio,
            )
        )
    return reclassified


def verify_detections_with_llm(
    image: Image.Image,
    detections: List[Detection],
    api_key: str,
    model: str = DEFAULT_LLM_MODEL,
) -> List[Detection]:
    """Verifikasi semua deteksi YOLO dengan LLM Vision (mode lama/ringan)."""
    if not api_key or not detections:
        return detections

    verified: List[Detection] = []
    for det in detections:
        x1, y1, x2, y2 = det.bbox_xyxy
        w, h = image.size
        margin_x = int((x2 - x1) * 0.1)
        margin_y = int((y2 - y1) * 0.1)
        crop_box = (
            max(0, x1 - margin_x),
            max(0, y1 - margin_y),
            min(w, x2 + margin_x),
            min(h, y2 + margin_y),
        )
        crop = image.crop(crop_box)
        new_class = classify_crop_with_llm(crop, api_key, model)
        if not new_class:
            new_class = det.class_name  # fallback
        verified.append(
            Detection(
                class_id=det.class_id,
                class_name=new_class,
                confidence=det.confidence,
                bbox_xyxy=det.bbox_xyxy,
                area_ratio=det.area_ratio,
            )
        )
    return verified


def llm_full_image_analysis(
    image: Image.Image,
    api_key: str,
    model: str = DEFAULT_LLM_MODEL,
) -> List[Detection]:
    """Analisis gambar penuh dengan LLM tanpa YOLO — fallback mode."""
    img_b64 = _image_to_base64(image, max_size=768)
    w, h = image.size

    prompt = (
        "Kamu adalah sistem analisis makanan Indonesia.\n"
        "Lihat gambar piring/tray makanan ini.\n"
        "Identifikasi SEMUA komponen makanan yang terlihat.\n"
        "Kategori yang tersedia: buah, lauk, makanan_pokok, sayur, susu.\n\n"
        "Definisi:\n"
        "- buah: buah-buahan segar\n"
        "- lauk: protein (ayam, ikan, telur, tempe, tahu)\n"
        "- makanan_pokok: karbohidrat (nasi, mie, roti)\n"
        "- sayur: sayuran (kangkung, bayam, wortel, sop)\n"
        "- susu: susu/kemasan susu\n\n"
        "Jawab HANYA dengan daftar kategori yang terlihat, satu per baris.\n"
        "Contoh jawaban:\n"
        "makanan_pokok\n"
        "lauk\n"
        "sayur\n"
        "buah\n"
    )

    try:
        resp = requests.post(
            OPENROUTER_API_URL,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": model,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"},
                            },
                        ],
                    }
                ],
                "max_tokens": 100,
                "temperature": 0.0,
            },
            timeout=30,
        )
        resp.raise_for_status()
        raw = resp.json()["choices"][0]["message"]["content"].strip().lower()
    except Exception as e:
        return []

    # Parse jawaban LLM menjadi daftar kelas
    found_classes: List[str] = []
    for line in raw.splitlines():
        line = line.strip().strip("-•● ")
        if line in VALID_FOOD_CLASSES:
            found_classes.append(line)
        elif "makanan" in line and "pokok" in line:
            found_classes.append("makanan_pokok")

    if not found_classes:
        return []

    # Buat deteksi sintetis (karena tidak ada bbox, bagi gambar per kelas)
    n = len(found_classes)
    detections: List[Detection] = []
    names_list = list(VALID_FOOD_CLASSES)
    for i, cls in enumerate(found_classes):
        # Distribusikan bbox secara merata sebagai placeholder
        col = i % 3
        row = i // 3
        cols = min(n, 3)
        rows = (n + 2) // 3
        bx1 = int(col / cols * w)
        by1 = int(row / rows * h)
        bx2 = int((col + 1) / cols * w)
        by2 = int((row + 1) / rows * h)
        area_ratio = (bx2 - bx1) * (by2 - by1) / max(w * h, 1)
        class_id = names_list.index(cls) if cls in names_list else 0
        detections.append(
            Detection(
                class_id=class_id,
                class_name=cls,
                confidence=0.90,
                bbox_xyxy=(bx1, by1, bx2, by2),
                area_ratio=area_ratio,
            )
        )
    return detections


def load_dataset_config() -> dict:
    with DATA_YAML_PATH.open("r", encoding="utf-8") as f:
        data_cfg = yaml.safe_load(f)
    return data_cfg


def resolve_split_images_dir(split_key: str, data_cfg: dict) -> Path:
    split_map = {"train": "train", "valid": "val", "test": "test"}
    split_folder_map = {"train": "train", "valid": "valid", "test": "test"}
    yaml_key = split_map[split_key]

    candidates: List[Path] = []
    raw_value = str(data_cfg.get(yaml_key, "")).strip()
    if raw_value:
        raw_path = Path(raw_value)
        if raw_path.is_absolute():
            candidates.append(raw_path)

        # Normal case: path relatif terhadap root aplikasi.
        candidates.append((ROOT_DIR / raw_path).resolve())

        # Fallback untuk format ekspor yang memakai ../train/images.
        stripped_parts = [part for part in raw_path.parts if part not in ("..", ".")]
        if stripped_parts:
            candidates.append((ROOT_DIR / Path(*stripped_parts)).resolve())

    # Fallback final: pola folder dataset standar pada workspace saat ini.
    candidates.append((ROOT_DIR / split_folder_map[split_key] / "images").resolve())

    seen = set()
    unique_candidates: List[Path] = []
    for candidate in candidates:
        key = str(candidate)
        if key not in seen:
            seen.add(key)
            unique_candidates.append(candidate)

    for candidate in unique_candidates:
        if candidate.exists():
            return candidate

    return unique_candidates[0]


def find_existing_weight_files(root_dir: Path) -> List[Path]:
    try:
        all_pt = sorted(root_dir.rglob("*.pt"))
    except Exception:
        return []

    # Prioritaskan best.pt terbaru agar otomatis memakai model hasil training terakhir.
    best_first = sorted(
        all_pt,
        key=lambda p: (
            p.name.lower() != "best.pt",
            -p.stat().st_mtime if p.exists() else 0.0,
            str(p).lower(),
        ),
    )
    return best_first


def resolve_weights_path(path_text: str) -> Optional[Path]:
    raw = path_text.strip()
    if not raw:
        return None

    entered = Path(raw)
    candidates: List[Path] = []

    if entered.is_absolute():
        candidates.append(entered)
    else:
        candidates.append((ROOT_DIR / entered).resolve())

    # Tetap dukung teks absolut yang mungkin diketik user meski format path campuran.
    candidates.append(Path(raw))

    for candidate in candidates:
        if candidate.exists() and candidate.is_file():
            return candidate

    return None


def collect_dataset_image_paths(data_cfg: dict) -> List[Path]:
    all_paths: List[Path] = []
    for split in ["train", "valid", "test"]:
        split_dir = resolve_split_images_dir(split, data_cfg)
        if not split_dir.exists():
            continue
        files = sorted(list(split_dir.glob("*.jpg")) + list(split_dir.glob("*.jpeg")) + list(split_dir.glob("*.png")))
        all_paths.extend(files)
    return all_paths


def _average_hash(image: Image.Image, hash_size: int = 8) -> int:
    gray = image.convert("L").resize((hash_size, hash_size))
    pixels = list(gray.getdata())
    mean_val = sum(pixels) / len(pixels)
    bits = 0
    for px in pixels:
        bits = (bits << 1) | (1 if px >= mean_val else 0)
    return bits


def _hamming_distance(a: int, b: int) -> int:
    return (a ^ b).bit_count()


@st.cache_data(show_spinner=False)
def build_dataset_hash_index(_root_dir: str, _data_yaml_mtime: float) -> List[Tuple[Path, int]]:
    data_cfg = load_dataset_config()
    all_paths = collect_dataset_image_paths(data_cfg)
    index: List[Tuple[Path, int]] = []

    for p in all_paths:
        try:
            img = Image.open(p).convert("RGB")
            index.append((p, _average_hash(img)))
        except Exception:
            continue

    return index


def find_best_dataset_match(uploaded_image: Image.Image, uploaded_name: str, data_cfg: dict) -> Optional[Path]:
    all_paths = collect_dataset_image_paths(data_cfg)
    upload_path = Path(uploaded_name)

    # Prioritas 1: nama file sama persis.
    for p in all_paths:
        if p.name == upload_path.name:
            return p

    # Prioritas 2: stem sama.
    for p in all_paths:
        if p.stem == upload_path.stem:
            return p

    # Prioritas 3: kemiripan visual via average hash.
    data_yaml_mtime = DATA_YAML_PATH.stat().st_mtime if DATA_YAML_PATH.exists() else 0.0
    hash_index = build_dataset_hash_index(str(ROOT_DIR), data_yaml_mtime)
    if not hash_index:
        return None

    query_hash = _average_hash(uploaded_image)
    best_path: Optional[Path] = None
    best_dist = 10**9

    for p, h in hash_index:
        dist = _hamming_distance(query_hash, h)
        if dist < best_dist:
            best_dist = dist
            best_path = p

    # Semakin kecil semakin mirip; threshold 8 cukup ketat untuk hash 8x8.
    if best_path is not None and best_dist <= 8:
        return best_path
    return None


def get_class_names(data_cfg: dict) -> List[str]:
    names = data_cfg.get("names", [])
    if isinstance(names, list):
        return names
    if isinstance(names, dict):
        return [names[k] for k in sorted(names.keys())]
    return []


def image_to_label_path(image_path: Path) -> Path:
    labels_dir = image_path.parent.parent / "labels"
    return labels_dir / f"{image_path.stem}.txt"


def parse_yolo_txt_labels(label_path: Path, class_names: List[str], image_size: Tuple[int, int]) -> List[Detection]:
    detections: List[Detection] = []
    if not label_path.exists():
        return detections

    width, height = image_size
    img_area = max(width * height, 1)

    lines = label_path.read_text(encoding="utf-8").strip().splitlines()
    for ln in lines:
        parts = ln.split()
        if len(parts) != 5:
            continue
        class_id = int(float(parts[0]))
        cx, cy, bw, bh = map(float, parts[1:])

        x1 = int((cx - bw / 2) * width)
        y1 = int((cy - bh / 2) * height)
        x2 = int((cx + bw / 2) * width)
        y2 = int((cy + bh / 2) * height)

        x1 = max(0, min(width - 1, x1))
        y1 = max(0, min(height - 1, y1))
        x2 = max(0, min(width - 1, x2))
        y2 = max(0, min(height - 1, y2))

        area_ratio = max((x2 - x1) * (y2 - y1), 1) / img_area
        class_name = class_names[class_id] if 0 <= class_id < len(class_names) else f"class_{class_id}"

        detections.append(
            Detection(
                class_id=class_id,
                class_name=class_name,
                confidence=1.0,
                bbox_xyxy=(x1, y1, x2, y2),
                area_ratio=area_ratio,
            )
        )

    return detections


def draw_detections(image: Image.Image, detections: List[Detection]) -> Image.Image:
    canvas = image.copy().convert("RGB")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    color_map = {
        "buah": (255, 127, 14),
        "lauk": (214, 39, 40),
        "makanan_pokok": (31, 119, 180),
        "sayur": (44, 160, 44),
        "susu": (148, 103, 189),
    }

    for det in detections:
        x1, y1, x2, y2 = det.bbox_xyxy
        color = color_map.get(det.class_name, (255, 255, 0))
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)

        label = f"{det.class_name} ({det.confidence:.2f})"
        tx, ty, tx2, ty2 = draw.textbbox((x1, y1), label, font=font)
        draw.rectangle([tx, ty, tx2 + 4, ty2 + 2], fill=color)
        draw.text((x1 + 2, y1), label, fill=(0, 0, 0), font=font)

    return canvas


def estimate_grams(class_name: str, area_ratio: float, scale_factor: float) -> float:
    base_grams = BASE_GRAMS.get(class_name, 80.0)
    base_ratio = BASE_AREA_RATIO.get(class_name, 0.12)

    if base_ratio <= 0:
        base_ratio = 0.12

    ratio_factor = area_ratio / base_ratio
    ratio_factor = min(max(ratio_factor, 0.4), 2.5)

    return base_grams * ratio_factor * scale_factor


def compute_nutrition(detections: List[Detection], scale_factor: float) -> Tuple[pd.DataFrame, Dict[str, float]]:
    rows = []
    totals = {"gram": 0.0, "kalori_kcal": 0.0, "protein_g": 0.0, "karbohidrat_g": 0.0, "lemak_g": 0.0, "serat_g": 0.0}

    for det in detections:
        nutr = NUTRITION_PER_100G.get(det.class_name)
        if nutr is None:
            continue

        grams = estimate_grams(det.class_name, det.area_ratio, scale_factor)
        scale = grams / 100.0

        row = {
            "kelas": det.class_name,
            "confidence": round(det.confidence, 3),
            "estimasi_gram": round(grams, 1),
            "kalori_kcal": nutr["kalori_kcal"] * scale,
            "protein_g": nutr["protein_g"] * scale,
            "karbohidrat_g": nutr["karbohidrat_g"] * scale,
            "lemak_g": nutr["lemak_g"] * scale,
            "serat_g": nutr["serat_g"] * scale,
        }
        rows.append(row)

        totals["gram"] += grams
        for key in ["kalori_kcal", "protein_g", "karbohidrat_g", "lemak_g", "serat_g"]:
            totals[key] += row[key]

    detail_df = pd.DataFrame(rows)

    if not detail_df.empty:
        num_cols = ["kalori_kcal", "protein_g", "karbohidrat_g", "lemak_g", "serat_g"]
        detail_df[num_cols] = detail_df[num_cols].round(2)

    for key in totals:
        totals[key] = round(totals[key], 2)

    return detail_df, totals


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


def run_yolo_inference(image: Image.Image, weight_path: Path, conf: float, class_names: List[str]) -> List[Detection]:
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
        raise RuntimeError("Paket ultralytics belum terpasang. Jalankan: pip install ultralytics")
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

            class_name = class_names[class_id] if 0 <= class_id < len(class_names) else f"class_{class_id}"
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
        rescue_results = model.predict(image, conf=low_conf, verbose=False, iou=0.60, augment=True)
        if rescue_results:
            rescue_dets = _extract_from_result(rescue_results[0])
            merged = list(detections)
            for cand in rescue_dets:
                if all(_bbox_iou(cand.bbox_xyxy, cur.bbox_xyxy) < 0.45 for cur in merged):
                    merged.append(cand)
            detections = merged

    return detections
=======
"""MBG Nutrition Analyzer — Streamlit UI entry point.

Semua logika bisnis di-import dari paket ``src/``.
File ini hanya berisi wiring UI Streamlit.
"""

from __future__ import annotations

import hashlib
import io
from typing import List

import streamlit as st
from PIL import Image

from src.config import DATA_YAML_PATH, DEFAULT_WEIGHTS_PATH, ROOT_DIR
from src.corrections import append_corrections_to_csv
from src.dataset import (
    collect_dataset_image_paths,
    find_best_dataset_match,
    find_existing_weight_files,
    get_class_names,
    image_to_label_path,
    load_dataset_config,
    parse_yolo_txt_labels,
    resolve_split_images_dir,
    resolve_weights_path,
)
from src.inference import run_yolo_inference_with_options
from src.models import Detection, detection_from_dict, detection_to_dict
from src.nutrition import compute_nutrition
from src.postprocessing import auto_correct_detections, postprocess_upload_detections
from src.segmentation import refine_detections_with_masks
from src.visualization import draw_detections, draw_masks_overlay, generate_llm_style_summary

# =========================================================================
# Helper UI
# =========================================================================
>>>>>>> c9ae6ffe6fd336108a2991dd70af04a01eb5631e


def show_result_panel(
    source_label: str,
    image: Image.Image,
    detections: List[Detection],
    scale_factor: float,
    enable_auto_egg_fix: bool,
    egg_target_class: str,
<<<<<<< HEAD
    use_llm_verify: bool = False,
    use_llm_primary: bool = False,
    llm_api_key: str = "",
    llm_model: str = DEFAULT_LLM_MODEL,
=======
    use_grabcut_seg: bool = False,
>>>>>>> c9ae6ffe6fd336108a2991dd70af04a01eb5631e
) -> None:
    st.subheader(f"Hasil Analisis: {source_label}")

    if not detections:
<<<<<<< HEAD
        # Bahkan jika YOLO gagal, coba LLM full-image analysis.
        if (use_llm_verify or use_llm_primary) and llm_api_key:
            with st.spinner("🤖 YOLO tidak mendeteksi objek. Mencoba analisis LLM Vision..."):
                detections = llm_full_image_analysis(image, llm_api_key, llm_model)
            if detections:
                st.success(f"🤖 LLM berhasil mengidentifikasi {len(detections)} komponen makanan (tanpa YOLO).")
            else:
                st.warning("Tidak ada objek terdeteksi oleh YOLO maupun LLM. Coba gambar lain atau turunkan confidence threshold.")
                st.image(image, caption="Gambar Input", width="stretch")
                return
        else:
            st.warning("Tidak ada objek terdeteksi. Coba gambar lain atau turunkan confidence threshold.")
            st.image(image, caption="Gambar Input", width="stretch")
            return
=======
        st.warning("Tidak ada objek terdeteksi. Coba gambar lain atau turunkan confidence threshold.")
        st.image(image, caption="Gambar Input", width="stretch")
        return
>>>>>>> c9ae6ffe6fd336108a2991dd70af04a01eb5631e

    working_detections = detections
    if enable_auto_egg_fix:
        working_detections = auto_correct_detections(working_detections, image, egg_target_class)

<<<<<<< HEAD
    # --- LLM Primary Classification (YOLO lokalisasi + LLM klasifikasi) ---
    if use_llm_primary and llm_api_key:
        with st.spinner("🤖 LLM mengklasifikasi setiap objek (YOLO → lokalisasi, LLM → klasifikasi)..."):
            before = [d.class_name for d in working_detections]
            working_detections = reclassify_all_with_llm(
                image, working_detections, llm_api_key, llm_model
            )
            after = [d.class_name for d in working_detections]
            corrections = sum(1 for b, a in zip(before, after) if b != a)

            # Juga cek komponen yang YOLO tidak deteksi sama sekali
            detected_classes = {d.class_name for d in working_detections}
            expected_classes = {"buah", "lauk", "makanan_pokok", "sayur", "susu"}
            missing_classes = expected_classes - detected_classes

            added_by_llm = 0
            if missing_classes:
                llm_full_dets = llm_full_image_analysis(image, llm_api_key, llm_model)
                for llm_det in llm_full_dets:
                    if llm_det.class_name in missing_classes:
                        if not any(_bbox_iou(llm_det.bbox_xyxy, d.bbox_xyxy) > 0.3 for d in working_detections):
                            working_detections.append(llm_det)
                            added_by_llm += 1
                            missing_classes.discard(llm_det.class_name)

            if corrections > 0 or added_by_llm > 0:
                st.success(f"🧠 LLM Primary: mengoreksi {corrections} label YOLO" + (f", mendeteksi {added_by_llm} objek baru" if added_by_llm > 0 else "") + ".")
            else:
                st.info("🧠 LLM Primary: semua label YOLO sudah sesuai.")

    # --- LLM Verification (mode ringan, jika primary tidak aktif) ---
    elif use_llm_verify and llm_api_key:
        with st.spinner("🤖 Memverifikasi deteksi dengan LLM Vision..."):
            before = [d.class_name for d in working_detections]
            working_detections = verify_detections_with_llm(
                image, working_detections, llm_api_key, llm_model
            )
            after = [d.class_name for d in working_detections]
            corrections = sum(1 for b, a in zip(before, after) if b != a)

            detected_classes = {d.class_name for d in working_detections}
            expected_classes = {"buah", "lauk", "makanan_pokok", "sayur", "susu"}
            missing_classes = expected_classes - detected_classes

            added_by_llm = 0
            if missing_classes:
                llm_full_dets = llm_full_image_analysis(image, llm_api_key, llm_model)
                for llm_det in llm_full_dets:
                    if llm_det.class_name in missing_classes:
                        if not any(_bbox_iou(llm_det.bbox_xyxy, d.bbox_xyxy) > 0.3 for d in working_detections):
                            working_detections.append(llm_det)
                            added_by_llm += 1
                            missing_classes.discard(llm_det.class_name)

            total_changes = corrections + added_by_llm
            if total_changes > 0:
                msgs = []
                if corrections > 0:
                    msgs.append(f"mengoreksi {corrections} label")
                if added_by_llm > 0:
                    msgs.append(f"mendeteksi {added_by_llm} objek baru yang YOLO lewatkan")
                st.success(f"✅ LLM: {', '.join(msgs)}.")
            else:
                st.info("✅ LLM memverifikasi: semua label sudah benar.")

    annotated = draw_detections(image, working_detections)
    st.image(annotated, caption="Deteksi Objek", width="stretch")
=======
    # --- Segmentation (GrabCut) ---
    if use_grabcut_seg and working_detections:
        with st.spinner("Menjalankan segmentasi GrabCut..."):
            working_detections = refine_detections_with_masks(image, working_detections)
        annotated = draw_masks_overlay(image, working_detections)
        st.image(annotated, caption="Deteksi + Segmentasi Mask", width="stretch")
        st.caption("🧩 Area ratio dihitung dari mask piksel (GrabCut) — lebih akurat dari bounding box.")
    else:
        annotated = draw_detections(image, working_detections)
        st.image(annotated, caption="Deteksi Objek", width="stretch")
>>>>>>> c9ae6ffe6fd336108a2991dd70af04a01eb5631e

    st.markdown("### Koreksi Label Objek (Opsional, untuk akurasi maksimal)")
    corrected_detections: List[Detection] = []
    allowed_classes = ["buah", "lauk", "makanan_pokok", "sayur", "susu"]

    for idx, det in enumerate(working_detections):
        c1, c2 = st.columns([2, 2])
        with c1:
            st.write(f"Objek {idx + 1}: conf {det.confidence:.2f}")
        with c2:
            default_idx = allowed_classes.index(det.class_name) if det.class_name in allowed_classes else 0
            selected_class = st.selectbox(
                f"Kelas Objek {idx + 1}",
                allowed_classes,
                index=default_idx,
                key=f"class_fix::{source_label}::{idx}",
                label_visibility="collapsed",
            )

        corrected_detections.append(
            Detection(
                class_id=det.class_id,
                class_name=selected_class,
                confidence=det.confidence,
                bbox_xyxy=det.bbox_xyxy,
                area_ratio=det.area_ratio,
            )
        )

    detail_df, totals = compute_nutrition(corrected_detections, scale_factor)

    st.markdown("### Ringkasan Gizi Estimasi")
    c1, c2, c3 = st.columns(3)
    c1.metric("Energi", f"{totals['kalori_kcal']:.1f} kcal")
    c2.metric("Protein", f"{totals['protein_g']:.1f} g")
    c3.metric("Karbohidrat", f"{totals['karbohidrat_g']:.1f} g")

    c4, c5, c6 = st.columns(3)
    c4.metric("Lemak", f"{totals['lemak_g']:.1f} g")
    c5.metric("Serat", f"{totals['serat_g']:.1f} g")
    c6.metric("Total Gram", f"{totals['gram']:.1f} g")

    st.markdown("### Detail per Objek")
    st.dataframe(detail_df, width="stretch", hide_index=True)

    save_col1, save_col2 = st.columns([1, 2])
    with save_col1:
        save_clicked = st.button("Simpan Koreksi", key=f"save_fix::{source_label}")
    with save_col2:
        st.caption("Simpan hasil koreksi label ini untuk dipakai retraining berikutnya.")
    if save_clicked:
        out_csv = append_corrections_to_csv(source_label, image.size, corrected_detections)
        st.success(f"Koreksi tersimpan ke: {out_csv}")

    st.markdown("### Analisis Naratif (LLM-style)")
    st.info(generate_llm_style_summary(totals))


<<<<<<< HEAD
st.set_page_config(page_title="MBG Nutrition Analyzer", layout="wide")
st.title("Deteksi Jenis Makanan & Analisis Gizi Porsi MBG")
st.caption("YOLOv11 + LLM Vision — estimasi gizi berbasis komposisi makanan per kategori.")
=======
# =========================================================================
# Page config & global state
# =========================================================================

st.set_page_config(page_title="MBG Nutrition Analyzer", layout="wide")
st.title("Deteksi Jenis Makanan & Analisis Gizi Porsi MBG")
st.caption("YOLOv8 + estimasi gizi berbasis komposisi makanan per kategori.")
>>>>>>> c9ae6ffe6fd336108a2991dd70af04a01eb5631e

if not DATA_YAML_PATH.exists():
    st.error(f"File data.yaml tidak ditemukan di {DATA_YAML_PATH}")
    st.stop()

data_cfg = load_dataset_config()
class_names = get_class_names(data_cfg)

<<<<<<< HEAD
=======
# =========================================================================
# Sidebar
# =========================================================================

>>>>>>> c9ae6ffe6fd336108a2991dd70af04a01eb5631e
with st.sidebar:
    st.header("Pengaturan")
    scale_factor = st.slider(
        "Faktor Skala Porsi",
        min_value=0.5,
        max_value=1.8,
        value=1.0,
        step=0.05,
        help="Naikkan jika porsi di gambar lebih besar dari standar, turunkan jika lebih kecil.",
    )

    conf_thres = st.slider("Confidence Threshold (YOLO)", 0.05, 0.95, 0.25, 0.05)
    high_recall_mode = st.checkbox(
        "Mode tangkap objek hilang",
        value=True,
        help="Menjalankan deteksi tahap kedua (low confidence + TTA) untuk menangkap objek yang terlewat.",
    )
    rescue_conf = st.slider(
        "Rescue confidence",
        min_value=0.05,
        max_value=0.40,
        value=0.12,
        step=0.01,
        help="Confidence pada tahap rescue. Lebih kecil = lebih sensitif, tapi noise bisa naik.",
    )
    post_min_conf = st.slider(
        "Min confidence pasca-filter",
        min_value=0.20,
        max_value=0.95,
        value=0.35,
        step=0.05,
        help="Filter tambahan agar box low-confidence tidak ikut dihitung.",
    )
    use_tray_slot_filter = st.checkbox(
        "Filter tray 5 slot",
        value=True,
        help="Batasi maksimal 1 objek per kompartemen tray MBG untuk mencegah hitung objek berlebih.",
    )
    use_semantic_slot_rules = st.checkbox(
        "Koreksi semantik tray",
        value=True,
        help="Koreksi kelas berdasarkan posisi slot tray MBG (contoh susu kiri atas, buah kanan atas).",
    )

    enable_auto_egg_fix = st.checkbox(
        "Auto koreksi telur",
        value=True,
        help="Jika telur terdeteksi sebagai buah, otomatis dipindah ke kelas target.",
    )
    egg_target_class = st.selectbox(
        "Kelas target telur",
        ["makanan_pokok", "lauk"],
        index=0,
        help="Pilih kelas yang dianggap paling sesuai untuk telur pada proyek Anda.",
    )

<<<<<<< HEAD
    st.markdown("---")
    st.subheader("🧠 LLM Vision")
    use_llm_primary = st.checkbox(
        "🧠 LLM sebagai Classifier Utama",
        value=True,
        help="YOLO hanya mencari LOKASI objek. LLM Vision yang menentukan JENIS makanan. Akurasi jauh lebih tinggi!",
    )
    use_llm_verify = st.checkbox(
        "Verifikasi LLM (ringan)",
        value=False,
        help="Mode ringan: LLM hanya memverifikasi label YOLO tanpa reklasifikasi penuh. Gunakan jika LLM Primary terlalu lambat.",
        disabled=use_llm_primary,
    )
    llm_api_key = st.text_input(
        "OpenRouter API Key",
        value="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",
        type="password",
        help="API key dari openrouter.ai untuk akses model LLM Vision.",
    )
    llm_model = st.selectbox(
        "Model LLM",
        [
            "google/gemini-2.0-flash-001",
            "google/gemini-2.5-flash-preview",
            "openai/gpt-4o-mini",
            "openai/gpt-4o",
        ],
        index=0,
        help="Pilih model LLM Vision. Gemini Flash paling murah & cepat.",
=======
    st.divider()
    st.subheader("Segmentasi")
    use_grabcut_seg = st.checkbox(
        "Aktifkan Segmentasi (GrabCut)",
        value=False,
        help=(
            "Jalankan GrabCut (OpenCV) setelah deteksi YOLO untuk menghasilkan "
            "pixel-level mask. Area ratio dan estimasi gram menjadi lebih akurat. "
            "Proses sedikit lebih lambat (~0.5 dtk/objek)."
        ),
>>>>>>> c9ae6ffe6fd336108a2991dd70af04a01eb5631e
    )

    discovered_weights = find_existing_weight_files(ROOT_DIR)
    inferred_default = str(discovered_weights[0]) if discovered_weights else str(DEFAULT_WEIGHTS_PATH)

    custom_weights = st.text_input(
        "Path Model YOLO (.pt)",
        value=inferred_default,
        help="Isi dengan path model hasil training, contoh: runs/detect/mbg_yolov8/weights/best.pt",
    )

    if discovered_weights:
        st.caption(f"Model terdeteksi otomatis: {discovered_weights[0].name}")
    else:
        st.caption("Belum ada file .pt di workspace. Mode Upload akan aktif setelah model tersedia.")

weights_path = resolve_weights_path(custom_weights)

<<<<<<< HEAD

tab1, tab2 = st.tabs(["Mode Dataset (langsung jalan)", "Mode Upload + YOLO"]) 
=======
# =========================================================================
# Tabs
# =========================================================================

tab1, tab2 = st.tabs(["Mode Dataset (langsung jalan)", "Mode Upload + YOLO"])
>>>>>>> c9ae6ffe6fd336108a2991dd70af04a01eb5631e

with tab1:
    st.write("Gunakan gambar dari dataset yang sudah punya label YOLO untuk demo dan validasi awal.")

    split_choice = st.selectbox("Pilih Split", ["train", "valid", "test"], index=2)
    images_dir = resolve_split_images_dir(split_choice, data_cfg)

    if not images_dir.exists():
        st.error(f"Folder tidak ditemukan: {images_dir}")
    else:
<<<<<<< HEAD
        image_files = sorted(list(images_dir.glob("*.jpg")) + list(images_dir.glob("*.jpeg")) + list(images_dir.glob("*.png")))
=======
        image_files = sorted(
            list(images_dir.glob("*.jpg"))
            + list(images_dir.glob("*.jpeg"))
            + list(images_dir.glob("*.png"))
        )
>>>>>>> c9ae6ffe6fd336108a2991dd70af04a01eb5631e

        if not image_files:
            st.warning("Tidak ada file gambar pada split ini.")
        else:
            selected_img = st.selectbox("Pilih Gambar", image_files, format_func=lambda p: p.name)
            image = Image.open(selected_img).convert("RGB")
            label_path = image_to_label_path(selected_img)
            detections = parse_yolo_txt_labels(label_path, class_names, image.size)

            if not label_path.exists():
                st.warning(f"Label tidak ditemukan untuk gambar ini: {label_path.name}")

            show_result_panel(
                f"{split_choice}/{selected_img.name}",
                image,
                detections,
                scale_factor,
                enable_auto_egg_fix,
                egg_target_class,
<<<<<<< HEAD
                use_llm_verify=use_llm_verify,
                use_llm_primary=use_llm_primary,
                llm_api_key=llm_api_key,
                llm_model=llm_model,
=======
                use_grabcut_seg=use_grabcut_seg,
>>>>>>> c9ae6ffe6fd336108a2991dd70af04a01eb5631e
            )

with tab2:
    st.write("Upload gambar baru, lalu lakukan inferensi menggunakan model YOLO hasil training.")
<<<<<<< HEAD
    st.caption("Jika model .pt belum ada, sistem akan mencoba fallback pencocokan ke dataset berlabel agar tetap bisa analisis.")
=======
    st.caption(
        "Jika model .pt belum ada, sistem akan mencoba fallback pencocokan ke dataset berlabel agar tetap bisa analisis."
    )
>>>>>>> c9ae6ffe6fd336108a2991dd70af04a01eb5631e

    uploaded = st.file_uploader("Upload Gambar", type=["jpg", "jpeg", "png"])

    if uploaded is not None:
        uploaded_bytes = uploaded.getvalue()
        upload_id = f"{uploaded.name}:{hashlib.md5(uploaded_bytes).hexdigest()}"
        image = Image.open(io.BytesIO(uploaded_bytes)).convert("RGB")
        st.image(image, caption="Gambar Upload", width="stretch")

        if weights_path is None:
<<<<<<< HEAD
            if (use_llm_verify or use_llm_primary) and llm_api_key:
                st.info(
                    "Model YOLO .pt belum ditemukan — tapi LLM aktif! Akan menganalisis gambar langsung dengan LLM Vision."
                )
            else:
                st.warning(
                    "Model .pt belum ditemukan. Aktifkan 'LLM Classifier' di sidebar atau latih model dulu dengan train_yolo.py."
                )

        run_btn = st.button("Jalankan Deteksi", type="primary")
        if run_btn:
            if weights_path is None:
                # --- Fallback: LLM Full Image Analysis ---
                if (use_llm_verify or use_llm_primary) and llm_api_key:
                    with st.spinner("🤖 Menganalisis gambar dengan LLM Vision..."):
                        detections = llm_full_image_analysis(image, llm_api_key, llm_model)
                    if detections:
                        st.success(f"LLM berhasil mengidentifikasi {len(detections)} komponen makanan.")
                        st.session_state["upload_result"] = {
                            "upload_id": upload_id,
                            "source_label": f"llm-analysis/{uploaded.name}",
                            "image_bytes": image.tobytes(),
                            "image_size": image.size,
                            "image_mode": image.mode,
                            "detections": [detection_to_dict(d) for d in detections],
                        }
                        show_result_panel(
                            f"llm-analysis/{uploaded.name}",
                            image,
                            detections,
                            scale_factor,
                            enable_auto_egg_fix,
                            egg_target_class,
                            use_llm_verify=False,
                            use_llm_primary=False,  # sudah dari LLM, tidak perlu classify lagi
                            llm_api_key=llm_api_key,
                            llm_model=llm_model,
                        )
                    else:
                        st.warning("LLM tidak dapat mengidentifikasi komponen makanan. Coba gambar lain.")
                        st.session_state.pop("upload_result", None)
                else:
                    matched_path = find_best_dataset_match(image, uploaded.name, data_cfg)
                    if matched_path is None:
                        st.info("Inferensi YOLO dilewati karena model .pt belum tersedia, dan gambar tidak cocok dengan dataset berlabel.")
                        st.session_state.pop("upload_result", None)
                    else:
                        label_path = image_to_label_path(matched_path)
                        matched_img = Image.open(matched_path).convert("RGB")
                        detections = parse_yolo_txt_labels(label_path, class_names, matched_img.size)
                        detections = postprocess_upload_detections(
                            matched_img,
                            detections,
                            min_conf=post_min_conf,
                            use_slot_filter=use_tray_slot_filter,
                            use_semantic_slot_rules=use_semantic_slot_rules,
                        )

                        st.session_state["upload_result"] = {
                            "upload_id": upload_id,
                            "source_label": f"upload-match/{matched_path.name}",
                            "image_bytes": matched_img.tobytes(),
                            "image_size": matched_img.size,
                            "image_mode": matched_img.mode,
                            "detections": [detection_to_dict(d) for d in detections],
                        }

                        st.success(f"Fallback aktif: gambar dicocokkan ke dataset ({matched_path.name})")
                        show_result_panel(
                            f"upload-match/{matched_path.name}",
                            matched_img,
                            detections,
                            scale_factor,
                            enable_auto_egg_fix,
                            egg_target_class,
                            use_llm_verify=use_llm_verify,
                            use_llm_primary=use_llm_primary,
                            llm_api_key=llm_api_key,
                            llm_model=llm_model,
                        )
=======
            st.warning(
                "Model .pt belum ditemukan. Silakan isi path model yang valid di sidebar "
                "atau latih model dulu dengan train_yolo.py."
            )

        run_btn = st.button("Jalankan Deteksi YOLO", type="primary")
        if run_btn:
            if weights_path is None:
                matched_path = find_best_dataset_match(image, uploaded.name, data_cfg)
                if matched_path is None:
                    st.info(
                        "Inferensi YOLO dilewati karena model .pt belum tersedia, "
                        "dan gambar tidak cocok dengan dataset berlabel."
                    )
                    st.session_state.pop("upload_result", None)
                else:
                    label_path = image_to_label_path(matched_path)
                    matched_img = Image.open(matched_path).convert("RGB")
                    detections = parse_yolo_txt_labels(label_path, class_names, matched_img.size)
                    detections = postprocess_upload_detections(
                        matched_img,
                        detections,
                        min_conf=post_min_conf,
                        use_slot_filter=use_tray_slot_filter,
                        use_semantic_slot_rules=use_semantic_slot_rules,
                    )

                    st.session_state["upload_result"] = {
                        "upload_id": upload_id,
                        "source_label": f"upload-match/{matched_path.name}",
                        "image_bytes": matched_img.tobytes(),
                        "image_size": matched_img.size,
                        "image_mode": matched_img.mode,
                        "detections": [detection_to_dict(d) for d in detections],
                    }

                    st.success(f"Fallback aktif: gambar dicocokkan ke dataset ({matched_path.name})")
                    show_result_panel(
                        f"upload-match/{matched_path.name}",
                        matched_img,
                        detections,
                        scale_factor,
                        enable_auto_egg_fix,
                        egg_target_class,
                        use_grabcut_seg=use_grabcut_seg,
                    )
>>>>>>> c9ae6ffe6fd336108a2991dd70af04a01eb5631e
            else:
                try:
                    detections = run_yolo_inference_with_options(
                        image=image,
                        weight_path=weights_path,
                        conf=conf_thres,
                        class_names=class_names,
                        high_recall_mode=high_recall_mode,
                        rescue_conf=rescue_conf,
                    )
                    detections = postprocess_upload_detections(
                        image,
                        detections,
                        min_conf=post_min_conf,
                        use_slot_filter=use_tray_slot_filter,
                        use_semantic_slot_rules=use_semantic_slot_rules,
                    )
                    st.session_state["upload_result"] = {
                        "upload_id": upload_id,
                        "source_label": uploaded.name,
                        "image_bytes": image.tobytes(),
                        "image_size": image.size,
                        "image_mode": image.mode,
                        "detections": [detection_to_dict(d) for d in detections],
                    }
                    show_result_panel(
                        uploaded.name,
                        image,
                        detections,
                        scale_factor,
                        enable_auto_egg_fix,
                        egg_target_class,
<<<<<<< HEAD
                        use_llm_verify=use_llm_verify,
                        use_llm_primary=use_llm_primary,
                        llm_api_key=llm_api_key,
                        llm_model=llm_model,
=======
                        use_grabcut_seg=use_grabcut_seg,
>>>>>>> c9ae6ffe6fd336108a2991dd70af04a01eb5631e
                    )
                except Exception as exc:
                    st.error(str(exc))
                    st.info(
<<<<<<< HEAD
                        "Tips: latih model dulu dengan skrip train_yolo.py atau isi path model .pt yang valid pada sidebar."
=======
                        "Tips: latih model dulu dengan skrip train_yolo.py "
                        "atau isi path model .pt yang valid pada sidebar."
>>>>>>> c9ae6ffe6fd336108a2991dd70af04a01eb5631e
                    )
                    st.session_state.pop("upload_result", None)
        else:
            cached = st.session_state.get("upload_result")
            if isinstance(cached, dict) and cached.get("upload_id") == upload_id:
<<<<<<< HEAD
                cached_img = Image.frombytes(cached["image_mode"], tuple(cached["image_size"]), cached["image_bytes"])
=======
                cached_img = Image.frombytes(
                    cached["image_mode"], tuple(cached["image_size"]), cached["image_bytes"]
                )
>>>>>>> c9ae6ffe6fd336108a2991dd70af04a01eb5631e
                cached_detections = [detection_from_dict(d) for d in cached.get("detections", [])]
                show_result_panel(
                    str(cached.get("source_label", uploaded.name)),
                    cached_img,
                    cached_detections,
                    scale_factor,
                    enable_auto_egg_fix,
                    egg_target_class,
<<<<<<< HEAD
                    use_llm_verify=use_llm_verify,
                    use_llm_primary=use_llm_primary,
                    llm_api_key=llm_api_key,
                    llm_model=llm_model,
=======
                    use_grabcut_seg=use_grabcut_seg,
>>>>>>> c9ae6ffe6fd336108a2991dd70af04a01eb5631e
                )
