from __future__ import annotations

import io
import os
from datetime import datetime
from pathlib import Path
from typing import List

import yaml
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

# Load .env sebelum import modul lain yang mungkin butuh env var
ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env", override=False)

from .detector import (  # noqa: E402
    DEFAULT_WEIGHTS_PATH,
    Detection,
    _bbox_iou,
    draw_detections,
    image_to_b64,
    postprocess,
    run_inference,
)
from .llm_service import (  # noqa: E402
    full_image_analysis,
    reclassify_all,
    verify_detections,
)
from .nutrition import compute_nutrition  # noqa: E402

# ---------------------------------------------------------------------------
# Config dari environment / .env
# ---------------------------------------------------------------------------
DATA_YAML_PATH = ROOT_DIR / "data.yaml"
CORRECTIONS_CSV = (
    ROOT_DIR
    / os.environ.get("CORRECTIONS_DIR", "corrections")
    / "manual_corrections.csv"
)
FRONTEND_DIR = ROOT_DIR / "frontend"

DEFAULT_API_KEY: str = os.environ.get("OPENROUTER_API_KEY", "")
DEFAULT_LLM_MODEL: str = os.environ.get("LLM_MODEL", "google/gemini-2.0-flash-001")

APP_HOST: str = os.environ.get("APP_HOST", "0.0.0.0")
APP_PORT: int = int(os.environ.get("APP_PORT", "8000"))
APP_DEBUG: bool = os.environ.get("APP_DEBUG", "true").lower() == "true"

_cors_raw = os.environ.get("CORS_ORIGINS", "*")
CORS_ORIGINS: List[str] = (
    ["*"]
    if _cors_raw.strip() == "*"
    else [o.strip() for o in _cors_raw.split(",") if o.strip()]
)

YOLO_CONFIDENCE: float = float(os.environ.get("YOLO_CONFIDENCE", "0.25"))
YOLO_RESCUE_CONF: float = float(os.environ.get("YOLO_RESCUE_CONF", "0.12"))
YOLO_MIN_CONF_POST: float = float(os.environ.get("YOLO_MIN_CONF_POST", "0.35"))
YOLO_HIGH_RECALL: bool = os.environ.get("YOLO_HIGH_RECALL", "true").lower() == "true"
PORTION_SCALE_FACTOR: float = float(os.environ.get("PORTION_SCALE_FACTOR", "1.0"))

AVAILABLE_LLM_MODELS: List[str] = [
    "google/gemini-2.0-flash-001",
    "google/gemini-2.5-flash-preview",
    "openai/gpt-4o-mini",
    "openai/gpt-4o",
]

# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------
app = FastAPI(
    title="MBG Food Detection API",
    version="1.0.0",
    description="REST API untuk deteksi makanan MBG dan analisis gizi menggunakan YOLO11x + LLM Vision.",
    docs_url="/api/docs" if APP_DEBUG else None,
    redoc_url="/api/redoc" if APP_DEBUG else None,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve frontend static files
app.mount("/css", StaticFiles(directory=str(FRONTEND_DIR / "css")), name="css")
app.mount("/js", StaticFiles(directory=str(FRONTEND_DIR / "js")), name="js")
app.mount("/assets", StaticFiles(directory=str(FRONTEND_DIR / "assets")), name="assets")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _load_class_names() -> List[str]:
    if not DATA_YAML_PATH.exists():
        return ["buah", "lauk", "makanan_pokok", "sayur", "susu"]
    with DATA_YAML_PATH.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    names = cfg.get("names", [])
    if isinstance(names, dict):
        return [names[k] for k in sorted(names.keys())]
    return list(names)


CLASS_NAMES = _load_class_names()


# ---------------------------------------------------------------------------
# Static routes
# ---------------------------------------------------------------------------


@app.get("/", include_in_schema=False)
async def serve_index():
    return FileResponse(str(FRONTEND_DIR / "index.html"))


@app.get("/manifest.json", include_in_schema=False)
async def serve_manifest():
    return FileResponse(str(FRONTEND_DIR / "manifest.json"))


@app.get("/sw.js", include_in_schema=False)
async def serve_sw():
    return FileResponse(
        str(FRONTEND_DIR / "sw.js"), media_type="application/javascript"
    )


# ---------------------------------------------------------------------------
# API routes
# ---------------------------------------------------------------------------


@app.get("/api/config", summary="Ambil konfigurasi default app")
async def get_config():
    """
    Mengembalikan daftar kelas, model LLM yang tersedia, dan parameter default
    yang dibaca dari environment / .env.
    """
    return {
        "classes": CLASS_NAMES,
        "llm_models": AVAILABLE_LLM_MODELS,
        "default_llm_model": DEFAULT_LLM_MODEL,
        # API key tidak pernah diekspor ke frontend — user harus input manual
        "default_api_key": "",
        "defaults": {
            "confidence": YOLO_CONFIDENCE,
            "rescue_conf": YOLO_RESCUE_CONF,
            "min_conf_post": YOLO_MIN_CONF_POST,
            "high_recall": YOLO_HIGH_RECALL,
            "scale_factor": PORTION_SCALE_FACTOR,
        },
    }


@app.post("/api/detect", summary="Deteksi makanan pada gambar")
async def detect(
    image: UploadFile = File(..., description="Gambar tray makanan MBG (JPG/PNG)"),
    confidence: float = Form(YOLO_CONFIDENCE, description="Confidence threshold YOLO"),
    scale_factor: float = Form(PORTION_SCALE_FACTOR, description="Faktor skala porsi"),
    high_recall: bool = Form(YOLO_HIGH_RECALL, description="Aktifkan high-recall mode"),
    rescue_conf: float = Form(
        YOLO_RESCUE_CONF, description="Confidence untuk rescue pass"
    ),
    min_conf_post: float = Form(
        YOLO_MIN_CONF_POST, description="Min confidence pasca filter"
    ),
    tray_slot_filter: bool = Form(True, description="Filter 1 objek per slot tray"),
    semantic_slot: bool = Form(
        True, description="Koreksi semantik berdasarkan posisi slot"
    ),
    auto_egg_fix: bool = Form(
        True, description="Auto koreksi telur salah detek sebagai buah"
    ),
    egg_target: str = Form("makanan_pokok", description="Kelas target untuk telur"),
    ai_mode: str = Form(
        "llm_primary", description="Mode AI: llm_primary | llm_verify | yolo_only"
    ),
    llm_api_key: str = Form(
        "", description="OpenRouter API key (opsional jika ada di .env)"
    ),
    llm_model: str = Form(DEFAULT_LLM_MODEL, description="Model LLM yang dipakai"),
):
    """
    Endpoint utama deteksi. Menerima gambar, menjalankan YOLO11x + LLM Vision,
    dan mengembalikan bounding box, estimasi gizi, serta gambar teranotasi.

    **ai_mode:**
    - `llm_primary` — YOLO untuk lokalisasi, LLM untuk klasifikasi (akurasi tinggi)
    - `llm_verify` — YOLO untuk lokalisasi + kelas, LLM memverifikasi (lebih cepat)
    - `yolo_only` — Hanya YOLO, tanpa LLM
    """
    try:
        img_bytes = await image.read()
        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        original_width, original_height = img.size
    except Exception as e:
        return JSONResponse(status_code=400, content={"error": f"Invalid image: {e}"})

    # Gunakan API key dari request; fallback ke .env jika tidak disediakan
    api_key = llm_api_key.strip() or DEFAULT_API_KEY
    weight_path = DEFAULT_WEIGHTS_PATH

    detections: List[Detection] = []

    # --- YOLO Inference ---
    if weight_path.exists():
        try:
            detections = run_inference(
                img, weight_path, confidence, CLASS_NAMES, high_recall, rescue_conf
            )
            detections = postprocess(
                img,
                detections,
                min_conf_post,
                tray_slot_filter,
                semantic_slot,
                auto_egg_fix,
                egg_target,
            )
        except Exception:
            detections = []

    # --- LLM Fallback jika YOLO tidak mendeteksi apapun ---
    if not detections and ai_mode in ("llm_primary", "llm_verify") and api_key:
        detections = full_image_analysis(img, api_key, llm_model)

    # --- LLM Primary: reklasifikasi setiap objek ---
    if detections and ai_mode == "llm_primary" and api_key:
        detections = reclassify_all(img, detections, api_key, llm_model)

        # Rescue kelas yang tidak terdeteksi sama sekali
        detected_cls = {d.class_name for d in detections}
        expected = {"buah", "lauk", "makanan_pokok", "sayur", "susu"}
        missing = expected - detected_cls
        if missing:
            llm_dets = full_image_analysis(img, api_key, llm_model)
            for ld in llm_dets:
                if ld.class_name in missing:
                    if not any(
                        _bbox_iou(ld.bbox_xyxy, d.bbox_xyxy) > 0.3 for d in detections
                    ):
                        detections.append(ld)
                        missing.discard(ld.class_name)

    # --- LLM Verify: validasi label YOLO ---
    elif detections and ai_mode == "llm_verify" and api_key:
        detections = verify_detections(img, detections, api_key, llm_model)

    # --- Hitung Gizi ---
    foods, totals, summary = compute_nutrition(detections, scale_factor)
    total_gram = sum(f["estimasi_gram"] for f in foods)

    # --- Gambar bounding box di atas gambar ---
    annotated = draw_detections(img, detections)
    annotated_b64 = image_to_b64(annotated)

    return {
        "detections": [
            {
                "class_id": d.class_id,
                "class_name": d.class_name,
                "confidence": round(d.confidence, 3),
                "bbox": list(d.bbox_xyxy),
                "area_ratio": round(d.area_ratio, 4),
            }
            for d in detections
        ],
        "foods": foods,
        "totals": totals,
        "total_gram": round(total_gram, 1),
        "summary": summary,
        "annotated_image_b64": annotated_b64,
        "debug_info": {
            "original_width": original_width,
            "original_height": original_height,
            "model_path": str(weight_path),
            "ai_mode": ai_mode,
            "llm_model": llm_model if ai_mode != "yolo_only" else None,
        },
    }


@app.post("/api/correct", summary="Simpan koreksi label manual")
async def save_correction(
    source_label: str = Form(..., description="Nama file / sumber gambar"),
    image_width: int = Form(..., description="Lebar gambar asli (pixel)"),
    image_height: int = Form(..., description="Tinggi gambar asli (pixel)"),
    corrections_json: str = Form(
        ...,
        description="JSON array koreksi [{object_index, class_name, confidence, bbox}, ...]",
    ),
):
    """
    Simpan koreksi label dari UI ke CSV untuk keperluan active learning / retraining.

    File tersimpan di: `corrections/manual_corrections.csv`
    """
    import csv
    import json

    try:
        corrections = json.loads(corrections_json)
    except json.JSONDecodeError as e:
        return JSONResponse(status_code=400, content={"error": f"Invalid JSON: {e}"})

    CORRECTIONS_CSV.parent.mkdir(parents=True, exist_ok=True)
    file_exists = CORRECTIONS_CSV.exists()

    with open(CORRECTIONS_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(
                [
                    "timestamp",
                    "source_label",
                    "object_index",
                    "class_name",
                    "confidence",
                    "x1",
                    "y1",
                    "x2",
                    "y2",
                    "image_width",
                    "image_height",
                ]
            )
        now = datetime.now().isoformat(timespec="seconds")
        for c in corrections:
            writer.writerow(
                [
                    now,
                    source_label,
                    c.get("object_index", 0),
                    c.get("class_name", ""),
                    round(float(c.get("confidence", 0.0)), 3),
                    *c.get("bbox", [0, 0, 0, 0]),
                    image_width,
                    image_height,
                ]
            )

    return {
        "status": "ok",
        "saved": len(corrections),
        "saved_to": str(CORRECTIONS_CSV),
    }


@app.get("/api/health", summary="Health check")
async def health_check():
    """Cek apakah server dan model berjalan normal."""
    model_ok = DEFAULT_WEIGHTS_PATH.exists()
    return {
        "status": "ok",
        "model_loaded": model_ok,
        "model_path": str(DEFAULT_WEIGHTS_PATH),
        "classes": CLASS_NAMES,
        "debug": APP_DEBUG,
    }


# ---------------------------------------------------------------------------
# Entry point langsung (python backend/main.py)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "backend.main:app",
        host=APP_HOST,
        port=APP_PORT,
        reload=APP_DEBUG,
        log_level="debug" if APP_DEBUG else "info",
    )
