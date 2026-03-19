from __future__ import annotations

import io
from datetime import datetime
from pathlib import Path
from typing import List

import yaml
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from .detector import (
    Detection,
    DEFAULT_WEIGHTS_PATH,
    draw_detections,
    image_to_b64,
    postprocess,
    run_inference,
    _bbox_iou,
)
from .llm_service import full_image_analysis, reclassify_all, verify_detections
from .nutrition import compute_nutrition

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_YAML_PATH = ROOT_DIR / "data.yaml"
CORRECTIONS_CSV = ROOT_DIR / "corrections" / "manual_corrections.csv"
FRONTEND_DIR = ROOT_DIR / "frontend"

DEFAULT_API_KEY = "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"

app = FastAPI(title="MBG Food Detection API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve frontend static files
app.mount("/css", StaticFiles(directory=str(FRONTEND_DIR / "css")), name="css")
app.mount("/js", StaticFiles(directory=str(FRONTEND_DIR / "js")), name="js")
app.mount("/assets", StaticFiles(directory=str(FRONTEND_DIR / "assets")), name="assets")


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


@app.get("/")
async def serve_index():
    return FileResponse(str(FRONTEND_DIR / "index.html"))


@app.get("/manifest.json")
async def serve_manifest():
    return FileResponse(str(FRONTEND_DIR / "manifest.json"))


@app.get("/sw.js")
async def serve_sw():
    return FileResponse(str(FRONTEND_DIR / "sw.js"), media_type="application/javascript")


@app.get("/api/config")
async def get_config():
    return {
        "classes": CLASS_NAMES,
        "llm_models": [
            "google/gemini-2.0-flash-001",
            "google/gemini-2.5-flash-preview",
            "openai/gpt-4o-mini",
            "openai/gpt-4o",
        ],
        "default_api_key": DEFAULT_API_KEY,
    }


@app.post("/api/detect")
async def detect(
    image: UploadFile = File(...),
    confidence: float = Form(0.25),
    scale_factor: float = Form(1.0),
    high_recall: bool = Form(True),
    rescue_conf: float = Form(0.12),
    min_conf_post: float = Form(0.35),
    tray_slot_filter: bool = Form(True),
    semantic_slot: bool = Form(True),
    auto_egg_fix: bool = Form(True),
    egg_target: str = Form("makanan_pokok"),
    ai_mode: str = Form("llm_primary"),
    llm_api_key: str = Form(""),
    llm_model: str = Form("google/gemini-2.0-flash-001"),
):
    try:
        img_bytes = await image.read()
        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    except Exception as e:
        return JSONResponse(status_code=400, content={"error": f"Invalid image: {e}"})

    api_key = llm_api_key or DEFAULT_API_KEY
    weight_path = DEFAULT_WEIGHTS_PATH

    detections: List[Detection] = []

    # --- YOLO Inference ---
    if weight_path.exists():
        try:
            detections = run_inference(
                img, weight_path, confidence, CLASS_NAMES, high_recall, rescue_conf
            )
            detections = postprocess(
                img, detections, min_conf_post, tray_slot_filter, semantic_slot, auto_egg_fix, egg_target
            )
        except Exception as e:
            detections = []

    # --- LLM Fallback if YOLO found nothing ---
    if not detections and ai_mode in ("llm_primary", "llm_verify") and api_key:
        detections = full_image_analysis(img, api_key, llm_model)

    # --- LLM Primary: reclassify ---
    if detections and ai_mode == "llm_primary" and api_key:
        detections = reclassify_all(img, detections, api_key, llm_model)
        # Try to rescue missing classes
        detected_cls = {d.class_name for d in detections}
        expected = {"buah", "lauk", "makanan_pokok", "sayur", "susu"}
        missing = expected - detected_cls
        if missing:
            llm_dets = full_image_analysis(img, api_key, llm_model)
            for ld in llm_dets:
                if ld.class_name in missing:
                    if not any(_bbox_iou(ld.bbox_xyxy, d.bbox_xyxy) > 0.3 for d in detections):
                        detections.append(ld)
                        missing.discard(ld.class_name)

    # --- LLM Verify ---
    elif detections and ai_mode == "llm_verify" and api_key:
        detections = verify_detections(img, detections, api_key, llm_model)

    # --- Compute nutrition ---
    foods, totals, summary = compute_nutrition(detections, scale_factor)
    total_gram = sum(f["estimasi_gram"] for f in foods)

    # --- Draw annotated image ---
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
    }


@app.post("/api/correct")
async def save_correction(
    source_label: str = Form(...),
    image_width: int = Form(...),
    image_height: int = Form(...),
    corrections_json: str = Form(...),
):
    import json
    import csv

    corrections = json.loads(corrections_json)
    CORRECTIONS_CSV.parent.mkdir(parents=True, exist_ok=True)
    file_exists = CORRECTIONS_CSV.exists()

    with open(CORRECTIONS_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow([
                "timestamp", "source_label", "object_index",
                "class_name", "confidence", "x1", "y1", "x2", "y2",
                "image_width", "image_height",
            ])
        now = datetime.now().isoformat(timespec="seconds")
        for c in corrections:
            writer.writerow([
                now, source_label, c["object_index"],
                c["class_name"], c.get("confidence", 0),
                *c["bbox"], image_width, image_height,
            ])

    return {"status": "ok", "saved_to": str(CORRECTIONS_CSV)}
