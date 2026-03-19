from __future__ import annotations

from pydantic import BaseModel
from typing import List, Optional, Tuple


class DetectionResult(BaseModel):
    class_id: int
    class_name: str
    confidence: float
    bbox: List[int]  # [x1, y1, x2, y2]
    area_ratio: float


class NutritionInfo(BaseModel):
    kalori_kcal: float
    protein_g: float
    karbohidrat_g: float
    lemak_g: float
    serat_g: float


class FoodItem(BaseModel):
    class_name: str
    confidence: float
    estimasi_gram: float
    nutrition: NutritionInfo


class AnalysisResponse(BaseModel):
    detections: List[DetectionResult]
    foods: List[FoodItem]
    totals: NutritionInfo
    total_gram: float
    summary: str
    annotated_image_b64: str  # base64 JPEG with bounding boxes


class DetectRequest(BaseModel):
    confidence: float = 0.25
    scale_factor: float = 1.0
    high_recall: bool = True
    rescue_conf: float = 0.12
    min_conf_post: float = 0.35
    tray_slot_filter: bool = True
    semantic_slot: bool = True
    auto_egg_fix: bool = True
    egg_target: str = "makanan_pokok"
    ai_mode: str = "llm_primary"  # "yolo_only", "llm_verify", "llm_primary"
    llm_api_key: str = ""
    llm_model: str = "google/gemini-2.0-flash-001"


class CorrectionItem(BaseModel):
    object_index: int
    class_name: str
    confidence: float
    bbox: List[int]


class CorrectionRequest(BaseModel):
    source_label: str
    image_width: int
    image_height: int
    corrections: List[CorrectionItem]


class ConfigResponse(BaseModel):
    classes: List[str]
    llm_models: List[str]
    default_api_key: str
