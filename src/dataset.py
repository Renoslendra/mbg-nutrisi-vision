"""Operasi dataset: loading config, resolving paths, parsing label YOLO, hash matching."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import streamlit as st
import yaml
from PIL import Image

from src.config import DATA_YAML_PATH, ROOT_DIR
from src.models import Detection

# ---------------------------------------------------------------------------
# Config & path utilities
# ---------------------------------------------------------------------------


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


def collect_dataset_image_paths(data_cfg: dict) -> List[Path]:
    all_paths: List[Path] = []
    for split in ["train", "valid", "test"]:
        split_dir = resolve_split_images_dir(split, data_cfg)
        if not split_dir.exists():
            continue
        files = sorted(
            list(split_dir.glob("*.jpg"))
            + list(split_dir.glob("*.jpeg"))
            + list(split_dir.glob("*.png"))
        )
        all_paths.extend(files)
    return all_paths


def get_class_names(data_cfg: dict) -> List[str]:
    names = data_cfg.get("names", [])
    if isinstance(names, list):
        return names
    if isinstance(names, dict):
        return [names[k] for k in sorted(names.keys())]
    return []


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

    candidates.append(Path(raw))

    for candidate in candidates:
        if candidate.exists() and candidate.is_file():
            return candidate

    return None


# ---------------------------------------------------------------------------
# Label parsing
# ---------------------------------------------------------------------------


def image_to_label_path(image_path: Path) -> Path:
    labels_dir = image_path.parent.parent / "labels"
    return labels_dir / f"{image_path.stem}.txt"


def parse_yolo_txt_labels(
    label_path: Path, class_names: List[str], image_size: Tuple[int, int]
) -> List[Detection]:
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
        class_name = (
            class_names[class_id]
            if 0 <= class_id < len(class_names)
            else f"class_{class_id}"
        )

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


# ---------------------------------------------------------------------------
# Image hash matching (untuk fallback upload tanpa model .pt)
# ---------------------------------------------------------------------------


def _average_hash(image: Image.Image, hash_size: int = 8) -> int:
    gray = image.convert("L").resize((hash_size, hash_size))
    pixels = list(gray.getdata())  # type: ignore[arg-type]
    mean_val = sum(pixels) / len(pixels)
    bits = 0
    for px in pixels:
        bits = (bits << 1) | (1 if px >= mean_val else 0)
    return bits


def _hamming_distance(a: int, b: int) -> int:
    return (a ^ b).bit_count()


@st.cache_data(show_spinner=False)
def build_dataset_hash_index(
    _root_dir: str, _data_yaml_mtime: float
) -> List[Tuple[Path, int]]:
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


def find_best_dataset_match(
    uploaded_image: Image.Image, uploaded_name: str, data_cfg: dict
) -> Optional[Path]:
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
