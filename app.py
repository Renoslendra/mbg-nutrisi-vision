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


def show_result_panel(
    source_label: str,
    image: Image.Image,
    detections: List[Detection],
    scale_factor: float,
    enable_auto_egg_fix: bool,
    egg_target_class: str,
    use_grabcut_seg: bool = False,
) -> None:
    st.subheader(f"Hasil Analisis: {source_label}")

    if not detections:
        st.warning("Tidak ada objek terdeteksi. Coba gambar lain atau turunkan confidence threshold.")
        st.image(image, caption="Gambar Input", width="stretch")
        return

    working_detections = detections
    if enable_auto_egg_fix:
        working_detections = auto_correct_detections(working_detections, image, egg_target_class)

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


# =========================================================================
# Page config & global state
# =========================================================================

st.set_page_config(page_title="MBG Nutrition Analyzer", layout="wide")
st.title("Deteksi Jenis Makanan & Analisis Gizi Porsi MBG")
st.caption("YOLOv8 + estimasi gizi berbasis komposisi makanan per kategori.")

if not DATA_YAML_PATH.exists():
    st.error(f"File data.yaml tidak ditemukan di {DATA_YAML_PATH}")
    st.stop()

data_cfg = load_dataset_config()
class_names = get_class_names(data_cfg)

# =========================================================================
# Sidebar
# =========================================================================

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

# =========================================================================
# Tabs
# =========================================================================

tab1, tab2 = st.tabs(["Mode Dataset (langsung jalan)", "Mode Upload + YOLO"])

with tab1:
    st.write("Gunakan gambar dari dataset yang sudah punya label YOLO untuk demo dan validasi awal.")

    split_choice = st.selectbox("Pilih Split", ["train", "valid", "test"], index=2)
    images_dir = resolve_split_images_dir(split_choice, data_cfg)

    if not images_dir.exists():
        st.error(f"Folder tidak ditemukan: {images_dir}")
    else:
        image_files = sorted(
            list(images_dir.glob("*.jpg"))
            + list(images_dir.glob("*.jpeg"))
            + list(images_dir.glob("*.png"))
        )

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
                use_grabcut_seg=use_grabcut_seg,
            )

with tab2:
    st.write("Upload gambar baru, lalu lakukan inferensi menggunakan model YOLO hasil training.")
    st.caption(
        "Jika model .pt belum ada, sistem akan mencoba fallback pencocokan ke dataset berlabel agar tetap bisa analisis."
    )

    uploaded = st.file_uploader("Upload Gambar", type=["jpg", "jpeg", "png"])

    if uploaded is not None:
        uploaded_bytes = uploaded.getvalue()
        upload_id = f"{uploaded.name}:{hashlib.md5(uploaded_bytes).hexdigest()}"
        image = Image.open(io.BytesIO(uploaded_bytes)).convert("RGB")
        st.image(image, caption="Gambar Upload", width="stretch")

        if weights_path is None:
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
                        use_grabcut_seg=use_grabcut_seg,
                    )
                except Exception as exc:
                    st.error(str(exc))
                    st.info(
                        "Tips: latih model dulu dengan skrip train_yolo.py "
                        "atau isi path model .pt yang valid pada sidebar."
                    )
                    st.session_state.pop("upload_result", None)
        else:
            cached = st.session_state.get("upload_result")
            if isinstance(cached, dict) and cached.get("upload_id") == upload_id:
                cached_img = Image.frombytes(
                    cached["image_mode"], tuple(cached["image_size"]), cached["image_bytes"]
                )
                cached_detections = [detection_from_dict(d) for d in cached.get("detections", [])]
                show_result_panel(
                    str(cached.get("source_label", uploaded.name)),
                    cached_img,
                    cached_detections,
                    scale_factor,
                    enable_auto_egg_fix,
                    egg_target_class,
                    use_grabcut_seg=use_grabcut_seg,
                )
