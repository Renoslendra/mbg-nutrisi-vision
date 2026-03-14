# Pipeline MBG Nutrition Analyzer

Dokumentasi teknis setiap tahap dalam pipeline deteksi makanan dan analisis gizi MBG.

---

## Overview

```
Dataset Collection → Data Cleaning → Image Preprocessing → Data Augmentation
→ Bounding Box Annotation → YOLO Training → Hyperparameter Tuning
→ Object Detection → Segmentation → Portion Estimation → Nutrition Analysis
```

---

## 1. Dataset Collection

| Item | Detail |
|---|---|
| **Sumber** | [Roboflow Universe — mbg-object-detection-2](https://universe.roboflow.com/destiiii/mbg-object-detection-2/dataset/1) |
| **Jumlah gambar** | 2,429 |
| **Kelas** | `buah`, `lauk`, `makanan_pokok`, `sayur` |
| **Format anotasi** | YOLO v8 (bounding box) |
| **License** | CC BY 4.0 |

---

## 2. Data Cleaning

**Implementasi:** `src/postprocessing.py`, `src/dataset.py`

- Filter deteksi dengan confidence rendah (`min_conf`)
- Non-Maximum Suppression (NMS) untuk menghapus box duplikat (`_bbox_iou`)
- Slot filter tray MBG — maksimal 1 objek per kompartemen (`_slot_id`)
- Semantic correction berdasarkan posisi slot tray

---

## 3. Image Preprocessing

**Implementasi:** Roboflow (offline) + `src/inference.py` (online)

- Auto-orient pixel data (EXIF stripping)
- Resize ke 640×640 (stretch)
- Normalisasi dilakukan oleh ultralytics secara internal

---

## 4. Data Augmentation

**Implementasi:** Roboflow (3 versi per gambar) + YOLO11x built-in

Augmentasi Roboflow:
- Horizontal & vertical flip (50%)
- Rotasi 90° (random)
- Random crop 0–20%
- Rotasi ±15°
- Shear ±10°
- Kecerahan ±15%, exposure ±10%
- Gaussian blur 0–2.5px
- Salt & pepper noise (0.1%)

YOLO11x training augmentation (mosaic, mixup, hsv, dll) aktif secara default.

---

## 5. Bounding Box Annotation

**Implementasi:** Roboflow → `src/dataset.py`

- Format: YOLO txt (`class cx cy w h` — normalized)
- Dibaca oleh `parse_yolo_txt_labels()` → `List[Detection]`
- Digunakan langsung pada **Mode Dataset** di app

---

## 6. YOLO Training

**Implementasi:** `train_yolo.py`, `notebooks/train_kaggle.ipynb`

- Model: **YOLO11x** (extra-large, akurasi tertinggi dari keluarga YOLO11)
- Pretrained weights: `yolo11x.pt` (COCO)
- Dataset config: `data.train.yaml` (auto-generated)
- Output: `runs/detect/mbg_yolo11x/weights/best.pt`

```bash
python train_yolo.py --epochs 50 --fraction 1.0 --batch 8
```

---

## 7. Hyperparameter Tuning

**Implementasi:** `notebooks/train_kaggle.ipynb` – Cell 5

- Menggunakan `model.tune()` dari ultralytics (Ray Tune backend)
- 30 trial iterasi dengan epoch singkat (10 epoch/trial)
- Parameter yang dioptimalkan: `lr0`, `lrf`, `momentum`, `weight_decay`, `warmup_epochs`, dll
- Hasil disimpan ke `/kaggle/working/best_hyperparams.yaml`
- Best params otomatis dimasukkan ke training final

```python
# Toggle di notebook:
RUN_TUNING = True   # aktifkan tuning
RUN_TUNING = False  # skip, gunakan default
```

---

## 8. Object Detection

**Implementasi:** `src/inference.py`

Fungsi utama: `run_yolo_inference_with_options()`

- Inferensi YOLO11x pada gambar input
- **High-recall mode**: deteksi tahap kedua dengan `augment=True` + confidence rendah untuk menangkap objek yang terlewat (rescue stage)
- Threshold yang dapat dikonfigurasi via sidebar: `conf`, `rescue_conf`, `iou`

Output: `List[Detection]` dengan `bbox_xyxy`, `class_name`, `confidence`, `area_ratio`

---

## 9. Segmentation

**Implementasi:** `src/segmentation.py`

Algoritma: **GrabCut (OpenCV)** — dipilih karena:
- Tidak memerlukan model atau data anotasi tambahan
- Menghasilkan pixel-level foreground mask dari bbox YOLO
- Tersedia via `opencv-python` yang sudah ada di dependencies

Fungsi utama: `refine_detections_with_masks(image, detections)`

1. `grabcut_segment()` — jalankan GrabCut dalam region bbox → binary mask
2. `mask_area_ratio()` — hitung rasio area mask (lebih akurat dari area bbox)
3. `mask_to_polygon()` — ekstrak kontur terbesar untuk overlay visualisasi
4. Update `Detection.area_ratio` dan `Detection.mask_polygon`

**Visualisasi:** `draw_masks_overlay()` di `src/visualization.py` — render polygon semi-transparan (α=0.40) per kelas.

> **Catatan:** Segmentasi diaktifkan via checkbox di sidebar app (default: off karena ~0.5 dtk/objek).

---

## 10. Portion Estimation

**Implementasi:** `src/nutrition.py` — `estimate_grams()`

Formula:
```
gram = BASE_GRAMS[kelas] × (area_ratio / BASE_AREA_RATIO[kelas]) × scale_factor
```

- `area_ratio`: dari mask GrabCut (jika segmentasi aktif) atau bbox (default)
- `BASE_GRAMS` dan `BASE_AREA_RATIO` dikonfigurasi di `src/config.py`
- `scale_factor`: slider di sidebar (0.5–1.8) untuk menyesuaikan ukuran porsi nyata
- Ratio factor di-clamp ke `[0.4, 2.5]` untuk mencegah estimasi ekstrem

---

## 11. Nutrition Analysis

**Implementasi:** `src/nutrition.py` — `compute_nutrition()`, `src/visualization.py` — `generate_llm_style_summary()`

Kalkulasi:
```
kalori   = NUTRITION_PER_100G[kelas]['kalori_kcal']   × (gram / 100)
protein  = NUTRITION_PER_100G[kelas]['protein_g']     × (gram / 100)
...
```

Output:
- DataFrame detail per objek (gram, kalori, protein, karbo, lemak, serat)
- Totals agregat
- Ringkasan naratif (LLM-style) dengan penilaian energi, protein, serat

Data gizi referensi (`NUTRITION_PER_100G`) dapat diubah di `src/config.py`.
