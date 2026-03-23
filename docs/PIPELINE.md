# Pipeline MBG Nutrisi Vision

Dokumentasi teknis setiap tahap dalam pipeline deteksi makanan dan analisis gizi MBG.

---

## Overview

```
Dataset Collection → Data Cleaning → Image Preprocessing → Data Augmentation
→ Bounding Box Annotation → YOLO Training → Hyperparameter Tuning
→ Object Detection → LLM Classification → Portion Estimation → Nutrition Analysis
```

---

## 1. Dataset Collection

| Item | Detail |
|---|---|
| **Sumber** | [Roboflow Universe — mbg-object-detection-2](https://universe.roboflow.com/destiiii/mbg-object-detection-2/dataset/1) |
| **Jumlah gambar** | 2,429 |
| **Kelas** | `buah`, `lauk`, `makanan_pokok`, `sayur`, `susu` |
| **Format anotasi** | YOLO v8 (bounding box) |
| **License** | CC BY 4.0 |

---

## 2. Data Cleaning

**Implementasi:** `src/postprocessing.py`, `src/dataset.py`

- Filter deteksi dengan confidence rendah (`min_conf`)
- Non-Maximum Suppression (NMS) untuk menghapus box duplikat (`_bbox_iou`)
- Slot filter tray MBG — maksimal 1 objek per kompartemen (`_slot_id`)
- Semantic correction berdasarkan posisi slot tray
- Heuristic color/shape filtering (`src/heuristics.py`) — telur, susu, buah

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
- Dataset config: `data.train.yaml` (auto-generated dari `data.yaml`)
- Output: `runs/detect/mbg_yolo11x/weights/best.pt`

```bash
python train_yolo.py --epochs 50 --fraction 1.0 --batch 8
```

| Argumen | Default | Keterangan |
|---|---|---|
| `--epochs` | 5 | Jumlah epoch |
| `--imgsz` | 640 | Ukuran input gambar |
| `--batch` | 8 | Batch size |
| `--fraction` | 0.2 | Proporsi dataset yang dipakai |
| `--name` | `mbg_yolo11x` | Nama folder output |

---

## 7. Hyperparameter Tuning

**Implementasi:** `notebooks/train_kaggle.ipynb` — Cell 5

- Menggunakan `model.tune()` dari ultralytics (Ray Tune backend)
- 30 trial iterasi dengan epoch singkat (10 epoch/trial)
- Parameter yang dioptimalkan: `lr0`, `lrf`, `momentum`, `weight_decay`, `warmup_epochs`, dll
- Hasil disimpan ke `/kaggle/working/best_hyperparams.yaml`
- Best params otomatis dimasukkan ke training final

```python
# Toggle di notebook:
RUN_TUNING = True   # aktifkan hyperparameter tuning
RUN_TUNING = False  # skip, gunakan default ultralytics
```

---

## 8. Object Detection

**Implementasi:** `src/inference.py`, `backend/detector.py`, `app.py`

Fungsi utama: `run_yolo_inference_with_options()`

- Inferensi YOLO11x pada gambar input
- **High-recall mode**: deteksi tahap kedua dengan `augment=True` + confidence rendah
  untuk menangkap objek yang terlewat (rescue stage)
- Threshold yang dapat dikonfigurasi via sidebar: `conf`, `rescue_conf`, `iou`
- Post-processing: NMS, slot filter, border filter, heuristic correction

Output: `List[Detection]` dengan `bbox_xyxy`, `class_name`, `confidence`, `area_ratio`

---

## 9. LLM Classification

**Implementasi:** `app.py` (`classify_crop_with_llm`, `reclassify_all_with_llm`), `backend/llm_service.py`

Sistem Dual AI — YOLO untuk **lokalisasi**, LLM untuk **klasifikasi**:

### Mode Primary (default, akurasi tinggi)
1. YOLO menghasilkan bounding box untuk setiap objek
2. Setiap crop dikirim ke LLM Vision (OpenRouter API) untuk diklasifikasi ulang
3. LLM menentukan kelas akhir berdasarkan visual crop + konteks MBG
4. Jika ada kelas yang tidak terdeteksi YOLO, LLM fallback analisis gambar penuh

### Mode Verifikasi (lebih cepat)
1. YOLO menghasilkan bounding box + kelas awal
2. LLM hanya memvalidasi label YOLO — bukan menentukan dari awal
3. Cocok jika model YOLO sudah cukup akurat dan kecepatan diutamakan

### Mode Fallback (tanpa YOLO)
1. Diaktifkan jika YOLO tidak mendeteksi objek apapun
2. LLM menganalisis gambar penuh dan mengidentifikasi semua komponen
3. Bbox sintetis dibuat secara proporsional sebagai placeholder

### Model yang Didukung (via OpenRouter)

| Model | Kecepatan | Akurasi |
|---|---|---|
| `google/gemini-2.0-flash-001` | ⚡ Tercepat | ✅ Baik |
| `google/gemini-2.5-flash-preview` | ⚡ Cepat | ✅✅ Lebih baik |
| `openai/gpt-4o-mini` | 🔄 Sedang | ✅✅ Baik |
| `openai/gpt-4o` | 🐢 Lambat | ✅✅✅ Terbaik |

> **Catatan:** LLM membutuhkan `OPENROUTER_API_KEY`. Set sebagai environment variable
> atau masukkan langsung di sidebar/UI.

---

## 10. Segmentasi GrabCut *(Opsional — src/ pipeline)*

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

**Visualisasi:** `draw_masks_overlay()` di `src/visualization.py` — render polygon
semi-transparan (α=0.40) per kelas.

> **Catatan:** Segmentasi hanya tersedia di pipeline `src/` (belum terintegrasi di
> Streamlit app dan FastAPI backend). Default: **off** karena ~0.5 dtk/objek.

---

## 11. Portion Estimation

**Implementasi:**
- `src/nutrition.py` — `estimate_grams()` *(src/ pipeline)*
- `backend/nutrition.py` — `estimate_grams()` *(FastAPI backend)*
- `app.py` — `estimate_grams()` *(Streamlit app, inline)*

Formula:
```
gram = BASE_GRAMS[kelas] × (area_ratio / BASE_AREA_RATIO[kelas]) × scale_factor
```

- `area_ratio`: dari mask GrabCut (jika segmentasi aktif) atau bbox (default)
- `BASE_GRAMS` dan `BASE_AREA_RATIO` dikonfigurasi di `src/config.py`
- `scale_factor`: slider di sidebar (0.5–1.8) untuk menyesuaikan ukuran porsi nyata
- `ratio_factor` di-clamp ke `[0.4, 2.5]` untuk mencegah estimasi ekstrem

| Kelas | BASE_GRAMS | BASE_AREA_RATIO |
|---|---|---|
| `buah` | 80 g | 0.10 |
| `lauk` | 90 g | 0.12 |
| `makanan_pokok` | 150 g | 0.20 |
| `sayur` | 70 g | 0.12 |
| `susu` | 200 g | 0.10 |

---

## 12. Nutrition Analysis

**Implementasi:**
- `src/nutrition.py` — `compute_nutrition()` *(src/ pipeline)*
- `backend/nutrition.py` — `compute_nutrition()` *(FastAPI backend)*
- `app.py` — `compute_nutrition()` *(Streamlit app, inline)*
- `src/visualization.py` — `generate_llm_style_summary()` *(ringkasan naratif)*

Kalkulasi per objek:
```
kalori   = NUTRITION_PER_100G[kelas]['kalori_kcal']   × (gram / 100)
protein  = NUTRITION_PER_100G[kelas]['protein_g']     × (gram / 100)
karbo    = NUTRITION_PER_100G[kelas]['karbohidrat_g'] × (gram / 100)
lemak    = NUTRITION_PER_100G[kelas]['lemak_g']       × (gram / 100)
serat    = NUTRITION_PER_100G[kelas]['serat_g']       × (gram / 100)
```

Referensi nilai gizi per 100g (`NUTRITION_PER_100G`):

| Kelas | Kalori | Protein | Karbo | Lemak | Serat |
|---|---|---|---|---|---|
| `buah` | 60 kcal | 0.8 g | 15.0 g | 0.2 g | 2.0 g |
| `lauk` | 220 kcal | 18.0 g | 5.0 g | 14.0 g | 0.0 g |
| `makanan_pokok` | 175 kcal | 3.5 g | 38.0 g | 0.3 g | 0.5 g |
| `sayur` | 35 kcal | 2.0 g | 6.0 g | 0.3 g | 2.5 g |
| `susu` | 61 kcal | 3.2 g | 4.8 g | 3.3 g | 0.0 g |

> Nilai-nilai ini dapat diubah di `src/config.py` (pipeline src/) atau langsung di
> konstanta `NUTRITION_PER_100G` di `app.py` (Streamlit) dan `backend/nutrition.py`
> (FastAPI) agar sesuai standar MBG lokal.

Output akhir:
- DataFrame detail per objek (gram, kalori, protein, karbo, lemak, serat)
- Totals agregat seluruh komponen
- Ringkasan naratif otomatis dengan penilaian energi, protein, dan serat