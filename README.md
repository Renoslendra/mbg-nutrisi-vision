# MBG Nutrition Analyzer

Aplikasi Streamlit untuk **deteksi jenis makanan** pada porsi MBG (Makan Bergizi Gratis) menggunakan **YOLO11x** dan **estimasi kandungan gizi** berbasis segmentasi GrabCut secara otomatis.

## 🔄 Pipeline Sistem

```mermaid
flowchart TD
    A["📷 Dataset Collection\nRoboflow — 2,429 gambar, 4 kelas"]
    B["🧹 Data Cleaning\nFilter duplikat, label invalid (postprocessing.py)"]
    C["🖼️ Image Preprocessing\nResize 640×640, auto-orient (Roboflow)"]
    D["🔀 Data Augmentation\nFlip, rotate, shear, blur, noise (Roboflow + YOLO built-in)"]
    E["🏷️ Bounding Box Annotation\nYOLO format via Roboflow (dataset.py)"]
    F["🚀 YOLO Training\nYOLO11x pretrained (train_yolo.py / Kaggle notebook)"]
    G["⚙️ Hyperparameter Tuning\nmodel.tune() — Ray Tune (Kaggle notebook Cell 5)"]
    H["🔍 Object Detection\nInferensi YOLO11x + high-recall mode (inference.py)"]
    I["✂️ Segmentation\nGrabCut pixel-level mask dari bbox (segmentation.py)"]
    J["⚖️ Portion Estimation\nEstimasi gram via mask area ratio (nutrition.py)"]
    K["🥗 Nutrition Analysis\nKalori, protein, karbo, lemak, serat (nutrition.py)"]

    A --> B --> C --> D --> E --> F --> G --> H --> I --> J --> K
```

Lihat dokumentasi lengkap: [docs/PIPELINE.md](docs/PIPELINE.md)

## ✨ Fitur

| Fitur | Deskripsi |
|---|---|
| **Mode Dataset** | Analisis langsung dari dataset berlabel YOLO (train/valid/test) |
| **Mode Upload + YOLO** | Inferensi gambar baru dengan model `.pt` hasil training |
| **Segmentasi GrabCut** | Pixel-level mask dari bbox untuk estimasi porsi lebih akurat |
| **Estimasi Gizi** | Kalori, protein, karbohidrat, lemak, serat per komponen |
| **Koreksi Label** | Koreksi kelas objek via UI untuk active learning |
| **Smart Post-processing** | Tray slot filter, semantic correction, auto egg fix |
| **Analisis Naratif** | Ringkasan gizi otomatis (LLM-style) |

## 🛠️ Tech Stack

- **UI**: [Streamlit](https://streamlit.io/) ≥ 1.33
- **Object Detection**: [YOLO11x](https://docs.ultralytics.com/) (ultralytics ≥ 8.3)
- **Segmentation**: OpenCV GrabCut (`opencv-python` ≥ 4.10)
- **Data**: Pandas, NumPy, Pillow, PyYAML
- **Dataset**: [Roboflow](https://universe.roboflow.com/destiiii/mbg-object-detection-2) — 2,429 gambar, 4 kelas

## 📂 Struktur Proyek

```
mbg-nutrisi-vision/
├── app.py                    # Streamlit UI entry point
├── train_yolo.py             # Script training YOLO11x (lokal)
├── requirements.txt          # Dependencies
├── data.yaml                 # Dataset config (kelas & split paths)
│
├── src/                      # Modular logic package
│   ├── config.py             # Constants, paths, Kaggle env detection
│   ├── models.py             # Detection dataclass + mask_polygon
│   ├── heuristics.py         # Color/shape crop heuristics
│   ├── postprocessing.py     # Slot filter, NMS, semantic correction
│   ├── dataset.py            # Dataset I/O & label parsing
│   ├── inference.py          # YOLO inference wrappers (+ high-recall)
│   ├── segmentation.py       # GrabCut segmentation pipeline
│   ├── nutrition.py          # Gram estimation & nutrition calc
│   ├── visualization.py      # Bbox/mask drawing & narrative summary
│   └── corrections.py        # Active learning CSV corrections
│
├── docs/                     # Documentation
│   ├── PIPELINE.md           # Detail setiap tahap pipeline
│   ├── ACTIVE_LEARNING.md    # Active learning workflow
│   └── DATASET_INFO.md       # Dataset provenance & stats
│
├── notebooks/
│   └── train_kaggle.ipynb    # Training YOLO11x + hyperparameter tuning (Kaggle GPU)
│
├── train/ valid/ test/       # Dataset splits (gitignored)
├── runs/                     # Training output (gitignored)
└── corrections/              # Correction CSV (gitignored)
```

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Jalankan Aplikasi
```bash
streamlit run app.py
```

### 3. (Opsional) Training Model YOLO11x — Lokal
```bash
python train_yolo.py --epochs 50 --fraction 1.0 --batch 8
```
Model tersimpan di:
```
runs/detect/mbg_yolo11x/weights/best.pt
```

Lihat opsi lengkap:
```bash
python train_yolo.py --help
```

## ☁️ Training di Kaggle (GPU)

Gunakan notebook [`notebooks/train_kaggle.ipynb`](notebooks/train_kaggle.ipynb) untuk training YOLO11x dengan GPU gratis di Kaggle.

**Langkah cepat:**
1. Upload notebook ke [kaggle.com/kernels/new](https://kaggle.com/kernels/new)
2. Aktifkan GPU: *Settings → Accelerator → GPU T4*
3. Tambahkan Roboflow API key sebagai **Kaggle Secret** → `ROBOFLOW_API_KEY`
4. Ganti `REPO_URL` di Cell 2 dengan URL repo kamu
5. *(Opsional)* Set `RUN_TUNING = True` di Cell 5 untuk hyperparameter tuning otomatis
6. Run All → unduh `best.pt` dari panel **Output**
7. Letakkan `best.pt` di: `runs/detect/mbg_yolo11x_kaggle/weights/`

> Model akan otomatis terdeteksi oleh sidebar app Streamlit.

## 📖 Dokumentasi Tambahan

- [Pipeline Lengkap](docs/PIPELINE.md) — penjelasan teknis setiap tahap
- [Active Learning Workflow](docs/ACTIVE_LEARNING.md) — cara meningkatkan akurasi model
- [Dataset Info](docs/DATASET_INFO.md) — statistik dan provenance dataset

## ⚠️ Catatan Penting

- Estimasi gram dan gizi bersifat **pendekatan**, bukan pengukuran lab.
- Ubah `BASE_GRAMS`, `BASE_AREA_RATIO`, dan `NUTRITION_PER_100G` di `src/config.py` agar sesuai standar MBG lokal.
- GrabCut segmentation diaktifkan via checkbox di sidebar (default: **off** untuk kecepatan).

## 📄 License

[GNU General Public License v3.0](LICENSE) — karena menggunakan YOLO11x (AGPL-3.0)

Dataset: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) — Roboflow
