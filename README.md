<<<<<<< HEAD
# 🍱 MBG Food Detection & Nutrition Analyzer

Aplikasi **Streamlit** untuk mendeteksi dan menganalisis komponen makanan pada program **Makan Bergizi Gratis (MBG)** menggunakan **YOLOv11** dan **LLM Vision (Gemini/GPT)**.

---

## ✨ Fitur Utama

### 🔍 Deteksi 5 Kategori Makanan
Model YOLO terlatih mendeteksi komponen makanan MBG:

| Kategori | Contoh |
|---|---|
| **Buah** | Jeruk, pisang, apel, melon, semangka |
| **Lauk** | Ayam goreng, ikan, telur, tempe, tahu, nugget |
| **Makanan Pokok** | Nasi putih, nasi goreng, mie, roti, kentang |
| **Sayur** | Kangkung, bayam, sop sayur, capcay, tumis |
| **Susu** | Susu kotak UHT, susu botol |

### 🧠 Dual AI System
- **YOLO** — Lokalisasi objek (bounding box) secara real-time
- **LLM Vision** — Klasifikasi cerdas menggunakan Gemini/GPT via OpenRouter API
  - **Mode Primary**: LLM menentukan kelas setiap objek (akurasi lebih tinggi)
  - **Mode Verifikasi**: LLM memvalidasi label YOLO (lebih cepat)
  - **Mode Fallback**: Jika YOLO gagal, LLM analisis gambar penuh

### 📊 Estimasi Gizi Otomatis
- Kalori (kcal), Protein (g), Karbohidrat (g), Lemak (g), Serat (g)
- Estimasi berat (gram) berdasarkan proporsi area pada gambar
- Faktor skala porsi yang dapat disesuaikan
- Analisis naratif otomatis tentang kecukupan gizi

### 🔧 Fitur Tambahan
- **Filter Tray 5 Slot** — Membatasi 1 objek per kompartemen tray MBG
- **Koreksi Semantik Tray** — Auto-koreksi berdasarkan posisi slot standar MBG
- **Auto Koreksi Telur** — Mencegah telur salah terdeteksi sebagai buah
- **Rescue Missing Objects** — Deteksi ulang objek yang terlewat (high recall mode)
- **Koreksi Label Manual** — Edit label per objek langsung di UI untuk retraining
- **2 Mode Operasi**:
  - **Mode Dataset** — Validasi menggunakan gambar berlabel dari dataset
  - **Mode Upload** — Upload gambar baru untuk deteksi real-time

---

## 📁 Struktur Project

```
MBG punyaku/
├── app.py                 # Aplikasi Streamlit utama
├── best perbaikan.pt      # Model YOLO terlatih (5 kelas)
├── data.yaml              # Konfigurasi dataset YOLO
├── requirements.txt       # Dependencies Python
├── corrections/           # Hasil koreksi label manual (CSV)
├── train/images/          # Dataset training
├── valid/images/          # Dataset validasi
├── test/images/           # Dataset testing
└── .venv/                 # Virtual environment
```

---

## 🚀 Instalasi & Menjalankan

### 1. Clone / Download Project

```bash
cd "MBG punyaku"
```

### 2. Buat Virtual Environment

```bash
python -m venv .venv
```

### 3. Aktivasi Virtual Environment

**Windows:**
```bash
.venv\Scripts\activate
```

**macOS/Linux:**
```bash
source .venv/bin/activate
```

### 4. Install Dependencies

=======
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
>>>>>>> c9ae6ffe6fd336108a2991dd70af04a01eb5631e
```bash
pip install -r requirements.txt
```

<<<<<<< HEAD
### 5. Jalankan Aplikasi

=======
### 2. Jalankan Aplikasi
>>>>>>> c9ae6ffe6fd336108a2991dd70af04a01eb5631e
```bash
streamlit run app.py
```

<<<<<<< HEAD
Aplikasi akan terbuka di browser pada `http://localhost:8501`.

---

## ⚙️ Konfigurasi Sidebar

| Pengaturan | Default | Deskripsi |
|---|---|---|
| Faktor Skala Porsi | 1.0 | Sesuaikan jika porsi lebih besar/kecil dari standar |
| Confidence Threshold | 0.25 | Batas minimum confidence YOLO |
| Mode Tangkap Objek Hilang | ✅ On | Deteksi tahap kedua untuk menangkap objek terlewat |
| Rescue Confidence | 0.12 | Confidence pada tahap rescue |
| Min Confidence Pasca-filter | 0.35 | Filter tambahan box low-confidence |
| Filter Tray 5 Slot | ✅ On | Maksimal 1 objek per slot tray |
| Koreksi Semantik Tray | ✅ On | Koreksi kelas berdasarkan posisi slot |
| Auto Koreksi Telur | ✅ On | Fix telur salah terdeteksi sebagai buah |
| LLM Classifier Utama | ✅ On | LLM menentukan kelas (akurasi tinggi) |
| Verifikasi LLM | ❌ Off | Mode ringan, hanya verifikasi label YOLO |

---

## 🔑 LLM Vision (OpenRouter API)

Aplikasi menggunakan **OpenRouter API** untuk mengakses model LLM Vision.

### Model yang Didukung
- `google/gemini-2.0-flash-001` *(default, tercepat & termurah)*
- `google/gemini-2.5-flash-preview`
- `openai/gpt-4o-mini`
- `openai/gpt-4o`

### Cara Mendapatkan API Key
1. Daftar di [openrouter.ai](https://openrouter.ai)
2. Buat API key baru
3. Masukkan key di sidebar aplikasi

---

## 📋 Requirements

```
streamlit>=1.33.0
ultralytics>=8.3.0
pandas>=2.2.0
Pillow>=10.0.0
PyYAML>=6.0.1
opencv-python>=4.10.0
requests>=2.31.0
```

---

## 📊 Dataset

Dataset berasal dari [Roboflow](https://universe.roboflow.com/destiiii/mbg-object-detection-2/dataset/1) dengan format YOLO, terdiri dari 5 kelas: `buah`, `lauk`, `makanan_pokok`, `sayur`, `susu`.

- **Format label**: YOLO TXT (`class_id cx cy w h`)
- **Lisensi dataset**: CC BY 4.0

---

## 🛠️ Teknologi

- **[Streamlit](https://streamlit.io/)** — Web UI framework
- **[YOLOv11 (Ultralytics)](https://docs.ultralytics.com/)** — Object detection model
- **[OpenRouter](https://openrouter.ai/)** — LLM Vision API gateway
- **[Pillow](https://pillow.readthedocs.io/)** — Image processing
- **[Pandas](https://pandas.pydata.org/)** — Data analysis

---

## 📝 Lisensi

Dataset dilisensikan di bawah **CC BY 4.0**. Kode aplikasi bersifat pribadi.
=======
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
>>>>>>> c9ae6ffe6fd336108a2991dd70af04a01eb5631e
