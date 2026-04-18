# 🍱 MBG Food Detection & Nutrition Analyzer

Aplikasi AI untuk **mendeteksi komponen makanan** dan **menganalisis kandungan gizi** pada porsi program **Makan Bergizi Gratis (MBG)** menggunakan **YOLO11x** dan **LLM Vision (Gemini/GPT via OpenRouter)**.

Project ini memiliki **dua mode deployment** yang dapat dipilih sesuai kebutuhan:

| Mode | Entry Point | Deskripsi |
|---|---|---|
| **Streamlit App** | `app.py` | UI desktop/browser berbasis Streamlit, all-in-one |
| **FastAPI + PWA** | `backend/main.py` + `frontend/` | REST API + Progressive Web App, mobile-friendly |

---

## ✨ Fitur Utama

### 🔍 Deteksi 5 Kategori Makanan

Model YOLO11x terlatih mendeteksi komponen makanan MBG:

| Kategori | Contoh |
|---|---|
| `buah` | Jeruk, pisang, apel, melon, semangka, pepaya |
| `lauk` | Ayam goreng, ikan, telur, tempe, tahu, nugget |
| `makanan_pokok` | Nasi putih, nasi goreng, mie, roti, kentang |
| `sayur` | Kangkung, bayam, sop sayur, capcay, tumis buncis |
| `susu` | Susu kotak UHT, susu botol kemasan |

### 🧠 Dual AI System

- **YOLO11x** — Lokalisasi objek (bounding box) secara real-time
- **LLM Vision** — Klasifikasi akurat via OpenRouter API (Gemini / GPT-4o)
  - **Mode Primary** — LLM menentukan kelas setiap objek (akurasi tinggi)
  - **Mode Verifikasi** — LLM memvalidasi label YOLO (lebih cepat)
  - **Mode Fallback** — Jika YOLO tidak mendeteksi, LLM analisis gambar penuh

### 📊 Estimasi Gizi Otomatis

- Kalori (kcal), Protein (g), Karbohidrat (g), Lemak (g), Serat (g)
- Estimasi berat (gram) berdasarkan proporsi area bbox pada gambar
- Faktor skala porsi yang dapat disesuaikan (sidebar)
- Analisis naratif otomatis tentang kecukupan gizi

### 🔧 Smart Post-processing

- **Filter Tray 5 Slot** — Maksimal 1 objek per kompartemen tray MBG
- **Koreksi Semantik Tray** — Auto-koreksi label berdasarkan posisi slot standar MBG
- **Auto Koreksi Telur** — Mencegah telur salah terdeteksi sebagai buah
- **High-Recall Mode** — Deteksi tahap kedua untuk menangkap objek yang terlewat
- **Segmentasi GrabCut** — Pixel-level mask dari bbox untuk estimasi porsi lebih akurat *(src/ pipeline)*
- **Koreksi Label Manual** — Edit label per objek langsung di UI untuk active learning

---

## 🌐 Frontend

- URL frontend (deploy): [https://mymbg.zenx.my.id/](https://mymbg.zenx.my.id/)
- Source code frontend ada di branch: `frontend`

## 🔄 Pipeline Sistem

```mermaid
flowchart TD
    A["📷 Dataset Collection\nRoboflow — 2,429 gambar, 5 kelas"]
    B["🧹 Data Cleaning\nFilter duplikat, label invalid"]
    C["🖼️ Image Preprocessing\nResize 640×640, auto-orient"]
    D["🔀 Data Augmentation\nFlip, rotate, shear, blur, noise"]
    E["🏷️ Bounding Box Annotation\nYOLO format via Roboflow"]
    F["🚀 YOLO Training\nYOLO11x pretrained (train_yolo.py / Kaggle)"]
    G["⚙️ Hyperparameter Tuning\nmodel.tune() — Ray Tune"]
    H["🔍 Object Detection\nInferensi YOLO11x + high-recall mode"]
    I["🧠 LLM Classification\nOpenRouter API — Gemini/GPT-4o"]
    J["⚖️ Portion Estimation\nEstimasi gram via area ratio"]
    K["🥗 Nutrition Analysis\nKalori, protein, karbo, lemak, serat"]

    A --> B --> C --> D --> E --> F --> G --> H --> I --> J --> K
```

---

## 📂 Struktur Project (lengkap)

```
mbg-nutrisi-vision/
│
├── app.py                    # 🖥️  Streamlit UI — entry point utama (all-in-one)
├── train_yolo.py             # 🚀  Script training YOLO11x lokal
├── requirements.txt          # 📦  Semua dependencies Python
├── data.yaml                 # ⚙️  Dataset config YOLO (kelas & split paths)
├── best perbaikan.pt         # 🤖  Model YOLO11x terlatih (5 kelas)
├── .env.example              # 📋  Template environment variables (aman di-commit)
├── .env                      # 🔒  Environment variables lokal (di-gitignore)
│
├── backend/                  # 🔌  FastAPI REST API
│   ├── __init__.py
│   ├── main.py               #     Entry point FastAPI + static file serving
│   ├── detector.py           #     YOLO inference, post-processing, drawing
│   ├── llm_service.py        #     OpenRouter LLM Vision calls
│   ├── models.py             #     Detection dataclass
│   └── nutrition.py          #     Gram estimation & nutrition calc
│
├── frontend/                 # 🌐  Progressive Web App (PWA)
│   ├── index.html            #     Single-page app (Tailwind CSS + Material Design)
│   ├── manifest.json         #     PWA manifest (installable)
│   ├── sw.js                 #     Service Worker (offline-capable)
│   ├── css/style.css         #     Custom styles
│   └── js/
│       ├── app.js            #     Main UI logic
│       ├── api.js            #     Fetch wrapper ke FastAPI
│       ├── camera.js         #     Kamera native (mobile)
│       └── charts.js         #     Chart.js visualisasi gizi
│
├── src/                      # 📦  Modular logic package (dipakai train_yolo.py & notebook)
│   ├── __init__.py
│   ├── config.py             #     Constants, paths, Kaggle env detection
│   ├── models.py             #     Detection dataclass + mask_polygon (GrabCut)
│   ├── heuristics.py         #     Color/shape heuristics (telur, susu, buah)
│   ├── postprocessing.py     #     Slot filter, NMS, semantic correction
│   ├── dataset.py            #     Dataset I/O, label parsing, hash matching
│   ├── inference.py          #     YOLO inference wrappers (+ high-recall)
│   ├── segmentation.py       #     GrabCut pixel-level segmentation
│   ├── nutrition.py          #     Gram estimation & nutrition calc
│   ├── visualization.py      #     Bbox/mask drawing & narrative summary
│   └── corrections.py        #     Active learning CSV corrections
│
├── docs/                     # 📖  Dokumentasi teknis
│   ├── PIPELINE.md           #     Detail setiap tahap pipeline
│   ├── ACTIVE_LEARNING.md    #     Workflow active learning & retraining
│   └── DATASET_INFO.md       #     Dataset provenance & statistik
│
├── notebooks/
│   └── train_kaggle.ipynb    # ☁️  Training YOLO11x + hyperparameter tuning (Kaggle GPU)
│
├── corrections/              # 📝  Hasil koreksi label manual (CSV) — gitignored
├── train/ valid/ test/       # 🗄️  Dataset splits — gitignored
└── runs/                     # 📊  Training output — gitignored
```

---

## 🚀 Quick Start

### Prasyarat

- Python 3.10+
- (Opsional) GPU NVIDIA dengan CUDA untuk training

### 1. Clone Repository

```bash
git clone <repo-url>
cd mbg-nutrisi-vision
```

### 2. Buat & Aktifkan Virtual Environment

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Konfigurasi Environment Variables

Salin template `.env.example` ke `.env` dan isi nilainya:

```bash
cp .env.example .env
```

Kemudian edit `.env` sesuai kebutuhan:

```env
# Wajib diisi untuk fitur LLM Vision
OPENROUTER_API_KEY=sk-or-v1-...

# Opsional — sesuaikan jika perlu
LLM_MODEL=google/gemini-2.0-flash-001
APP_HOST=0.0.0.0
APP_PORT=8000
```

> **Catatan:** File `.env` sudah ada di `.gitignore` dan **tidak akan ikut ter-commit**.
> File `.env.example` aman untuk di-commit sebagai template tim.

---

## 🖥️ Menjalankan — Mode Streamlit

Mode paling mudah. Semua fitur (YOLO + LLM + analisis gizi) ada dalam satu file.

```bash
streamlit run app.py
```

Buka browser di `http://localhost:8501`.

---

## 🌐 Menjalankan — Mode FastAPI + PWA

Mode ini menggunakan arsitektur client-server. Backend FastAPI melayani sekaligus frontend PWA.

```bash
uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
```

Atau langsung lewat `main.py` (host & port dibaca dari `.env`):

```bash
python -m backend.main
```

Buka browser di `http://localhost:8000`.

| Endpoint | Deskripsi |
|---|---|
| `GET /` | Frontend PWA |
| `GET /api/config` | Konfigurasi default app |
| `POST /api/detect` | Deteksi makanan + analisis gizi |
| `POST /api/correct` | Simpan koreksi label |
| `GET /api/health` | Health check |
| `GET /api/docs` | Swagger UI *(hanya jika `APP_DEBUG=True`)* |

> **Catatan:** Frontend PWA bisa diinstall sebagai aplikasi di HP Android/iOS melalui menu browser "Add to Home Screen".

---

## ⚙️ Konfigurasi Sidebar (Streamlit)

| Pengaturan | Default | Deskripsi |
|---|---|---|
| Faktor Skala Porsi | 1.0 | Sesuaikan jika porsi lebih besar/kecil dari standar |
| Confidence Threshold | 0.25 | Batas minimum confidence YOLO |
| Mode Tangkap Objek Hilang | ✅ On | Deteksi tahap kedua (high-recall + augment) |
| Rescue Confidence | 0.12 | Confidence threshold pada tahap rescue |
| Min Confidence Pasca-filter | 0.35 | Filter tambahan box low-confidence |
| Filter Tray 5 Slot | ✅ On | Maksimal 1 objek per slot tray |
| Koreksi Semantik Tray | ✅ On | Koreksi kelas berdasarkan posisi slot |
| Auto Koreksi Telur | ✅ On | Fix telur yang salah terdeteksi sebagai buah |
| LLM Classifier Utama | ✅ On | LLM menentukan kelas setiap objek |
| Verifikasi LLM | ❌ Off | Mode ringan — hanya verifikasi label YOLO |

---

## ⚙️ Konfigurasi `.env` Lengkap

Semua variabel yang tersedia ada di `.env.example`. Berikut ringkasannya:

| Variabel | Default | Deskripsi |
|---|---|---|
| `OPENROUTER_API_KEY` | *(kosong)* | API key OpenRouter untuk LLM Vision — **wajib untuk fitur LLM** |
| `LLM_MODEL` | `google/gemini-2.0-flash-001` | Model LLM default |
| `ROBOFLOW_API_KEY` | *(kosong)* | API key Roboflow untuk download dataset |
| `APP_HOST` | `0.0.0.0` | Host FastAPI server |
| `APP_PORT` | `8000` | Port FastAPI server |
| `APP_DEBUG` | `true` | Aktifkan auto-reload & Swagger UI |
| `CORS_ORIGINS` | `*` | Origins yang diizinkan (pisah koma untuk multiple) |
| `STREAMLIT_SERVER_PORT` | `8501` | Port Streamlit |
| `STREAMLIT_PAGE_TITLE` | `MBG Nutrition Analyzer` | Judul tab browser |
| `MODEL_WEIGHTS_PATH` | `best perbaikan.pt` | Path file model YOLO `.pt` |
| `YOLO_CONFIDENCE` | `0.25` | Confidence threshold default |
| `YOLO_RESCUE_CONF` | `0.12` | Confidence untuk high-recall pass |
| `YOLO_MIN_CONF_POST` | `0.35` | Min confidence pasca post-processing |
| `YOLO_HIGH_RECALL` | `true` | Aktifkan high-recall mode secara default |
| `PORTION_SCALE_FACTOR` | `1.0` | Faktor skala porsi default |
| `CORRECTIONS_DIR` | `corrections` | Folder penyimpanan koreksi label |
| `PRODUCTION` | `false` | Mode production (nonaktifkan debug) |

---

## 🔑 LLM Vision (OpenRouter API)

API key dapat diisi via `.env` (direkomendasikan) atau langsung di sidebar/UI.

### Model yang Didukung

| Model | Kecepatan | Akurasi | Biaya |
|---|---|---|---|
| `google/gemini-2.0-flash-001` | ⚡ Tercepat | ✅ Baik | 💚 Termurah |
| `google/gemini-2.5-flash-preview` | ⚡ Cepat | ✅✅ Lebih baik | 💛 Sedang |
| `openai/gpt-4o-mini` | 🔄 Sedang | ✅✅ Baik | 💛 Sedang |
| `openai/gpt-4o` | 🐢 Lambat | ✅✅✅ Terbaik | 🔴 Mahal |

### Cara Mendapatkan API Key

1. Daftar di [openrouter.ai](https://openrouter.ai)
2. Buat API key baru di dashboard
3. Set sebagai environment variable (opsional, lebih aman):

```bash
# Windows
set OPENROUTER_API_KEY=sk-or-v1-...

# macOS / Linux
export OPENROUTER_API_KEY=sk-or-v1-...
```

Atau masukkan langsung di kolom input pada sidebar/UI.

> Jika `OPENROUTER_API_KEY` sudah diisi di `.env`, sidebar Streamlit akan otomatis
> menggunakannya sebagai nilai awal — tidak perlu input ulang setiap kali membuka app.

---

## 🏋️ Training Model

### Training Lokal (CPU/GPU)

```bash
python train_yolo.py --epochs 50 --fraction 1.0 --batch 8
```

Opsi lengkap:

```bash
python train_yolo.py --help
```

| Argumen | Default | Deskripsi |
|---|---|---|
| `--epochs` | 5 | Jumlah epoch training |
| `--imgsz` | 640 | Ukuran input gambar (px) |
| `--batch` | 8 | Batch size |
| `--fraction` | 0.2 | Proporsi data yang dipakai (0.0–1.0) |
| `--name` | `mbg_yolo11x` | Nama eksperimen (folder output) |

Model tersimpan di:
```
runs/detect/mbg_yolo11x/weights/best.pt
```

### Training di Kaggle (GPU Gratis)

Gunakan notebook [`notebooks/train_kaggle.ipynb`](notebooks/train_kaggle.ipynb):

1. Upload ke [kaggle.com/kernels/new](https://kaggle.com/kernels/new)
2. Aktifkan GPU: *Settings → Accelerator → GPU T4*
3. Tambahkan Roboflow API key sebagai **Kaggle Secret** → `ROBOFLOW_API_KEY`
4. *(Opsional)* Set `RUN_TUNING = True` di Cell 5 untuk hyperparameter tuning otomatis
5. **Run All** → unduh `best.pt` dari panel **Output**
6. Letakkan `best.pt` di root project atau path custom via sidebar

---

## 📊 Dataset

| Item | Detail |
|---|---|
| **Sumber** | [Roboflow Universe — mbg-object-detection-2](https://universe.roboflow.com/destiiii/mbg-object-detection-2/dataset/1) |
| **Total Gambar** | 2,429 |
| **Kelas** | `buah`, `lauk`, `makanan_pokok`, `sayur`, `susu` |
| **Format Anotasi** | YOLO v8 bounding box (`.txt`) |
| **Preprocessing** | Auto-orient + resize 640×640 |
| **Augmentasi** | 3 versi/gambar — flip, rotate, shear, blur, noise |
| **Lisensi** | CC BY 4.0 |

---

## 📦 Dependencies

```
streamlit>=1.33.0
ultralytics>=8.3.0
pandas>=2.2.0
Pillow>=10.0.0
PyYAML>=6.0.1
opencv-python>=4.10.0
requests>=2.31.0
fastapi>=0.115.0
uvicorn[standard]>=0.32.0
python-multipart>=0.0.12
python-dotenv>=1.0.0
```

---

## 🛠️ Tech Stack

| Layer | Teknologi |
|---|---|
| **Streamlit UI** | [Streamlit](https://streamlit.io/) ≥ 1.33 |
| **Web UI (PWA)** | HTML + [Tailwind CSS](https://tailwindcss.com/) + Material Symbols |
| **REST API** | [FastAPI](https://fastapi.tiangolo.com/) + Uvicorn |
| **Object Detection** | [YOLO11x](https://docs.ultralytics.com/) (ultralytics ≥ 8.3) |
| **Segmentation** | OpenCV GrabCut (`opencv-python` ≥ 4.10) |
| **LLM Vision** | [OpenRouter](https://openrouter.ai/) — Gemini / GPT-4o |
| **Charts** | [Chart.js](https://www.chartjs.org/) |
| **Data** | Pandas, NumPy, Pillow, PyYAML |

---

## 📖 Dokumentasi Tambahan

| Dokumen | Isi |
|---|---|
| [docs/PIPELINE.md](docs/PIPELINE.md) | Penjelasan teknis detail setiap tahap pipeline |
| [docs/ACTIVE_LEARNING.md](docs/ACTIVE_LEARNING.md) | Workflow koreksi label → retrain model |
| [docs/DATASET_INFO.md](docs/DATASET_INFO.md) | Statistik & provenance dataset |

---

## ⚠️ Catatan Penting

- Estimasi gram dan gizi bersifat **pendekatan** berdasarkan proporsi area visual, bukan pengukuran lab.
- Nilai `BASE_GRAMS`, `BASE_AREA_RATIO`, dan `NUTRITION_PER_100G` dapat diubah di:
  - `src/config.py` — untuk pipeline `src/` dan `train_yolo.py`
  - Langsung di `app.py` (konstanta di bagian atas file) — untuk Streamlit app
- GrabCut segmentation tersedia di pipeline `src/` (digunakan saat `use_grabcut_seg=True`).
- Model default (`best perbaikan.pt`) adalah model YOLO11x yang sudah dilatih dengan 5 kelas MBG.
- Jika training ulang, letakkan `best.pt` hasil training di root project atau isi path-nya di sidebar (atau via `MODEL_WEIGHTS_PATH` di `.env`).
- **Jangan pernah commit file `.env`** — hanya `.env.example` yang boleh masuk ke Git.
- Di environment production, set `APP_DEBUG=false` dan ganti `CORS_ORIGINS` dengan domain spesifik.

---

## 📄 Lisensi

| Komponen | Lisensi |
|---|---|
| Kode aplikasi | Pribadi / belum dipublikasikan |
| Model YOLO11x (ultralytics) | [AGPL-3.0](https://github.com/ultralytics/ultralytics/blob/main/LICENSE) |
| Dataset (Roboflow) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
```

Sekarang saya juga perlu memperbaiki file lain yang masih punya conflict marker: `data.yaml` dan `.gitignore`.