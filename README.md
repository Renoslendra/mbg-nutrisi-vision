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
| **Makanan Pokok** | Nasi putih, nasi goreng, mie, roti |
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

```bash
pip install -r requirements.txt
```

### 5. Jalankan Aplikasi

```bash
streamlit run app.py
```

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
