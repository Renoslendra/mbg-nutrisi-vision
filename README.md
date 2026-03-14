# MBG Nutrition Analyzer

Aplikasi Streamlit untuk **deteksi jenis makanan** pada porsi MBG (Makan Bergizi Gratis) menggunakan YOLOv8 dan **estimasi kandungan gizi** secara otomatis.

## ✨ Fitur

| Fitur | Deskripsi |
|---|---|
| **Mode Dataset** | Analisis langsung dari dataset berlabel YOLO (train/valid/test) |
| **Mode Upload + YOLO** | Inferensi gambar baru dengan model `.pt` hasil training |
| **Estimasi Gizi** | Kalori, protein, karbohidrat, lemak, serat per komponen |
| **Koreksi Label** | Koreksi kelas objek via UI untuk active learning |
| **Smart Post-processing** | Tray slot filter, semantic correction, auto egg fix |
| **Analisis Naratif** | Ringkasan gizi otomatis (LLM-style) |

## 🛠️ Tech Stack

- **UI**: [Streamlit](https://streamlit.io/) ≥ 1.33
- **Object Detection**: [YOLOv8](https://docs.ultralytics.com/) (ultralytics ≥ 8.3)
- **Data**: Pandas, NumPy, Pillow, PyYAML
- **Dataset**: [Roboflow](https://universe.roboflow.com/destiiii/mbg-object-detection-2) — 2,429 gambar, 4 kelas

## 📂 Struktur Proyek

```
mbg-nutrisi-vision/
├── app.py                    # Streamlit UI entry point
├── train_yolo.py             # Script training YOLOv8
├── requirements.txt          # Dependencies
├── data.yaml                 # Dataset config (kelas & split paths)
├── yolov8n.pt                # Pre-trained YOLOv8 nano weights
│
├── src/                      # Modular logic package
│   ├── config.py             # Constants & paths
│   ├── models.py             # Detection dataclass
│   ├── heuristics.py         # Color/shape crop heuristics
│   ├── postprocessing.py     # Slot filter, NMS, semantic correction
│   ├── dataset.py            # Dataset I/O & label parsing
│   ├── inference.py          # YOLO inference wrappers
│   ├── nutrition.py          # Gram estimation & nutrition calc
│   ├── visualization.py      # Bbox drawing & narrative summary
│   └── corrections.py        # Active learning CSV corrections
│
├── docs/                     # Documentation
│   ├── ACTIVE_LEARNING.md    # Active learning workflow
│   └── DATASET_INFO.md       # Dataset provenance & stats
│
├── notebooks/
│   └── train_kaggle.ipynb    # Training notebook untuk Kaggle (GPU)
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

### 3. (Opsional) Training Model YOLO
Jika belum punya model `.pt`, jalankan:
```bash
python train_yolo.py --epochs 10 --fraction 1.0
```
Model hasil training akan tersimpan di:
```
runs/detect/mbg_yolov8/weights/best.pt
```

Lihat opsi lengkap:
```bash
python train_yolo.py --help
```

## ☁️ Training di Kaggle (GPU)

Gunakan notebook [`notebooks/train_kaggle.ipynb`](notebooks/train_kaggle.ipynb) untuk training dengan GPU gratis di Kaggle.

**Langkah cepat:**
1. Upload notebook ke [kaggle.com/kernels/new](https://kaggle.com/kernels/new)
2. Aktifkan GPU: *Settings → Accelerator → GPU T4*
3. Tambahkan Roboflow API key sebagai **Kaggle Secret** dengan nama `ROBOFLOW_API_KEY`
4. Ganti `REPO_URL` di Cell 2 dengan URL repo kamu
5. Run All → unduh `best.pt` dari panel **Output**
6. Letakkan `best.pt` di: `runs/detect/mbg_yolov8_kaggle/weights/`

> Model akan otomatis tersedia di aplikasi Streamlit setelah ditempatkan di folder `runs/`.

## 📖 Dokumentasi Tambahan

- [Active Learning Workflow](docs/ACTIVE_LEARNING.md) — cara meningkatkan akurasi model secara iteratif
- [Dataset Info](docs/DATASET_INFO.md) — statistik dan provenance dataset

## ⚠️ Catatan Penting

- Estimasi gram dan gizi bersifat **pendekatan**, bukan pengukuran lab.
- Anda bisa mengubah parameter `BASE_GRAMS`, `BASE_AREA_RATIO`, dan `NUTRITION_PER_100G` di `src/config.py` agar lebih sesuai standar MBG lokal.

## 📄 License

[GNU General Public License v3.0](LICENSE)

Dataset: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) — Roboflow
