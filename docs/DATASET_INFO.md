# Dataset Information — MBG Nutrisi Vision

## Source

| Item | Detail |
|---|---|
| **Platform** | [Roboflow Universe](https://universe.roboflow.com/destiiii/mbg-object-detection-2/dataset/1) |
| **Workspace** | destiiii |
| **Project** | mbg-object-detection-2 v1 |
| **License** | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |

---

## Statistics

| Item | Detail |
|---|---|
| **Total Gambar** | 2,429 |
| **Format Anotasi** | YOLOv8 bounding box (`.txt`) |
| **Jumlah Kelas** | 5 |

### Split Dataset

| Split | Folder | Keterangan |
|---|---|---|
| Train | `train/images/` | Data training utama |
| Validation | `valid/images/` | Evaluasi selama training |
| Test | `test/images/` | Evaluasi akhir (hold-out) |

---

## Kelas

| ID | Nama | Deskripsi | Contoh |
|---|---|---|---|
| 0 | `buah` | Buah-buahan segar | Jeruk, pisang, apel, melon, semangka, pepaya |
| 1 | `lauk` | Protein hewani/nabati | Ayam goreng, ikan, telur, tempe, tahu, nugget |
| 2 | `makanan_pokok` | Karbohidrat utama | Nasi putih, nasi goreng, mie, roti, kentang |
| 3 | `sayur` | Sayuran masakan | Kangkung, bayam, sop sayur, capcay, tumis buncis |
| 4 | `susu` | Minuman susu kemasan | Susu kotak UHT, susu botol |

> **Catatan:** Kelas `susu` (ID 4) ditambahkan pada versi model yang digunakan project ini
> (`best perbaikan.pt`). Dataset Roboflow asal hanya memiliki 4 kelas (`nc: 4`).
> Jika melakukan training ulang dari dataset Roboflow, pastikan `data.yaml` menggunakan
> `nc: 5` dan label untuk kelas `susu` sudah dianotasi.

---

## Pre-processing

| Langkah | Detail |
|---|---|
| **Auto-orient** | Koreksi orientasi piksel berdasarkan EXIF (EXIF stripping) |
| **Resize** | 640×640 piksel (Stretch) |
| **Normalisasi** | Dilakukan otomatis oleh ultralytics saat training |

---

## Augmentasi (3 versi per gambar sumber)

| Jenis | Parameter |
|---|---|
| Horizontal flip | 50% probabilitas |
| Vertical flip | 50% probabilitas |
| Rotasi 90° | Equal probability: none / clockwise / counter-clockwise |
| Random crop | 0–20% dari gambar |
| Rotasi acak | −15° hingga +15° |
| Shear acak | −10° hingga +10° (horizontal & vertikal) |
| Kecerahan acak | ±15% |
| Exposure acak | ±10% |
| Gaussian blur | 0–2.5 piksel |
| Salt & pepper noise | 0.1% piksel |

Selain augmentasi Roboflow di atas, YOLO11x juga menerapkan augmentasi built-in
selama training (mosaic, mixup, HSV jitter, dll).

---

## Format Label YOLO

Setiap gambar memiliki file label `.txt` yang bersesuaian di folder `labels/`:

```
<class_id> <cx> <cy> <width> <height>
```

Semua nilai koordinat dinormalisasi terhadap dimensi gambar (0.0–1.0).

Contoh:
```
2 0.512 0.483 0.310 0.421
1 0.221 0.318 0.198 0.265
4 0.784 0.201 0.185 0.320
```

---

## Cara Mendapatkan Dataset

Dataset dapat diunduh langsung dari Roboflow:

```python
from roboflow import Roboflow

rf = Roboflow(api_key="YOUR_ROBOFLOW_API_KEY")
project = rf.workspace("destiiii").project("mbg-object-detection-2")
dataset = project.version(1).download("yolov8")
```

Atau via Roboflow CLI:
```bash
pip install roboflow
roboflow download -w destiiii -p mbg-object-detection-2 -v 1 -f yolov8
```

Letakkan hasil download ke folder `train/`, `valid/`, `test/` di root project.

---

## Catatan Kualitas Data

- Gambar diambil dari berbagai kondisi pencahayaan dan sudut pandang tray MBG
- Beberapa gambar memiliki bayangan atau tumpang tindih antar komponen
- Kelas `susu` memiliki variasi kemasan yang cukup besar (kotak, botol, warna berbeda)
- Disarankan menambah data koreksi via fitur **Active Learning** di app
  untuk kelas yang memiliki akurasi rendah
- Lihat [ACTIVE_LEARNING.md](ACTIVE_LEARNING.md) untuk panduan lengkap