# Active Learning Workflow — MBG Nutrisi Vision

Gunakan alur ini untuk meningkatkan akurasi model secara bertahap setelah deployment.

---

## Overview

```
Jalankan App → Temukan Prediksi Salah → Koreksi Label di UI
→ Simpan ke CSV → Retrain YOLO11x → Deploy Model Baru
```

---

## Langkah 1 — Jalankan App & Kumpulkan Prediksi

### Mode Streamlit
```bash
streamlit run app.py
```

### Mode FastAPI + PWA
```bash
uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
```

Upload gambar MBG baru dan jalankan deteksi. Perhatikan prediksi yang salah.

---

## Langkah 2 — Koreksi Label di UI (Streamlit)

1. Setelah deteksi selesai, scroll ke bagian **"Koreksi Label Objek"**
2. Untuk setiap objek yang salah, ubah kelas melalui dropdown
3. Klik tombol **"Simpan Koreksi"**

File hasil tersimpan di:
```
corrections/manual_corrections.csv
```

Format CSV:
```
timestamp, source_label, object_index, class_name, confidence,
x1, y1, x2, y2, image_width, image_height
```

---

## Langkah 3 — Review Koreksi

Buka `corrections/manual_corrections.csv` dan review baris-baris hasil koreksi.

Kolom penting:
| Kolom | Keterangan |
|---|---|
| `source_label` | Nama file gambar sumber |
| `object_index` | Index objek dalam gambar |
| `class_name` | Label yang sudah dikoreksi |
| `x1, y1, x2, y2` | Koordinat bounding box (pixel) |

Koreksi yang cukup sering (≥ 10 gambar per kelas) siap untuk dipakai retrain.

---

## Langkah 4 — Retrain Model

### Lokal (CPU/GPU)
```bash
python train_yolo.py --epochs 30 --fraction 1.0 --batch 8 --name mbg_yolo11x_iter1
```

### Di Kaggle (GPU gratis)
1. Upload `notebooks/train_kaggle.ipynb` ke Kaggle
2. Aktifkan GPU T4
3. Set `RUN_TUNING = False` (cukup fine-tune, tidak perlu tuning ulang)
4. Run All → unduh `best.pt` dari Output

Model baru tersimpan di:
```
runs/detect/mbg_yolo11x_iter1/weights/best.pt
```

---

## Langkah 5 — Deploy Model Baru

### Streamlit App
- Isi path model di sidebar: `runs/detect/mbg_yolo11x_iter1/weights/best.pt`
- Atau ganti `best perbaikan.pt` di root project dengan `best.pt` yang baru

### FastAPI Backend
- Model path dikontrol oleh `DEFAULT_WEIGHTS_PATH` di `backend/detector.py`
- Letakkan `best.pt` di root project dengan nama `best perbaikan.pt`,
  atau ubah `DEFAULT_WEIGHTS_PATH` di `backend/detector.py`

---

## Kelas yang Didukung

| ID | Nama Kelas | Contoh |
|---|---|---|
| 0 | `buah` | Jeruk, pisang, apel, melon, semangka |
| 1 | `lauk` | Ayam goreng, ikan, telur, tempe, tahu |
| 2 | `makanan_pokok` | Nasi putih, nasi goreng, mie, roti, kentang |
| 3 | `sayur` | Kangkung, bayam, sop sayur, capcay |
| 4 | `susu` | Susu kotak UHT, susu botol kemasan |

> Jika menambah atau mengubah kelas, update `nc` dan `names` di `data.yaml`
> serta konstanta `VALID_FOOD_CLASSES` di `app.py` dan `backend/detector.py`.

---

## Konsistensi Label — Panduan Anotasi

Gunakan panduan ini saat mengoreksi label agar konsisten:

| Situasi | Label yang Benar |
|---|---|
| Telur (rebus / dadar / ceplok) | `lauk` |
| Nasi putih | `makanan_pokok` |
| Tempe / tahu goreng | `lauk` |
| Buah utuh / potongan segar | `buah` |
| Sayuran dalam masakan / sup | `sayur` |
| Susu kemasan kotak / botol | `susu` |
| Mie / roti / kentang | `makanan_pokok` |

---

## Tips Meningkatkan Kualitas Data

- Kumpulkan minimal **50 gambar baru per iterasi** sebelum retrain
- Pastikan gambar bervariasi: pencahayaan, sudut pandang, jenis tray yang berbeda
- Prioritaskan koreksi pada kelas yang paling sering salah (cek confidence rendah)
- Gunakan **LLM Primary mode** di sidebar untuk pre-label otomatis sebelum koreksi manual
- Setelah retrain, evaluasi mAP di split `test/` sebelum deploy ke produksi:

```bash
python -c "
from ultralytics import YOLO
model = YOLO('runs/detect/mbg_yolo11x_iter1/weights/best.pt')
metrics = model.val(data='data.yaml', split='test')
print(metrics.box.map)
"
```
