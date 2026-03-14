# Active Learning Workflow (MBG)

Gunakan alur ini untuk meningkatkan akurasi model secara bertahap:

## 1) Jalankan App
```bash
streamlit run app.py
```

## 2) Koreksi Label di UI
- Upload gambar MBG baru.
- Jika ada prediksi salah, ubah kelas tiap objek di bagian **Koreksi Label Objek**.
- Klik tombol **Simpan Koreksi**.

File hasil:
- `corrections/manual_corrections.csv`

## 3) Bangun Manifest Relabel
```bash
python tools/build_relabel_manifest.py
```

File hasil:
- `corrections/relabel_manifest.csv`

Catatan:
- Baris `can_apply_direct=True` bisa diterapkan otomatis ke label dataset mode (`train/valid/test`).
- Baris lainnya perlu relabel manual di tools anotasi (Roboflow/CVAT/Label Studio).

## 4) Terapkan Koreksi Otomatis ke Label Dataset
```bash
python tools/apply_corrections_to_dataset.py
```

## 5) Retrain Model
```bash
python train_yolo.py --epochs 10 --fraction 1.0 --batch 8 --name mbg_yolov8_iter1
```

## 6) Gunakan Model Baru di App
- Set path model ke:
  - `runs/detect/mbg_yolov8_iter1/weights/best.pt`

## Rekomendasi Kelas
Agar akurasi stabil, konsistenkan kelas objek:
- `buah`
- `lauk`
- `makanan_pokok`
- `sayur`

Jika ingin menambah `susu` sebagai kelas native model, update `data.yaml` (`nc`, `names`) dan relabel dataset untuk kelas `susu` sebelum retrain.
