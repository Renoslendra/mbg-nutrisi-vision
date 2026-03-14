# MBG Nutrition Analyzer (Streamlit)

Aplikasi ini membantu:
1. Deteksi jenis makanan pada porsi MBG (YOLOv8).
2. Estimasi kandungan gizi total porsi (kalori, protein, karbohidrat, lemak, serat).

## Fitur
- Mode Dataset: langsung jalan pakai label YOLO yang sudah ada di folder train/valid/test.
- Mode Upload + YOLO: inferensi gambar baru dengan model `.pt` hasil training.
- Ringkasan gizi + tabel detail per objek + analisis naratif (gaya LLM).

## 1) Install Dependensi
```bash
pip install -r requirements.txt
```

## 2) Jalankan Streamlit
```bash
streamlit run app.py
```

## 3) (Opsional) Training Model YOLO
Jika belum punya model `.pt`, jalankan:
```bash
python train_yolo.py
```
Model hasil training akan tersimpan di:
`runs/detect/mbg_yolov8/weights/best.pt`

## Catatan Penting
- Estimasi gram dan gizi bersifat pendekatan, bukan pengukuran lab.
- Anda bisa mengubah parameter `BASE_GRAMS`, `BASE_AREA_RATIO`, dan `NUTRITION_PER_100G` di `app.py` agar lebih sesuai standar MBG lokal.
