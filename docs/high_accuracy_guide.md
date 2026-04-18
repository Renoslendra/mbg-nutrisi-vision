# 🚀 Strategi Mencapai Akurasi 95%+ (YOLOv11)

Untuk mencapai mAP atau akurasi di atas 95% pada dataset makanan, diperlukan kombinasi antara kualitas data, pemilihan model, dan hyperparameter tuning yang agresif.

## 1. Data Quality & Preprocessing (Kunci Utama)

Akurasi 95% mustahil dicapai jika label data tidak konsisten atau kualitas gambar buruk.

*   **Label Audit**: Pastikan setiap bounding box rapat (tight) dan setiap objek makanan terlabeli dengan benar. Gunakan tools seperti CVAT atau Roboflow Health Check.
*   **Data Balancing**: Jika "sayur" hanya ada 100 gambar sementara "nasi" ada 1000, model akan bias. Samakan jumlah sampel tiap kelas (Oversampling/Undersampling).
*   **Background Images**: Masukkan gambar "negatif" (piring kosong atau meja tanpa makanan) untuk mengurangi *False Positives*.

## 2. Model Selection

*   **Skala Model**: Gunakan `yolo11x-seg` (Extra Large). Meskipun lebih lambat saat training, model ini memiliki kapasitas terbesar untuk mempelajari fitur kompleks.
*   **Resolution (imgsz)**: Gunakan resolusi tinggi. Jika dataset asli 1080p, cobalah `imgsz=1024` atau `1280` daripada default `640`. Ini membantu deteksi item kecil seperti potongan cabai atau butiran jagung.

## 3. Advanced Augmentation

Gunakan **Albumentations** terintegrasi di YOLOv11:
*   **Mosaic (0.5 - 1.0)**: Menggabungkan 4 gambar menjadi 1. Sangat membantu untuk objek kecil.
*   **Mixup (0.2 - 0.5)**: Mencampur 2 gambar secara transparan. Membantu generalisasi.
*   **Gaussian Blur & Noise**: Simulasi kamera HP yang mungkin goyang (shaky) saat mengambil foto makanan.

## 4. Hyperparameter Tuning

Jangan gunakan default! Jalankan `model.tune()` di Kaggle selama minimal 30 iterasi:
*   **Optimizer**: Cari antara `AdamW`, `SGD`, atau `RMSProp`.
*   **Learning Rate (lr0)**: Seringkali LR yang lebih kecil (misal `0.001` vs `0.01`) dengan epoch yang lebih banyak memberikan hasil yang lebih stabil.
*   **Weight Decay**: Sesuaikan untuk mencegah overfitting jika dataset kecil.

## 5. Training Strategy

*   **Patience**: Set `patience=50` atau lebih. Biarkan model belajar lebih lama sebelum menghentikan training (Early Stopping).
*   **Multi-scale Training**: Aktifkan `scale=0.5` agar model bisa mendeteksi makanan dari berbagai jarak (dekat/jauh).
*   **SWA (Stochastic Weight Averaging)**: Menggabungkan bobot dari beberapa epoch terakhir untuk hasil yang lebih robust.

## 6. Inference Optimization (TTA)

Gunakan **Test Time Augmentation (TTA)** saat menjalankan evaluasi:
`results = model.val(data='data.yaml', tta=True)`
TTA akan me-rotate dan flip gambar test, lalu menggabungkan hasilnya. Ini sering kali menaikkan mAP sebesar **1-3%** secara instan.

---
> [!TIP]
> **Checklist 95%:**
> 1. Dataset > 2000 gambar per kelas.
> 2. Labeling Presisi (Error rate < 1%).
> 3. Training > 100 epoch dengan `yolo11x-seg`.
> 4. Hyperparameter sudah di-tune.
