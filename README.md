# Driver Drowsiness Detection — Data Slayer 3.0

> Sistem klasifikasi video untuk mendeteksi pengemudi mengantuk menggunakan DINOv2, BiGRU, attention, dan Test-Time Augmentation.

## Ringkasan

Proyek kompetisi machine learning ini mengklasifikasikan urutan 30 frame menjadi **drowsy** atau **non-drowsy**. DINOv2-Large digunakan sebagai ekstraktor fitur visual, kemudian BiGRU dan attention memodelkan perubahan temporal seperti microsleep dan menguap.

Tim mencapai tahap **final nasional Data Slayer 3.0**. Seluruh eksperimen utama, visualisasi, evaluasi, dan pembuatan submission tersedia dalam satu notebook agar alurnya dapat ditinjau dari awal hingga akhir.

| Aspek | Detail |
|---|---|
| Masalah | Binary video-sequence classification |
| Backbone | DINOv2-Large, frozen feature extractor |
| Temporal model | Bidirectional GRU + attention |
| Framework | PyTorch, Transformers, Albumentations |
| Format kerja | Jupyter/Kaggle notebook |

## Hasil Validasi

Eksperimen terbaik yang tersimpan di output notebook:

| Metrik | Nilai |
|---|---:|
| Macro F1 | 0.7483 |
| Accuracy | 0.7500 |
| Best epoch | 23 |
| Validation samples | 24 sequence |

Metrik tersebut berasal dari validation split internal yang relatif kecil, sehingga dibaca sebagai hasil eksperimen kompetisi, bukan estimasi performa produksi.

## Pipeline

```text
Video
  └── uniform sampling 30 frame
        └── augmentasi per frame
              └── DINOv2 embedding (1024 dimensi)
                    └── BiGRU
                          └── attention pooling
                                └── binary classifier
```

## Teknik yang Digunakan

- Stratified train/validation split.
- Mixed-precision training.
- Kombinasi Focal Loss dan Cross-Entropy dengan label smoothing.
- AdamW dan CosineAnnealingWarmRestarts.
- Early stopping berdasarkan macro F1.
- Delapan variasi Test-Time Augmentation untuk pencahayaan, kontras, pose, dan ketahanan terhadap silau kacamata.
- Visualisasi embedding, hidden state, attention weight, confusion matrix, dan sampel prediksi.

## Menjalankan Eksperimen

File utama:

```text
src/final_notebook.ipynb
```

Notebook dirancang untuk Kaggle maupun lingkungan lokal dengan GPU. Dataset kompetisi dan checkpoint model tidak disertakan karena ukuran dan ketentuan distribusi. Sebelum menjalankan, sesuaikan path dataset pada kelas `Config`, lalu jalankan cell secara berurutan.

Dependensi utama:

```bash
pip install torch torchvision transformers accelerate \
  opencv-python pillow scikit-learn pandas numpy \
  matplotlib seaborn tqdm albumentations
```

## Tim

- Darryl Rayhananta Adenan
- Matthew Sebastian Kurniawan
- Nazwan Siddqi Muttaqin

