# Deteksi Kecurangan Ujian dari Video

Model computer vision yang menentukan apakah potongan video ujian berdurasi 1 detik termasuk `normal` atau `cheat`. Dikerjakan untuk **Data Slayer 4.0 Machine Learning Competition**.

**Hasil: F1-Macro 0,853 di public leaderboard, naik dari baseline 0,575.**

![Perkembangan skor](assets/score_progression.png)

## Ringkasan Proyek

| Aspek | Keterangan |
|---|---|
| Tugas | Klasifikasi video biner (`normal` / `cheat`) |
| Data latih | 416 video dari 26 subjek |
| Data uji | 1.515 sequence, masing-masing 30 frame, dari subjek yang berbeda |
| Metrik | F1-Macro |
| Model akhir | Ensemble V-JEPA 2 dan MViT-v2 |
| Teknologi | Python, PyTorch, Transformers, Ultralytics YOLO, MediaPipe, scikit-learn, LightGBM |

## Alur Kerja

```mermaid
flowchart LR
    A[Video latih] --> B[Klip 30 frame]
    B --> C[Label per klip]
    C --> D[Potong area orang<br/>YOLO11n]
    D --> E[Fine-tune<br/>V-JEPA 2 dan MViT-v2]
    E --> F[Ensemble + TTA]
    F --> G[normal / cheat]
```

- **Tantangan utama:** label hanya tersedia per video, padahal prediksi diminta per detik. Solusinya membuat label per klip (otomatis, lalu anotasi manual).
- **Model:** dari fitur beku (ResNet50, DINOv2, pose tubuh) beralih ke fine-tuning model video.
- **Validasi:** fold dipisah per subjek agar model diuji pada orang yang belum pernah dilihat.

## Evaluasi

Validasi pada 1.478 klip (satu fold, ensemble empat model, threshold 0,5):

| Metrik | Nilai |
|---|---|
| F1-Macro | 0,904 |
| Precision kelas `cheat` | 0,80 |
| Recall kelas `cheat` | 0,90 |

| Perilaku curang | Recall |
|---|---|
| Melihat ke bawah meja | 1,00 |
| Memakai smartwatch | 0,94 |
| Membaca catatan tersembunyi | 0,84 |
| Mengintip berulang kali | 0,82 |

## Notebook

| Tahap | Notebook |
|---|---|
| Persiapan data dan EDA | [01](notebooks/01_video_to_clips.ipynb), [02](notebooks/02_eda_behaviour_pairs.ipynb) |
| Baseline dan fitur pose | [03](notebooks/03_baseline_resnet50.ipynb), [04](notebooks/04_pose_extraction.ipynb), [05](notebooks/05_pose_lightgbm.ipynb) |
| Label per klip | [06](notebooks/06_clip_labels_automatic.ipynb), [07](notebooks/07_clip_labels_manual.ipynb) |
| Fine-tuning | [08](notebooks/08_finetune_mvit.ipynb), [09](notebooks/09_finetune_vjepa2.ipynb) |
| Inferensi final | [10](notebooks/10_final_inference.ipynb) |

Ringkasan eksperimen: [`docs/experiment_log.csv`](docs/experiment_log.csv).

> Dataset lomba bersifat rahasia, sehingga data dan bobot model tidak disertakan.

## Tim

| Nama | Email |
|---|---|
| Muhammad Rafa Kurnia | rafakurnia2006@gmail.com |
| Muhammad Daffa Syarief | dafsyarieff@gmail.com |
