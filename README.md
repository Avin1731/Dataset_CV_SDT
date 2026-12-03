# Tugas Computer Vision — Image Classification (Deteksi Ekspresi Wajah)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Avin1731/Dataset_CV_SDT/blob/main/ComputerVision_540133_541440_542159_535871.ipynb)

Repositori notebook, dataset, label, data uji pribadi, dan bobot model terlatih untuk proyek **Image Classification: Deteksi Ekspresi Wajah (*Facial Expression Recognition*)** pada mata kuliah **Computer Vision (Teori: Sains Data Terapan)**.

---

## Anggota Kelompok
* **Yafi Nuqman Elianto** (`24/540133/SV/24782`)
* **Javian Oktaviansyah** (`24/541440/SV/24906`)
* **Hilarius Christiano Avin Paliling** (`24/542159/SV/25009`)
* **Brilian Fatih Wicaksono** (`24/535871/SV/24320`)

---

## Informasi Proyek
* **Topik:** Image Classification — Deteksi Ekspresi Wajah (*Facial Expression Recognition*)
* **Arsitektur:** ResNet-50
* **Dataset Utama:** RAF-DB (*Real-world Affective Faces Database*)
* **Notebook Eksperimen:** [`ComputerVision_540133_541440_542159_535871.ipynb`](ComputerVision_540133_541440_542159_535871.ipynb)
* **Judul Paper Referensi:** *Suppressing Uncertainties for Large-Scale Facial Expression Recognition* (Wang et al., CVPR 2020)
* **Link Paper:** [ArXiv (2002.10392)](https://arxiv.org/abs/2002.10392)
* **Source Code Referensi:** [GitHub — Self-Cure-Network](https://github.com/kaiwang960112/Self-Cure-Network)

---

## Struktur Repositori

```text
Dataset_CV_SDT/
├── DATASET/
│   ├── train/                                             # 12.271 gambar latih (folder kelas 1–7)
│   └── test/                                              # 3.068 gambar uji (folder kelas 1–7)
├── DATASET-PRIVATE/                                       # 55 gambar uji pribadi (folder kelas 1–7)
├── train_labels.csv                                       # Pemetaan nama file & ID kelas data latih
├── test_labels.csv                                        # Pemetaan nama file & ID kelas data uji
├── best_resnet50_fer.pth                                  # Bobot model ResNet-50 terbaik (~90,0 MB)
├── ComputerVision_540133_541440_542159_535871.ipynb       # Notebook Google Colab lengkap
└── README.md
```

---

## Ringkasan Dataset & Distribusi Kelas

Dataset mencakup **7 kelas ekspresi dasar manusia** sesuai standar pelabelan RAF-DB:

| ID Kelas | Ekspresi | Jumlah Train | Jumlah Test | Jumlah Private |
| :-: | :--- | --: | --: | --: |
| `1` | **Surprise** (Terkejut) | 1.290 | 329 | 10 |
| `2` | **Fear** (Takut) | 281 | 74 | 7 |
| `3` | **Disgust** (Jijik) | 717 | 160 | 6 |
| `4` | **Happiness** (Bahagia) | 4.772 | 1.185 | 9 |
| `5` | **Sadness** (Sedih) | 1.982 | 478 | 7 |
| `6` | **Anger** (Marah) | 705 | 162 | 7 |
| `7` | **Neutral** (Netral) | 2.524 | 680 | 9 |
| **Total** | **7 Kelas** | **12.271** | **3.068** | **55** |

---

## Hasil Pelatihan & Evaluasi

Pelatihan dilakukan di **Google Colab (GPU Tesla T4)** selama **15 epoch**.

### 1. Evaluasi pada Test Set RAF-DB (3.068 gambar)
* **Train Accuracy (Epoch 15):** `99.78%`
* **Best Test / Validation Accuracy (Epoch 15):** **`84.88%`**
* **Macro Avg F1-Score:** `0.77` | **Weighted Avg F1-Score:** `0.85`

| ID | Ekspresi | Precision | Recall | F1-Score | Support |
| :-: | :--- | --: | --: | --: | --: |
| `1` | Surprise | 0.86 | 0.84 | 0.85 | 329 |
| `2` | Fear | 0.68 | 0.59 | 0.63 | 74 |
| `3` | Disgust | 0.54 | 0.57 | 0.55 | 160 |
| `4` | Happiness | 0.95 | 0.93 | 0.94 | 1.185 |
| `5` | Sadness | 0.82 | 0.81 | 0.81 | 478 |
| `6` | Anger | 0.83 | 0.70 | 0.76 | 162 |
| `7` | Neutral | 0.80 | 0.86 | 0.83 | 680 |

### 2. Evaluasi pada Dataset Private / Custom (55 gambar)
* **Deteksi Wajah (MTCNN):** `54 / 55` gambar terdeteksi
* **Akurasi Baseline (Tanpa Crop):** `23.64%` (`13/55` benar)
* **Akurasi MTCNN Alignment + Tight Crop + TTA:** **`52.73%`** (`29/55` benar) — meningkat **`+29.09%`**
* **Macro Avg F1-Score:** `0.47` | **Weighted Avg F1-Score:** `0.51`

---

## Cara Penggunaan di Google Colab

### 1. Clone Repositori
```bash
!git clone https://github.com/Avin1731/Dataset_CV_SDT.git
```

### 2. Memuat Bobot Model Terlatih (`best_resnet50_fer.pth`)
```python
import torch
import torch.nn as nn
from torchvision import models

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = models.resnet50(weights=None)
model.fc = nn.Linear(model.fc.in_features, 7)
model.load_state_dict(torch.load("Dataset_CV_SDT/best_resnet50_fer.pth", map_location=device))
model.to(device).eval()
```

---

## Repositori Terkait
* Proyek 2 (Image Segmentation — CamVid + U-Net ResNet-34): [Avin1731/Dataset_CV_SDT_2](https://github.com/Avin1731/Dataset_CV_SDT_2)
