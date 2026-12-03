# Tugas Computer Vision — Image Classification (Deteksi Ekspresi Wajah)

Repositori dataset, label, data uji pribadi, dan bobot model terlatih untuk proyek **Image Classification: Deteksi Ekspresi Wajah (*Facial Expression Recognition*)** pada mata kuliah **Computer Vision (Teori: Sains Data Terapan)**.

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
* **Judul Paper Referensi:** *Suppressing Uncertainties for Large-Scale Facial Expression Recognition* (Wang et al., CVPR 2020)
* **Link Paper:** [ArXiv (2002.10392)](https://arxiv.org/abs/2002.10392)
* **Source Code Referensi:** [GitHub — Self-Cure-Network](https://github.com/kaiwang960112/Self-Cure-Network)

---

## Struktur Repositori

```text
Dataset_CV_SDT/
├── DATASET/
│   ├── train/                 # 12.271 gambar latih (dikelompokkan ke folder kelas 1–7)
│   └── test/                  # 3.068 gambar uji (dikelompokkan ke folder kelas 1–7)
├── DATASET-PRIVATE/           # 55 gambar uji pribadi (folder kelas 1–7)
├── train_labels.csv           # Pemetaan nama file & ID kelas data latih
├── test_labels.csv            # Pemetaan nama file & ID kelas data uji
├── best_resnet50_fer.pth      # Bobot model ResNet-50 terbaik hasil pelatihan (~90,0 MB)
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

Format file `train_labels.csv` dan `test_labels.csv`:
```csv
image,label
train_00001_aligned.jpg,5
train_00002_aligned.jpg,5
```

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
