# Neurodegenerative Disease Prediction System

**Kelompok 5 — Kecerdasan Artifisial**  
Program Studi Informatika | Telkom University Surabaya

| Nama | NIM |
|---|---|
| A’ilah Nailul Fa’izah | 103072400042 |
| Bethari Nevyta Amaries | 103072430016 |
| Fathir Al Farih | 103072400002 |
| Julio Chrysanto Tanlain | 103072400110 |

## Project Overview

Proyek ini mengembangkan sistem prediksi gangguan neurodegeneratif menggunakan dataset NDCTD-45K melalui K-Nearest Neighbors (KNN) untuk klasifikasi diagnosis dan Decision Tree Regression untuk prediksi skor MMSE, disertai studi ablasi.

## Dataset

| Attribute | Description |
|---|---|
| Dataset | [NDCTD-45K.csv](dataset/raw/NDCTD-45K.csv) |
| Records | 45,000 |
| Columns | 123 |
| Classification target | `Diagnosis` |
| Regression target | `MMSE_Score` |
| Random state | 42 |

Kelas diagnosis: AD, ALS, FTD, HC, LBD, dan PD.

## Data Preparation and Exploration

**Contributor:** Bethari Nevyta Amaries (103072430016)

### Data Splitting

Pembagian data dilakukan secara stratified berdasarkan `Diagnosis` dengan rasio 70:15:15.

| Split | Records | Proportion |
|---|---:|---:|
| [Training](dataset/train/train.csv) | 31,500 | 70% |
| [Validation](dataset/validation/validation.csv) | 6,750 | 15% |
| [Testing](dataset/test/test.csv) | 6,750 | 15% |

### Exploratory Data Analysis (EDA)

Notebook: [data_explorartion.ipynb](dataset/data_explorartion.ipynb)

- Pemeriksaan dimensi, tipe data, dan distribusi kelas.
- Analisis statistik deskriptif dan karakteristik fitur.
- Pemeriksaan missing values, fitur duplikat, dan potensi data leakage.
- Visualisasi distribusi data dan karakteristik diagnosis.

### Data Preprocessing

Notebook: [data_preprocessing.ipynb](dataset/data_preprocessing.ipynb)

- Penghapusan `Patient_ID`, fitur duplikat, dan fitur yang berpotensi menyebabkan data leakage.
- Imputasi median untuk fitur numerik dan biner.
- Imputasi kategori kosong dengan `Unknown` dan One-Hot Encoding untuk fitur kategorikal.
- Mempertahankan kategori literal `None` pada `Alcohol_Consumption`.
- StandardScaler untuk fitur kontinu pada KNN; tanpa standardisasi pada Decision Tree.
- Parameter preprocessing dipelajari dari data latih dan diterapkan pada data validasi dan data uji.

| Output | Training | Validation | Testing |
|---|---|---|---|
| KNN | 31,500 × 145 | 6,750 × 145 | 6,750 × 145 |
| Decision Tree (baseline) | 31,500 × 144 | 6,750 × 144 | 6,750 × 144 |

## Project Structure

- [dataset/](dataset/)
  - [raw/](dataset/raw/)
    - [NDCTD-45K.csv](dataset/raw/NDCTD-45K.csv)
  - [train/](dataset/train/)
    - [train.csv](dataset/train/train.csv)
  - [validation/](dataset/validation/)
    - [validation.csv](dataset/validation/validation.csv)
  - [test/](dataset/test/)
    - [test.csv](dataset/test/test.csv)
  - [data_explorartion.ipynb](dataset/data_explorartion.ipynb)
  - [data_preprocessing.ipynb](dataset/data_preprocessing.ipynb)
  - [processed/](dataset/processed/)
    - [knn/](dataset/processed/knn/)
    - [decision_tree/](dataset/processed/decision_tree/)
      - [baseline/](dataset/processed/decision_tree/baseline/)
      - [without_moca/](dataset/processed/decision_tree/without_moca/)
      - [without_cdr/](dataset/processed/decision_tree/without_cdr/)
      - [without_moca_cdr/](dataset/processed/decision_tree/without_moca_cdr/)

## Getting Started

### Requirements

- Python 3.12
- Jupyter Notebook / Visual Studio Code
- pandas, NumPy, scikit-learn, Matplotlib, Seaborn

```bash
python -m pip install pandas numpy scikit-learn matplotlib seaborn jupyter
```

### Running Data Preparation

1. Buka repository menggunakan Visual Studio Code.
2. Pastikan dataset mentah dan hasil pembagian data tersedia pada folder masing-masing.
3. Gunakan `dataset/` sebagai working directory notebook.
4. Jalankan [data_explorartion.ipynb](dataset/data_explorartion.ipynb).
5. Jalankan [data_preprocessing.ipynb](dataset/data_preprocessing.ipynb).
6. Periksa hasil preprocessing pada folder [processed/](dataset/processed/).

<!-- Anggota lain dapat menambahkan dokumentasi pemodelan, studi ablasi, evaluasi, integrasi, dan pengujian sesuai implementasi masing-masing. -->

## Disclaimer

Proyek ini dikembangkan untuk keperluan akademik dan bukan pengganti diagnosis medis oleh tenaga kesehatan.
