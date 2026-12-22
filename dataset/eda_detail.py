
import pandas as pd

# Membaca data training
df = pd.read_csv("Dataset/train/train.csv")

# 1. Daftar seluruh kolom
print("=" * 60)
print("1. DAFTAR SELURUH KOLOM")
print("=" * 60)

for nomor, kolom in enumerate(df.columns, start=1):
    print(f"{nomor}. {kolom}")

# 2. Pemeriksaan kolom kategorikal
print("\n" + "=" * 60)
print("2. KOLOM KATEGORIKAL DAN NILAI UNIK")
print("=" * 60)

kolom_kategorikal = df.select_dtypes(
    include=["object", "str", "category"]
).columns

for kolom in kolom_kategorikal:
    print(f"\n{kolom}")
    print("Jumlah nilai unik:", df[kolom].nunique())
    print("Contoh nilai:", df[kolom].dropna().unique()[:15])

# 3. Pemeriksaan kolom dengan satu nilai saja
print("\n" + "=" * 60)
print("3. KOLOM DENGAN NILAI KONSTAN")
print("=" * 60)

kolom_konstan = [
    kolom for kolom in df.columns
    if df[kolom].nunique(dropna=False) <= 1
]

if kolom_konstan:
    print(kolom_konstan)
else:
    print("Tidak ditemukan kolom dengan nilai konstan.")

# 4. Pemeriksaan ID pasien
print("\n" + "=" * 60)
print("4. PEMERIKSAAN PATIENT_ID")
print("=" * 60)

print("Jumlah Patient_ID unik:", df["Patient_ID"].nunique())
print("Jumlah Patient_ID duplikat:", df["Patient_ID"].duplicated().sum())

# 5. Missing values berdasarkan diagnosis
print("\n" + "=" * 60)
print("5. MISSING VALUES BERDASARKAN DIAGNOSIS")
print("=" * 60)

missing_per_diagnosis = df.groupby("Diagnosis").apply(
    lambda data: data.isnull().sum(),
    include_groups=False
)

kolom_missing = missing_per_diagnosis.columns[
    missing_per_diagnosis.sum() > 0
]

print(missing_per_diagnosis[kolom_missing])

# 6. Pemeriksaan fitur yang perlu ditinjau
print("\n" + "=" * 60)
print("6. FITUR YANG PERLU DITINJAU")
print("=" * 60)

fitur_tinjauan = [
    "Patient_ID",
    "Diagnosis",
    "Disease_Stage",
    "Disease_Severity",
    "Symptom_Duration_Months"
]

for kolom in fitur_tinjauan:
    if kolom in df.columns:
        print(f"\n{kolom}")
        print(df[kolom].value_counts(dropna=False).head(15))
