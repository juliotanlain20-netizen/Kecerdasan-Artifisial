
import pandas as pd

df = pd.read_csv("Dataset/train/train.csv")

# 1. Hubungan Disease_Stage dengan Diagnosis
print("=" * 60)
print("1. DISEASE_STAGE BERDASARKAN DIAGNOSIS")
print("=" * 60)

print(pd.crosstab(
    df["Diagnosis"],
    df["Disease_Stage"],
    margins=True
))

# 2. Hubungan Disease_Severity dengan Diagnosis
print("\n" + "=" * 60)
print("2. DISEASE_SEVERITY BERDASARKAN DIAGNOSIS")
print("=" * 60)

print(pd.crosstab(
    df["Diagnosis"],
    df["Disease_Severity"],
    margins=True
))

# 3. Statistik durasi gejala berdasarkan diagnosis
print("\n" + "=" * 60)
print("3. SYMPTOM_DURATION BERDASARKAN DIAGNOSIS")
print("=" * 60)

print(
    df.groupby("Diagnosis")["Symptom_Duration_Months"]
    .agg(["count", "mean", "median", "min", "max"])
)

# 4. Pemeriksaan fitur numerik berdasarkan diagnosis
print("\n" + "=" * 60)
print("4. RATA-RATA FITUR NUMERIK BERDASARKAN DIAGNOSIS")
print("=" * 60)

kolom_numerik = df.select_dtypes(include="number").columns
kolom_numerik = [
    kolom for kolom in kolom_numerik
    if kolom != "Patient_ID"
]

print(
    df.groupby("Diagnosis")[kolom_numerik]
    .mean()
    .T
    .to_string()
)

# 5. Pemeriksaan missing values dalam persentase
print("\n" + "=" * 60)
print("5. PERSENTASE MISSING VALUES")
print("=" * 60)

missing = df.isnull().mean() * 100

print(
    missing[missing > 0]
    .sort_values(ascending=False)
    .round(2)
)
