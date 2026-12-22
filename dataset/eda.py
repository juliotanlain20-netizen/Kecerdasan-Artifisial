
import pandas as pd

# Membaca data training
df = pd.read_csv("Dataset/train/train.csv")

print("=" * 50)
print("1. INFORMASI DATASET")
print("=" * 50)

print("Jumlah baris:", df.shape[0])
print("Jumlah kolom:", df.shape[1])

print("\nInformasi tipe data:")
print(df.info())

print("\nLima data pertama:")
print(df.head())

print("\n" + "=" * 50)
print("2. TIPE DATA")
print("=" * 50)

print(df.dtypes.value_counts())

print("\n" + "=" * 50)
print("3. MISSING VALUES")
print("=" * 50)

missing = df.isnull().sum()
missing = missing[missing > 0]

if missing.empty:
    print("Tidak ditemukan missing values.")
else:
    print(missing.sort_values(ascending=False))

    print("\nPersentase missing values:")
    print((missing / len(df) * 100).sort_values(ascending=False))

print("\n" + "=" * 50)
print("4. DUPLIKASI DATA")
print("=" * 50)

print("Jumlah baris duplikat:", df.duplicated().sum())

print("\n" + "=" * 50)
print("5. DISTRIBUSI TARGET DIAGNOSIS")
print("=" * 50)

print(df["Diagnosis"].value_counts())

print("\nPersentase setiap kelas:")
print(df["Diagnosis"].value_counts(normalize=True) * 100)

print("\n" + "=" * 50)
print("6. RINGKASAN STATISTIK")
print("=" * 50)

print(df.describe().T)
