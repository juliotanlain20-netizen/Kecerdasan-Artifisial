
import pandas as pd

# 1. Membaca dataset training
df = pd.read_csv("Dataset/train/train.csv")

# 2. Menentukan kolom yang tidak digunakan
kolom_dihapus = [
    "Patient_ID",
    "Forgetfulness",
    "Balance_Problems",
    "Muscle_Atrophy",
    "Swallowing_Difficulty",
    "REM_Sleep_Behavior_Disorder",
    "Constipation",
    "Loss_of_Smell",
    "Disease_Stage",
    "Disease_Severity"
]

# 3. Memisahkan fitur (X) dan target (y)
y = df["Diagnosis"]

X = df.drop(
    columns=kolom_dihapus + ["Diagnosis"],
    errors="ignore"
)

# 4. Menampilkan ukuran dataset sebelum dan sesudah seleksi
print("=" * 60)
print("1. UKURAN DATASET")
print("=" * 60)

print("Sebelum seleksi:", df.shape)
print("Jumlah fitur tersisa:", X.shape[1])
print("Ukuran X:", X.shape)
print("Ukuran y:", y.shape)

# 5. Memeriksa tipe data fitur
print("\n" + "=" * 60)
print("2. TIPE DATA FITUR")
print("=" * 60)

print(X.dtypes.value_counts())

# 6. Memeriksa missing value pada fitur tersisa
print("\n" + "=" * 60)
print("3. MISSING VALUE FITUR")
print("=" * 60)

missing = X.isnull().sum()
missing = missing[missing > 0].sort_values(ascending=False)

if len(missing) > 0:
    hasil_missing = pd.DataFrame({
        "Jumlah Missing": missing,
        "Persentase (%)": (missing / len(X) * 100).round(2)
    })

    print(hasil_missing)
else:
    print("Tidak ada missing value.")

# 7. Memeriksa kolom kategorikal
print("\n" + "=" * 60)
print("4. FITUR KATEGORIKAL")
print("=" * 60)

kategorikal = X.select_dtypes(include=["object", "string"]).columns

for kolom in kategorikal:
    print(f"{kolom}: {X[kolom].nunique()} kategori")

# 8. Memeriksa distribusi target
print("\n" + "=" * 60)
print("5. DISTRIBUSI TARGET")
print("=" * 60)

print(y.value_counts())
