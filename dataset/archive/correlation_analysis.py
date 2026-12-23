
import pandas as pd

df = pd.read_csv("Dataset/train/train.csv")

# Mengambil fitur numerik
numerik = df.select_dtypes(include="number")

# 1. Memeriksa kolom numerik yang identik
print("=" * 60)
print("1. KOLOM NUMERIK YANG IDENTIK")
print("=" * 60)

kolom_identik = numerik.columns[
    numerik.T.duplicated()
].tolist()

if kolom_identik:
    print("Kolom yang identik dengan kolom sebelumnya:")
    print(kolom_identik)
else:
    print("Tidak ditemukan kolom numerik identik.")

# 2. Memeriksa korelasi tinggi
print("\n" + "=" * 60)
print("2. PASANGAN FITUR DENGAN KORELASI TINGGI")
print("=" * 60)

korelasi = numerik.corr().abs()

pasangan = []

for i in range(len(korelasi.columns)):
    for j in range(i):
        nilai = korelasi.iloc[i, j]

        if nilai >= 0.90:
            pasangan.append((
                korelasi.columns[i],
                korelasi.columns[j],
                round(nilai, 4)
            ))

if pasangan:
    for fitur1, fitur2, nilai in pasangan:
        print(f"{fitur1} - {fitur2}: {nilai}")
else:
    print("Tidak ditemukan pasangan dengan korelasi >= 0.90.")

# 3. Memeriksa hubungan Disease_Stage dan Disease_Severity
print("\n" + "=" * 60)
print("3. KESESUAIAN DISEASE_STAGE DAN DISEASE_SEVERITY")
print("=" * 60)

data_stage = df[
    ["Disease_Stage", "Disease_Severity"]
].dropna()

print("Jumlah data yang dibandingkan:", len(data_stage))
print(
    "Jumlah nilai yang sama:",
    (data_stage["Disease_Stage"] == data_stage["Disease_Severity"]).sum()
)

# 4. Memeriksa fitur gejala yang identik
print("\n" + "=" * 60)
print("4. PEMERIKSAAN FITUR GEJALA")
print("=" * 60)

fitur_gejala = [
    "Memory_Loss",
    "Forgetfulness",
    "Confusion",
    "Executive_Dysfunction",
    "Attention_Deficit",
    "Language_Impairment",
    "Personality_Change",
    "Mood_Changes"
]

print(df[fitur_gejala].corr().round(3))
