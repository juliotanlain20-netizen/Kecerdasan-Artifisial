
import pandas as pd
from sklearn.model_selection import train_test_split

# 1. Membaca dataset asli
df = pd.read_csv("Dataset/raw/NDCTD-45K.csv")

print("Ukuran dataset awal:", df.shape)

# 2. Menentukan kolom target
target = "Diagnosis"

# 3. Memeriksa target
if df[target].isnull().any():
    raise ValueError("Terdapat missing value pada Diagnosis!")

# 4. Memeriksa duplikasi
print("Jumlah duplikasi:", df.duplicated().sum())

if df.duplicated().any():
    raise ValueError("Periksa duplikasi sebelum splitting!")

# 5. Membagi 70% training dan 30% sementara
train_data, temp_data = train_test_split(
    df,
    test_size=0.30,
    random_state=42,
    stratify=df[target]
)

# 6. Membagi 30% menjadi validation dan testing
validation_data, test_data = train_test_split(
    temp_data,
    test_size=0.50,
    random_state=42,
    stratify=temp_data[target]
)

# 7. Menyimpan hasil
train_data.to_csv("Dataset/train/train.csv", index=False)
validation_data.to_csv(
    "Dataset/validation/validation.csv", index=False
)
test_data.to_csv("Dataset/test/test.csv", index=False)

# 8. Menampilkan hasil
print("\nHASIL SPLITTING")
print("Training:", train_data.shape)
print("Validation:", validation_data.shape)
print("Testing:", test_data.shape)

print("\nSplitting selesai!")
