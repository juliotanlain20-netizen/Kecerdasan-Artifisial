
import pandas as pd

# Membaca hasil splitting
train = pd.read_csv("Dataset/train/train.csv")
validation = pd.read_csv("Dataset/validation/validation.csv")
test = pd.read_csv("Dataset/test/test.csv")

# Menampilkan jumlah data
print("=== JUMLAH DATA ===")
print("Train:", train.shape)
print("Validation:", validation.shape)
print("Test:", test.shape)

# Mengecek distribusi kelas Diagnosis
for nama, data in [
    ("TRAIN", train),
    ("VALIDATION", validation),
    ("TEST", test)
]:
    print(f"\n=== DISTRIBUSI {nama} ===")
    print(data["Diagnosis"].value_counts())
    print("\nPersentase:")
    print(data["Diagnosis"].value_counts(normalize=True) * 100)

# Mengecek data yang tumpang tindih antar-split
def buat_hash(data):
    return set(pd.util.hash_pandas_object(data, index=False))

print("\n=== CEK DATA TUMPANG TINDIH ===")
print("Train dan Validation:", len(buat_hash(train) & buat_hash(validation)))
print("Train dan Test:", len(buat_hash(train) & buat_hash(test)))
print("Validation dan Test:", len(buat_hash(validation) & buat_hash(test)))
