
import pandas as pd

# 1. Read all datasets
train = pd.read_csv("dataset/train/train.csv")
validation = pd.read_csv("dataset/validation/validation.csv")
test = pd.read_csv("dataset/test/test.csv")

datasets = {
    "Train": train,
    "Validation": validation,
    "Test": test
}

# 2. Check target availability
print("=" * 60)
print("1. TARGET MISSING VALUE CHECK")
print("=" * 60)

for name, df in datasets.items():
    print(f"\n{name}")
    print("Diagnosis missing:", df["Diagnosis"].isnull().sum())
    print("MMSE missing:", df["MMSE_Score"].isnull().sum())

# 3. Check Diagnosis distribution
print("\n" + "=" * 60)
print("2. DIAGNOSIS DISTRIBUTION")
print("=" * 60)

for name, df in datasets.items():
    print(f"\n{name}")
    print(df["Diagnosis"].value_counts().sort_index())

# 4. Check MMSE distribution
print("\n" + "=" * 60)
print("3. MMSE SCORE DISTRIBUTION")
print("=" * 60)

for name, df in datasets.items():
    print(f"\n{name}")

    print(
        df["MMSE_Score"].describe().round(2)
    )
