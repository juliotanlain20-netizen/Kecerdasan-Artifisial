
import pandas as pd

# 1. Read training dataset
df = pd.read_csv("dataset/train/train.csv")

# 2. Define numerical features with missing values
numeric_features = [
    "Neurofilament_Light",
    "Vitamin_D",
    "Caffeine_Intake",
    "MoCA_Score"
]

# 3. Display missing values and statistics
print("=" * 60)
print("1. NUMERICAL MISSING VALUE ANALYSIS")
print("=" * 60)

for column in numeric_features:
    print(f"\nFeature: {column}")
    print("Missing values:", df[column].isnull().sum())
    print("Missing percentage:",
          round(df[column].isnull().mean() * 100, 2), "%")
    print("Median:", df[column].median())
    print("Mean:", round(df[column].mean(), 2))
    print("Minimum:", df[column].min())
    print("Maximum:", df[column].max())

# 4. Check missing values by Diagnosis
print("\n" + "=" * 60)
print("2. MISSING VALUES BY DIAGNOSIS")
print("=" * 60)

for column in numeric_features:
    print(f"\nFeature: {column}")

    result = df.groupby("Diagnosis")[column].apply(
        lambda x: x.isnull().sum()
    )

    print(result)
