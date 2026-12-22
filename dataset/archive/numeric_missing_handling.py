import pandas as pd

# 1. Read training dataset
df = pd.read_csv("dataset/train/train.csv")

# 2. Define numerical features
numeric_features = [
    "Neurofilament_Light",
    "Vitamin_D",
    "Caffeine_Intake",
    "MoCA_Score"
]

# 3. Fill missing values using median
print("=" * 60)
print("1. NUMERICAL IMPUTATION")
print("=" * 60)

for column in numeric_features:
    median_value = df[column].median()

    df[column] = df[column].fillna(median_value)

    print(f"{column}:")
    print("Median used:", median_value)
    print("Remaining missing:", df[column].isnull().sum())
    print()

# 4. Check remaining missing values
print("=" * 60)
print("2. REMAINING MISSING VALUES")
print("=" * 60)

print(df[numeric_features].isnull().sum())

print("\nTotal missing values:",
      df[numeric_features].isnull().sum().sum())