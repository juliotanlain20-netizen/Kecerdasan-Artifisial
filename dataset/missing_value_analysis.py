
import pandas as pd

# 1. Read training dataset
df = pd.read_csv("dataset/train/train.csv")

# 2. Check missing values in Alcohol_Consumption
print("=" * 60)
print("1. ALCOHOL CONSUMPTION MISSING VALUES")
print("=" * 60)

missing_count = df["Alcohol_Consumption"].isnull().sum()
total_data = len(df)

print("Total data:", total_data)
print("Missing values:", missing_count)
print("Available data:", total_data - missing_count)
print("Missing percentage:", round(missing_count / total_data * 100, 2), "%")

# 3. Check missing values by Diagnosis
print("\n" + "=" * 60)
print("2. MISSING VALUES BY DIAGNOSIS")
print("=" * 60)

missing_by_diagnosis = df.groupby("Diagnosis")[
    "Alcohol_Consumption"
].apply(lambda x: x.isnull().sum())

total_by_diagnosis = df["Diagnosis"].value_counts().sort_index()

result = pd.DataFrame({
    "Total Data": total_by_diagnosis,
    "Missing Values": missing_by_diagnosis
})

result["Missing Percentage (%)"] = (
    result["Missing Values"] / result["Total Data"] * 100
).round(2)

print(result)

# 4. Check available category distribution
print("\n" + "=" * 60)
print("3. ALCOHOL CONSUMPTION CATEGORY DISTRIBUTION")
print("=" * 60)

print(df["Alcohol_Consumption"].value_counts(dropna=False))

# 5. Check category distribution by Diagnosis
print("\n" + "=" * 60)
print("4. CATEGORY DISTRIBUTION BY DIAGNOSIS")
print("=" * 60)

category_by_diagnosis = pd.crosstab(
    df["Diagnosis"],
    df["Alcohol_Consumption"],
    normalize="index"
) * 100

print(category_by_diagnosis.round(2))
