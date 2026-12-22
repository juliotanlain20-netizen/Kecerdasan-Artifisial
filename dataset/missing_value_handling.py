import pandas as pd

# 1. Read training dataset
df = pd.read_csv("dataset/train/train.csv")

# 2. Check missing values before handling
print("=" * 60)
print("1. BEFORE HANDLING")
print("=" * 60)

print("Missing values:", df["Alcohol_Consumption"].isnull().sum())

# 3. Replace missing values with Unknown
df["Alcohol_Consumption"] = (
    df["Alcohol_Consumption"].fillna("Unknown")
)

# 4. Check results after handling
print("\n" + "=" * 60)
print("2. AFTER HANDLING")
print("=" * 60)

print(df["Alcohol_Consumption"].value_counts())

print(
    "\nRemaining missing values:",
    df["Alcohol_Consumption"].isnull().sum()
)

# 5. Check category distribution
print("\n" + "=" * 60)
print("3. CATEGORY PERCENTAGE")
print("=" * 60)

print(
    (df["Alcohol_Consumption"].value_counts(normalize=True) * 100)
    .round(2)
)