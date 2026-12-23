
import pandas as pd

# 1. Read training dataset
df = pd.read_csv("dataset/train/train.csv")

# 2. Remove excluded features
columns_to_drop = [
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

X = df.drop(
    columns=columns_to_drop + ["Diagnosis"],
    errors="ignore"
)

# 3. Handle missing values for analysis
X["Alcohol_Consumption"] = (
    X["Alcohol_Consumption"].fillna("Unknown")
)

# 4. Get categorical features
categorical_features = X.select_dtypes(
    include=["object", "string"]
).columns

# 5. Display categories
print("=" * 60)
print("CATEGORICAL FEATURE ANALYSIS")
print("=" * 60)

for column in categorical_features:
    print(f"\nFeature: {column}")
    print("Number of categories:", X[column].nunique())
    print("Categories:")

    for category in sorted(X[column].dropna().unique()):
        print("-", category)

print("\nTotal categorical features:", len(categorical_features))
