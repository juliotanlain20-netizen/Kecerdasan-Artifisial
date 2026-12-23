
import pandas as pd

# Load training dataset
df = pd.read_csv("dataset/train/train.csv")

# Remove unused features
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
    "Disease_Severity",
    "Diagnosis"
]

X = df.drop(columns=columns_to_drop, errors="ignore")

# Select numeric features
numeric_features = X.select_dtypes(
    include=["number"]
)

binary_features = []
continuous_features = []

# Identify binary and continuous features
for column in numeric_features.columns:

    unique_values = sorted(
        numeric_features[column].dropna().unique()
    )

    if set(unique_values).issubset({0, 1}):
        binary_features.append(column)
    else:
        continuous_features.append(column)


# Display results
print("=" * 60)
print("NUMERIC FEATURE ANALYSIS")
print("=" * 60)

print("\nTotal numeric features:", len(numeric_features.columns))

print("\nBINARY FEATURES")
print("Total:", len(binary_features))

for feature in binary_features:
    print("-", feature)

print("\nCONTINUOUS FEATURES")
print("Total:", len(continuous_features))

for feature in continuous_features:
    print("-", feature)

print("\nAnalysis completed.")
