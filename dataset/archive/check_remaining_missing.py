
import pandas as pd

# 1. Read training dataset
df = pd.read_csv("dataset/train/train.csv")

# 2. Remove features excluded during feature selection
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

# 3. Handle categorical missing values
X["Alcohol_Consumption"] = (
    X["Alcohol_Consumption"].fillna("Unknown")
)

# 4. Handle numerical missing values
numeric_features = [
    "Neurofilament_Light",
    "Vitamin_D",
    "Caffeine_Intake",
    "MoCA_Score"
]

for column in numeric_features:
    X[column] = X[column].fillna(X[column].median())

# 5. Check all remaining missing values
print("=" * 60)
print("REMAINING MISSING VALUES")
print("=" * 60)

missing = X.isnull().sum()
missing = missing[missing > 0]

if missing.empty:
    print("All features are free from missing values.")
else:
    print(missing)

print("\nTotal remaining missing values:", X.isnull().sum().sum())
print("Total features:", X.shape[1])
