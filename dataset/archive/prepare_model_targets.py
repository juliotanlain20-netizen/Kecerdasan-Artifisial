
import pandas as pd


# ==========================================
# 1. LOAD DATASET
# ==========================================

df = pd.read_csv("dataset/train/train.csv")

print("=" * 60)
print("PREPARE MODEL TARGETS")
print("=" * 60)

print("Dataset shape:", df.shape)


# ==========================================
# 2. REMOVE UNUSED AND REDUNDANT FEATURES
# ==========================================

columns_to_drop = [
    "Patient_ID",

    # Fitur duplikat
    "Forgetfulness",
    "Balance_Problems",
    "Muscle_Atrophy",
    "Swallowing_Difficulty",
    "REM_Sleep_Behavior_Disorder",
    "Constipation",
    "Loss_of_Smell",

    # Fitur yang berpotensi menyebabkan target leakage
    "Disease_Stage",
    "Disease_Severity"
]


# ==========================================
# 3. KNN CLASSIFICATION
# Target: Diagnosis
# ==========================================

y_knn = df["Diagnosis"]

X_knn = df.drop(
    columns=columns_to_drop + ["Diagnosis"],
    errors="ignore"
)

print("\n" + "=" * 60)
print("KNN CLASSIFICATION")
print("=" * 60)

print("Target: Diagnosis")
print("X_knn shape:", X_knn.shape)
print("y_knn shape:", y_knn.shape)

print("\nDiagnosis distribution:")
print(y_knn.value_counts())

print(
    "\nMMSE_Score included:",
    "MMSE_Score" in X_knn.columns
)


# ==========================================
# 4. DECISION TREE REGRESSION - BASELINE
# Target: MMSE_Score
# ==========================================

y_dt = df["MMSE_Score"]

# Baseline menggunakan semua fitur yang diperbolehkan,
# termasuk MoCA_Score dan CDR_Score.

X_dt_baseline = df.drop(
    columns=columns_to_drop + ["Diagnosis", "MMSE_Score"],
    errors="ignore"
)


# ==========================================
# 5. ABLATION STUDY
# ==========================================

# Skenario 1: Tanpa MoCA_Score
X_dt_without_moca = X_dt_baseline.drop(
    columns=["MoCA_Score"]
)

# Skenario 2: Tanpa CDR_Score
X_dt_without_cdr = X_dt_baseline.drop(
    columns=["CDR_Score"]
)

# Skenario 3: Tanpa MoCA_Score dan CDR_Score
X_dt_without_both = X_dt_baseline.drop(
    columns=["MoCA_Score", "CDR_Score"]
)


# ==========================================
# 6. DISPLAY DECISION TREE FEATURE SETS
# ==========================================

print("\n" + "=" * 60)
print("DECISION TREE REGRESSION")
print("=" * 60)

print("Target: MMSE_Score")
print("y_dt shape:", y_dt.shape)

print("\nTarget statistics:")
print(y_dt.describe())

print("\nFeature scenarios:")

scenarios = {
    "Baseline": X_dt_baseline,
    "Without MoCA": X_dt_without_moca,
    "Without CDR": X_dt_without_cdr,
    "Without MoCA and CDR": X_dt_without_both
}

for scenario_name, features in scenarios.items():
    print(f"\n{scenario_name}")
    print("Number of features:", features.shape[1])
    print("Dataset shape:", features.shape)


# ==========================================
# 7. VERIFY TARGET AND FEATURE SEPARATION
# ==========================================

print("\n" + "=" * 60)
print("FEATURE VALIDATION")
print("=" * 60)

print(
    "Diagnosis included in Decision Tree:",
    "Diagnosis" in X_dt_baseline.columns
)

print(
    "MMSE_Score included in Decision Tree:",
    "MMSE_Score" in X_dt_baseline.columns
)

print(
    "MoCA_Score included in baseline:",
    "MoCA_Score" in X_dt_baseline.columns
)

print(
    "CDR_Score included in baseline:",
    "CDR_Score" in X_dt_baseline.columns
)

print(
    "MoCA_Score included without MoCA:",
    "MoCA_Score" in X_dt_without_moca.columns
)

print(
    "CDR_Score included without CDR:",
    "CDR_Score" in X_dt_without_cdr.columns
)

print(
    "MoCA and CDR included without both:",
    "MoCA_Score" in X_dt_without_both.columns
    or "CDR_Score" in X_dt_without_both.columns
)

print("\nPreparation completed successfully.")
