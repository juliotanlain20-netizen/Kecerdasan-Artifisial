
import os
import pandas as pd
import sklearn

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ==========================================
# 1. LOAD DATASET
# ==========================================

print("=" * 65)
print("MODEL PREPROCESSING")
print("=" * 65)

print("Scikit-learn version:", sklearn.__version__)

train_df = pd.read_csv("dataset/train/train.csv")
validation_df = pd.read_csv("dataset/validation/validation.csv")
test_df = pd.read_csv("dataset/test/test.csv")

print("\nDataset loaded successfully.")
print("Train:", train_df.shape)
print("Validation:", validation_df.shape)
print("Test:", test_df.shape)


# ==========================================
# 2. DEFINE UNUSED FEATURES
# ==========================================

columns_to_drop = [
    "Patient_ID",

    # Duplicate features
    "Forgetfulness",
    "Balance_Problems",
    "Muscle_Atrophy",
    "Swallowing_Difficulty",
    "REM_Sleep_Behavior_Disorder",
    "Constipation",
    "Loss_of_Smell",

    # Potential target leakage
    "Disease_Stage",
    "Disease_Severity"
]


# ==========================================
# 3. CHECK DATASET CONSISTENCY
# ==========================================

if list(train_df.columns) != list(validation_df.columns):
    raise ValueError("Train and validation columns do not match.")

if list(train_df.columns) != list(test_df.columns):
    raise ValueError("Train and test columns do not match.")

print("\nDataset column consistency: PASSED")


# ==========================================
# 4. PREPROCESSING FUNCTION
# ==========================================

def preprocess_and_save(
    X_train,
    X_validation,
    X_test,
    y_train,
    y_validation,
    y_test,
    output_folder,
    use_scaling
):

    # --------------------------------------
    # Identify feature types from train
    # --------------------------------------

    numeric_features = X_train.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_features = X_train.select_dtypes(
        exclude=["number"]
    ).columns.tolist()

    binary_features = []
    continuous_features = []

    for column in numeric_features:

        unique_values = set(
            X_train[column].dropna().unique()
        )

        if unique_values.issubset({0, 1}):
            binary_features.append(column)
        else:
            continuous_features.append(column)

    print("\nFeature types:")
    print("Binary:", len(binary_features))
    print("Continuous:", len(continuous_features))
    print("Categorical:", len(categorical_features))

    # --------------------------------------
    # Binary preprocessing
    # --------------------------------------

    binary_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median")
            )
        ]
    )

    # --------------------------------------
    # Continuous preprocessing
    # --------------------------------------

    continuous_steps = [
        ("imputer", SimpleImputer(strategy="median"))
    ]

    if use_scaling:
        continuous_steps.append(
            ("scaler", StandardScaler())
        )

    continuous_pipeline = Pipeline(
        steps=continuous_steps
    )

    # --------------------------------------
    # Categorical preprocessing
    # --------------------------------------

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="constant",
                    fill_value="Unknown"
                )
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False
                )
            )
        ]
    )

    # --------------------------------------
    # Combine all transformers
    # --------------------------------------

    transformers = []

    if binary_features:
        transformers.append(
            ("binary", binary_pipeline, binary_features)
        )

    if continuous_features:
        transformers.append(
            ("continuous", continuous_pipeline, continuous_features)
        )

    if categorical_features:
        transformers.append(
            (
                "categorical",
                categorical_pipeline,
                categorical_features
            )
        )

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop"
    )

    # --------------------------------------
    # Fit on train only
    # --------------------------------------

    X_train_processed = preprocessor.fit_transform(
        X_train
    )

    # Transform validation and test
    X_validation_processed = preprocessor.transform(
        X_validation
    )

    X_test_processed = preprocessor.transform(
        X_test
    )

    # --------------------------------------
    # Get transformed feature names
    # --------------------------------------

    feature_names = preprocessor.get_feature_names_out()

    X_train_processed = pd.DataFrame(
        X_train_processed,
        columns=feature_names
    )

    X_validation_processed = pd.DataFrame(
        X_validation_processed,
        columns=feature_names
    )

    X_test_processed = pd.DataFrame(
        X_test_processed,
        columns=feature_names
    )

    # --------------------------------------
    # Save processed features
    # --------------------------------------

    os.makedirs(output_folder, exist_ok=True)

    X_train_processed.to_csv(
        f"{output_folder}/train_features.csv",
        index=False
    )

    X_validation_processed.to_csv(
        f"{output_folder}/validation_features.csv",
        index=False
    )

    X_test_processed.to_csv(
        f"{output_folder}/test_features.csv",
        index=False
    )

    # --------------------------------------
    # Save targets separately
    # --------------------------------------

    y_train.to_csv(
        f"{output_folder}/train_target.csv",
        index=False
    )

    y_validation.to_csv(
        f"{output_folder}/validation_target.csv",
        index=False
    )

    y_test.to_csv(
        f"{output_folder}/test_target.csv",
        index=False
    )

    # --------------------------------------
    # Display results
    # --------------------------------------

    print("\nOutput folder:", output_folder)
    print("Target:", y_train.name)

    print("Train:", X_train_processed.shape)
    print("Validation:", X_validation_processed.shape)
    print("Test:", X_test_processed.shape)

    print("Scaling:", "Applied to continuous features" if use_scaling
          else "Not applied")

    print("\nRemaining missing values:")
    print("Train:", X_train_processed.isnull().sum().sum())
    print("Validation:", X_validation_processed.isnull().sum().sum())
    print("Test:", X_test_processed.isnull().sum().sum())

    return preprocessor


# ==========================================
# 5. KNN CLASSIFICATION
# Target: Diagnosis
# ==========================================

print("\n" + "=" * 65)
print("KNN CLASSIFICATION PREPROCESSING")
print("=" * 65)

X_knn_train = train_df.drop(
    columns=columns_to_drop + ["Diagnosis"],
    errors="ignore"
)

X_knn_validation = validation_df.drop(
    columns=columns_to_drop + ["Diagnosis"],
    errors="ignore"
)

X_knn_test = test_df.drop(
    columns=columns_to_drop + ["Diagnosis"],
    errors="ignore"
)

y_knn_train = train_df["Diagnosis"].rename("Diagnosis")
y_knn_validation = validation_df["Diagnosis"].rename("Diagnosis")
y_knn_test = test_df["Diagnosis"].rename("Diagnosis")

if (
    y_knn_train.isnull().any()
    or y_knn_validation.isnull().any()
    or y_knn_test.isnull().any()
):
    raise ValueError("KNN target contains missing values.")

knn_preprocessor = preprocess_and_save(
    X_knn_train,
    X_knn_validation,
    X_knn_test,
    y_knn_train,
    y_knn_validation,
    y_knn_test,
    "dataset/processed/knn",
    use_scaling=True
)


# ==========================================
# 6. DECISION TREE REGRESSION
# Target: MMSE_Score
# ==========================================

print("\n" + "=" * 65)
print("DECISION TREE REGRESSION PREPROCESSING")
print("=" * 65)

X_dt_train = train_df.drop(
    columns=columns_to_drop + ["Diagnosis", "MMSE_Score"],
    errors="ignore"
)

X_dt_validation = validation_df.drop(
    columns=columns_to_drop + ["Diagnosis", "MMSE_Score"],
    errors="ignore"
)

X_dt_test = test_df.drop(
    columns=columns_to_drop + ["Diagnosis", "MMSE_Score"],
    errors="ignore"
)

y_dt_train = train_df["MMSE_Score"].rename("MMSE_Score")
y_dt_validation = validation_df["MMSE_Score"].rename("MMSE_Score")
y_dt_test = test_df["MMSE_Score"].rename("MMSE_Score")

if (
    y_dt_train.isnull().any()
    or y_dt_validation.isnull().any()
    or y_dt_test.isnull().any()
):
    raise ValueError("Decision Tree target contains missing values.")


# ==========================================
# 7. ABLATION SCENARIOS
# ==========================================

dt_scenarios = {
    "baseline": [],
    "without_moca": ["MoCA_Score"],
    "without_cdr": ["CDR_Score"],
    "without_moca_cdr": ["MoCA_Score", "CDR_Score"]
}


# ==========================================
# 8. PROCESS EACH DT SCENARIO
# ==========================================

dt_preprocessors = {}

for scenario_name, features_to_remove in dt_scenarios.items():

    print("\n" + "-" * 65)
    print("Scenario:", scenario_name)
    print("-" * 65)

    X_train_scenario = X_dt_train.drop(
        columns=features_to_remove
    )

    X_validation_scenario = X_dt_validation.drop(
        columns=features_to_remove
    )

    X_test_scenario = X_dt_test.drop(
        columns=features_to_remove
    )

    preprocessor = preprocess_and_save(
        X_train_scenario,
        X_validation_scenario,
        X_test_scenario,
        y_dt_train,
        y_dt_validation,
        y_dt_test,
        f"dataset/processed/decision_tree/{scenario_name}",
        use_scaling=False
    )

    dt_preprocessors[scenario_name] = preprocessor


# ==========================================
# 9. FINAL SUMMARY
# ==========================================

print("\n" + "=" * 65)
print("PREPROCESSING COMPLETED")
print("=" * 65)

print("\nKNN:")
print("- Target: Diagnosis")
print("- Binary features: Not scaled")
print("- Continuous features: StandardScaler")
print("- Categorical features: One-Hot Encoding")

print("\nDecision Tree Regression:")
print("- Target: MMSE_Score")
print("- Scaling: Not applied")

print("\nAblation scenarios:")

for scenario_name in dt_scenarios:
    print("-", scenario_name)

print("\nAll processed datasets have been saved.")
print("Output location: dataset/processed/")
