
import os
import pandas as pd

BASE_PATH = "dataset/processed"

SPLITS = ["train", "validation", "test"]

SCENARIOS = {
    "knn": {
        "folder": "knn",
        "target": "Diagnosis",
        "required_features": ["MMSE_Score"],
        "forbidden_features": ["Diagnosis"]
    },
    "baseline": {
        "folder": "decision_tree/baseline",
        "target": "MMSE_Score",
        "required_features": ["MoCA_Score", "CDR_Score"],
        "forbidden_features": ["Diagnosis", "MMSE_Score"]
    },
    "without_moca": {
        "folder": "decision_tree/without_moca",
        "target": "MMSE_Score",
        "required_features": ["CDR_Score"],
        "forbidden_features": ["Diagnosis", "MMSE_Score", "MoCA_Score"]
    },
    "without_cdr": {
        "folder": "decision_tree/without_cdr",
        "target": "MMSE_Score",
        "required_features": ["MoCA_Score"],
        "forbidden_features": ["Diagnosis", "MMSE_Score", "CDR_Score"]
    },
    "without_moca_cdr": {
        "folder": "decision_tree/without_moca_cdr",
        "target": "MMSE_Score",
        "required_features": [],
        "forbidden_features": ["Diagnosis", "MMSE_Score", "MoCA_Score", "CDR_Score"]
    }
}


def feature_exists(columns, feature_name):
    for column in columns:
        original_name = column.split("__")[-1]

        if original_name == feature_name:
            return True

    return False


def validate_scenario(name, config):
    print("\n" + "=" * 65)
    print(f"VALIDATING: {name.upper()}")
    print("=" * 65)

    folder = os.path.join(BASE_PATH, config["folder"])

    feature_columns = {}
    all_passed = True

    for split in SPLITS:
        feature_path = os.path.join(
            folder, f"{split}_features.csv"
        )

        target_path = os.path.join(
            folder, f"{split}_target.csv"
        )

        print(f"\nChecking {split.upper()}...")

        if not os.path.exists(feature_path):
            print("FAILED: Feature file not found.")
            all_passed = False
            continue

        if not os.path.exists(target_path):
            print("FAILED: Target file not found.")
            all_passed = False
            continue

        X = pd.read_csv(feature_path)
        y = pd.read_csv(target_path)

        feature_columns[split] = list(X.columns)

        print(f"Feature shape: {X.shape}")
        print(f"Target shape: {y.shape}")

        # Check jumlah baris
        if len(X) == len(y):
            print("PASS: Feature and target row counts match.")
        else:
            print("FAILED: Feature and target row counts differ.")
            all_passed = False

        # Check missing values
        missing_X = X.isnull().sum().sum()
        missing_y = y.isnull().sum().sum()

        if missing_X == 0 and missing_y == 0:
            print("PASS: No missing values.")
        else:
            print(
                f"FAILED: Missing values found. "
                f"Features={missing_X}, Target={missing_y}"
            )
            all_passed = False

        # Check target column
        if list(y.columns) == [config["target"]]:
            print("PASS: Target column is correct.")
        else:
            print(
                f"FAILED: Expected target "
                f"{config['target']}, found {list(y.columns)}"
            )
            all_passed = False

        # Check forbidden features
        for feature in config["forbidden_features"]:
            if feature_exists(X.columns, feature):
                print(f"FAILED: Forbidden feature found: {feature}")
                all_passed = False

        # Check required features
        for feature in config["required_features"]:
            if not feature_exists(X.columns, feature):
                print(f"FAILED: Required feature missing: {feature}")
                all_passed = False

    # Check consistency of feature columns across splits
    if len(feature_columns) == 3:
        train_columns = feature_columns["train"]

        if (
            train_columns == feature_columns["validation"]
            and train_columns == feature_columns["test"]
        ):
            print("\nPASS: Feature columns are consistent across splits.")
        else:
            print("\nFAILED: Feature columns differ across splits.")
            all_passed = False

    print("\n" + "-" * 65)

    if all_passed:
        print(f"RESULT: {name.upper()} PASSED")
    else:
        print(f"RESULT: {name.upper()} NEEDS CHECKING")

    return all_passed


def main():
    print("=" * 65)
    print("FINAL PREPROCESSING VALIDATION")
    print("=" * 65)

    results = {}

    for name, config in SCENARIOS.items():
        results[name] = validate_scenario(name, config)

    print("\n" + "=" * 65)
    print("FINAL SUMMARY")
    print("=" * 65)

    for name, passed in results.items():
        status = "PASSED" if passed else "FAILED"
        print(f"{name}: {status}")

    if all(results.values()):
        print("\nALL VALIDATIONS PASSED!")
        print("Processed datasets are ready for model handoff.")
    else:
        print("\nSOME VALIDATIONS FAILED.")
        print("Check the messages above before handing off the data.")


if __name__ == "__main__":
    main()
