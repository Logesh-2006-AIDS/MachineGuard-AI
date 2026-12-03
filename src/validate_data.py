from pathlib import Path
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "raw" / "ai4i2020.csv"

EXPECTED_COLUMNS = [
    "UID",
    "Product ID",
    "Type",
    "Air temperature",
    "Process temperature",
    "Rotational speed",
    "Torque",
    "Tool wear",
    "Machine failure",
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF"
]


def validate_data(df):

    print("Starting data validation...\n")

    # 1. Schema validation
    if set(df.columns) != set(EXPECTED_COLUMNS):
        raise ValueError("Dataset columns do not match expected schema")

    print("[PASS] Schema validation")

    # 2. Missing value validation
    if df.isnull().any().any():
        raise ValueError("Missing values detected")

    print("[PASS] No missing values")

    # 3. Duplicate validation
    if df.duplicated().any():
        raise ValueError("Duplicate records detected")

    print("[PASS] No duplicate records")

    # 4. Empty dataset validation
    if df.empty:
        raise ValueError("Dataset is empty")

    print("[PASS] Dataset is not empty")

    # 5. Numerical data type validation
    numeric_columns = [
        "Air temperature",
        "Process temperature",
        "Rotational speed",
        "Torque",
        "Tool wear"
    ]

    for column in numeric_columns:
        if not pd.api.types.is_numeric_dtype(df[column]):
            raise ValueError(f"Invalid data type: {column}")

    print("[PASS] Numerical data types")

    # 6. Target validation
    if set(df["Machine failure"].unique()) != {0, 1}:
        raise ValueError("Expected both binary target classes")

    print("[PASS] Target values")

    # 7. Category validation
    if not set(df["Type"].unique()).issubset({"L", "M", "H"}):
        raise ValueError("Invalid machine type")

    print("[PASS] Machine type categories")

    # 8. Basic sensor range validation
    for column in numeric_columns:
        if (df[column] < 0).any():
            raise ValueError(f"Negative sensor value: {column}")

    print("[PASS] Sensor range validation")

    print("\nAll data validation checks passed!")

    return True


if __name__ == "__main__":
    df = pd.read_csv(DATA_PATH)
    validate_data(df)