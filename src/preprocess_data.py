from pathlib import Path
import pandas as pd

from sklearn.model_selection import train_test_split
from validate_data import validate_data

ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT_DIR / "data" / "raw" / "ai4i2020.csv"
OUTPUT_DIR = ROOT_DIR / "data" / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Input features
FEATURES = [
    "Type",
    "Air temperature",
    "Process temperature",
    "Rotational speed",
    "Torque",
    "Tool wear"
]

TARGET = "Machine failure"

# Load dataset
df = pd.read_csv(DATA_PATH)

# Validate before preprocessing
validate_data(df)

# Select required columns
df = df[FEATURES + [TARGET]].copy()

# Split training and temporary dataset
train_df, temp_df = train_test_split(
    df,
    test_size=0.30,
    random_state=42,
    stratify=df[TARGET]
)

# Split validation and testing datasets
val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    random_state=42,
    stratify=temp_df[TARGET]
)

# Save datasets
train_df.to_csv(OUTPUT_DIR / "train.csv", index=False)
val_df.to_csv(OUTPUT_DIR / "validation.csv", index=False)
test_df.to_csv(OUTPUT_DIR / "test.csv", index=False)

print("\n===== PREPROCESSING COMPLETED =====")

print("Training dataset:", train_df.shape)
print("Validation dataset:", val_df.shape)
print("Testing dataset:", test_df.shape)

print("\n===== TRAINING DISTRIBUTION =====")
print(train_df[TARGET].value_counts())

print("\n===== VALIDATION DISTRIBUTION =====")
print(val_df[TARGET].value_counts())

print("\n===== TESTING DISTRIBUTION =====")
print(test_df[TARGET].value_counts())

print("\nProcessed datasets saved successfully!")