from pathlib import Path

import json
import joblib
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    ROOT_DIR / "data" / "processed" / "test.csv"
)

MODEL_PATH = (
    ROOT_DIR / "models" / "best_model.joblib"
)

CONFIG_PATH = (
    ROOT_DIR / "configs" / "model_config.json"
)

OUTPUT_DIR = ROOT_DIR / "artifacts" / "evaluation"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load model
model = joblib.load(MODEL_PATH)

# Load threshold
with open(CONFIG_PATH, encoding="utf-8") as file:
    config = json.load(file)

threshold = config["threshold"]

# Load untouched test dataset
df = pd.read_csv(DATA_PATH)

X = df.drop(columns=["Machine failure"])
y = df["Machine failure"]

probabilities = model.predict_proba(X)[:, 1]

# Compare default and optimized thresholds
results = []

for name, value in [
    ("Default", 0.5),
    ("Optimized", threshold)
]:

    predictions = (probabilities >= value).astype(int)

    metrics = {
        "Strategy": name,
        "Threshold": value,
        "Accuracy": accuracy_score(y, predictions),
        "Precision": precision_score(
            y, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y, predictions, zero_division=0
        ),
        "F1 Score": f1_score(
            y, predictions, zero_division=0
        ),
        "Average Precision": average_precision_score(
            y, probabilities
        ),
        "ROC-AUC": roc_auc_score(y, probabilities)
    }

    results.append(metrics)

    print(f"\n===== {name.upper()} THRESHOLD =====")
    print(f"Threshold: {value}")

    print("\nConfusion Matrix:")
    print(confusion_matrix(y, predictions))

    print("\nClassification Report:")

    print(classification_report(
        y,
        predictions,
        target_names=["Healthy", "Failure"],
        zero_division=0
    ))

# Save test results
results_df = pd.DataFrame(results)

results_df.to_csv(
    OUTPUT_DIR / "test_results.csv",
    index=False
)

print("\n===== FINAL TEST COMPARISON =====")
print(results_df.to_string(index=False))

print("\nFinal model testing completed!")