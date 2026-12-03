from pathlib import Path

import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# Project paths
ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT_DIR / "data" / "processed"
MODEL_PATH = ROOT_DIR / "models" / "best_model.joblib"
OUTPUT_DIR = ROOT_DIR / "artifacts" / "evaluation"
CONFIG_DIR = ROOT_DIR / "configs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CONFIG_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "Machine failure"

# Load model and validation data
model = joblib.load(MODEL_PATH)

df = pd.read_csv(DATA_DIR / "validation.csv")

X = df.drop(columns=[TARGET])
y = df[TARGET]

# Generate failure scores
probabilities = model.predict_proba(X)[:, 1]

# Candidate thresholds
thresholds = np.linspace(0.05, 0.95, 91)

results = []

# Evaluate every threshold
for threshold in thresholds:

    predictions = (probabilities >= threshold).astype(int)

    results.append({
        "Threshold": round(float(threshold), 2),

        "Accuracy": accuracy_score(
            y, predictions
        ),

        "Precision": precision_score(
            y, predictions, zero_division=0
        ),

        "Recall": recall_score(
            y, predictions, zero_division=0
        ),

        "F1 Score": f1_score(
            y, predictions, zero_division=0
        )
    })

results_df = pd.DataFrame(results)

# Select best threshold using F1 score
best_result = results_df.sort_values(
    by=["F1 Score", "Recall"],
    ascending=False
).iloc[0]

best_threshold = float(best_result["Threshold"])

# Default threshold performance
default_result = results_df.loc[
    results_df["Threshold"] == 0.5
].iloc[0]

print("\n===== DEFAULT THRESHOLD =====")
print(default_result)

print("\n===== OPTIMIZED THRESHOLD =====")
print(best_result)

# Optimized predictions
predictions = (
    probabilities >= best_threshold
).astype(int)

print("\n===== OPTIMIZED CONFUSION MATRIX =====")
print(confusion_matrix(y, predictions))

# Save threshold comparison
results_df.to_csv(
    OUTPUT_DIR / "threshold_comparison.csv",
    index=False
)

# Visualize performance
plt.figure(figsize=(10, 6))

plt.plot(
    results_df["Threshold"],
    results_df["Precision"],
    label="Precision"
)

plt.plot(
    results_df["Threshold"],
    results_df["Recall"],
    label="Recall"
)

plt.plot(
    results_df["Threshold"],
    results_df["F1 Score"],
    label="F1 Score"
)

plt.axvline(
    best_threshold,
    linestyle="--",
    label=f"Best Threshold = {best_threshold:.2f}"
)

plt.xlabel("Classification Threshold")
plt.ylabel("Metric Score")
plt.title("Classification Threshold Optimization")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "threshold_optimization.png"
)

plt.close()

# Save optimized threshold configuration
config = {
    "model_name": "Random Forest",
    "threshold": best_threshold,
    "selection_metric": "validation_f1",
    "validation_f1": float(best_result["F1 Score"])
}

with open(
    CONFIG_DIR / "model_config.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(config, file, indent=4)

print("\nThreshold optimization completed!")
print(f"Best threshold: {best_threshold:.2f}")
print("Configuration saved successfully!")