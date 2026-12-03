from pathlib import Path

import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    precision_recall_curve,
    average_precision_score,
    roc_curve,
    roc_auc_score
)

# Project paths
ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT_DIR / "data" / "processed"
MODEL_PATH = ROOT_DIR / "models" / "best_model.joblib"
OUTPUT_DIR = ROOT_DIR / "artifacts" / "evaluation"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "Machine failure"

# Load trained model
model = joblib.load(MODEL_PATH)

# Load validation dataset
df = pd.read_csv(DATA_DIR / "validation.csv")

X = df.drop(columns=[TARGET])
y = df[TARGET]

# Generate predictions
predictions = model.predict(X)
probabilities = model.predict_proba(X)[:, 1]

# Classification report
print("\n===== CLASSIFICATION REPORT =====")

report = classification_report(
    y,
    predictions,
    target_names=["Healthy", "Failure"],
    zero_division=0
)

print(report)

# Confusion matrix
cm = confusion_matrix(y, predictions)

print("\n===== CONFUSION MATRIX =====")
print(cm)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Healthy", "Failure"],
    yticklabels=["Healthy", "Failure"]
)

plt.title("Random Forest Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.tight_layout()

plt.savefig(OUTPUT_DIR / "confusion_matrix.png")
plt.close()

# Precision-recall curve
precision, recall, thresholds = precision_recall_curve(
    y, probabilities
)

ap = average_precision_score(y, probabilities)

plt.figure(figsize=(8, 6))

plt.plot(recall, precision, label=f"AP = {ap:.4f}")

plt.axhline(
    y=y.mean(),
    linestyle="--",
    label="Baseline"
)

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(OUTPUT_DIR / "precision_recall_curve.png")
plt.close()

# ROC curve
fpr, tpr, roc_thresholds = roc_curve(y, probabilities)

auc = roc_auc_score(y, probabilities)

plt.figure(figsize=(8, 6))

plt.plot(fpr, tpr, label=f"ROC-AUC = {auc:.4f}")
plt.plot([0, 1], [0, 1], linestyle="--")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.tight_layout()

plt.savefig(OUTPUT_DIR / "roc_curve.png")
plt.close()

# Save evaluation report
(OUTPUT_DIR / "classification_report.txt").write_text(
    report,
    encoding="utf-8"
)

print(f"\nAverage Precision: {ap:.4f}")
print(f"ROC-AUC Score: {auc:.4f}")

print("\nModel evaluation completed!")
print(f"Reports saved at: {OUTPUT_DIR}")