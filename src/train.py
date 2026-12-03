from pathlib import Path

import pandas as pd
import joblib

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score
)

from pipeline import build_pipeline


# Project paths
ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT_DIR / "data" / "processed"
MODEL_DIR = ROOT_DIR / "models"
ARTIFACT_DIR = ROOT_DIR / "artifacts"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "Machine failure"


# Load datasets
train_df = pd.read_csv(DATA_DIR / "train.csv")
val_df = pd.read_csv(DATA_DIR / "validation.csv")


# Separate features and target
X_train = train_df.drop(columns=[TARGET])
y_train = train_df[TARGET]

X_val = val_df.drop(columns=[TARGET])
y_val = val_df[TARGET]


# Define machine learning models
models = {

    "Dummy Classifier": DummyClassifier(
        strategy="most_frequent"
    ),

    "Logistic Regression": LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=42
    ),

    "Decision Tree": DecisionTreeClassifier(
        class_weight="balanced",
        max_depth=8,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
}


results = []

best_model = None
best_model_name = None
best_f1 = -1


# Train and evaluate each model
for model_name, model in models.items():

    print(f"\nTraining {model_name}...")

    pipeline = build_pipeline(model)

    # Train preprocessing and model
    pipeline.fit(X_train, y_train)

    # Validation predictions
    predictions = pipeline.predict(X_val)

    probabilities = pipeline.predict_proba(X_val)[:, 1]

    # Calculate metrics
    accuracy = accuracy_score(y_val, predictions)

    precision = precision_score(
        y_val, predictions, zero_division=0
    )

    recall = recall_score(
        y_val, predictions, zero_division=0
    )

    f1 = f1_score(
        y_val, predictions, zero_division=0
    )

    average_precision = average_precision_score(
        y_val, probabilities
    )

    # Store evaluation results
    results.append({
        "Model": model_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "Average Precision": average_precision
    })

    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")
    print(f"Average Precision: {average_precision:.4f}")

    # Select best model using validation F1 score
    if f1 > best_f1:

        best_f1 = f1
        best_model = pipeline
        best_model_name = model_name


# Create comparison report
results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="F1 Score",
    ascending=False
)

print("\n===== MODEL COMPARISON =====")
print(results_df.to_string(index=False))


# Save comparison results
results_df.to_csv(
    ARTIFACT_DIR / "model_comparison.csv",
    index=False
)


# Save best model pipeline
joblib.dump(
    best_model,
    MODEL_DIR / "best_model.joblib"
)


print("\n===== BEST MODEL =====")
print(f"Model: {best_model_name}")
print(f"Validation F1 Score: {best_f1:.4f}")

print("\nModel saved successfully!")
print("Training completed!")