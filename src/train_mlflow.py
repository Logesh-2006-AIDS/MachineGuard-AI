from pathlib import Path
import hashlib

import pandas as pd
import mlflow
import mlflow.sklearn

from mlflow.models import infer_signature

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score,
    confusion_matrix
)

from pipeline import build_pipeline
from mlflow_utils import setup_mlflow


# Initialize MLflow
setup_mlflow()

# Project paths
ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT_DIR / "data" / "processed"

TARGET = "Machine failure"

THRESHOLD = 0.50

# Load datasets
train_path = DATA_DIR / "train.csv"
val_path = DATA_DIR / "validation.csv"

train_df = pd.read_csv(train_path)
val_df = pd.read_csv(val_path)

# Separate features and target
X_train = train_df.drop(columns=[TARGET])
y_train = train_df[TARGET]

X_val = val_df.drop(columns=[TARGET])
y_val = val_df[TARGET]


# Define classifiers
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


# Train models with experiment tracking
for model_name, model in models.items():

    print(f"\nTraining {model_name}...")

    with mlflow.start_run(
        run_name=model_name
    ) as run:

        # Create model pipeline
        pipeline = build_pipeline(model)

        # Log metadata
        mlflow.set_tags({
            "project": "MachineGuard AI",
            "algorithm": model_name,
            "stage": "development",
            "dataset": "AI4I 2020"
        })

        # Log training configuration
        mlflow.log_params({
            "model_name": model_name,
            "training_records": len(X_train),
            "validation_records": len(X_val),
            "input_features": X_train.shape[1],
            "threshold": THRESHOLD,
            "split_random_state": 42
        })

        # Log model-specific parameters
        mlflow.log_params(model.get_params())

        # Track dataset fingerprints
        mlflow.log_params({
            "train_data_sha256": hashlib.sha256(
                train_path.read_bytes()
            ).hexdigest(),

            "validation_data_sha256": hashlib.sha256(
                val_path.read_bytes()
            ).hexdigest()
        })

        # Train model
        pipeline.fit(X_train, y_train)

        # Generate predictions
        probabilities = pipeline.predict_proba(
            X_val
        )[:, 1]

        predictions = (
            probabilities >= THRESHOLD
        ).astype(int)

        # Calculate evaluation metrics
        metrics = {

            "accuracy": accuracy_score(
                y_val, predictions
            ),

            "precision": precision_score(
                y_val,
                predictions,
                zero_division=0
            ),

            "recall": recall_score(
                y_val,
                predictions,
                zero_division=0
            ),

            "f1_score": f1_score(
                y_val,
                predictions,
                zero_division=0
            ),

            "average_precision":
                average_precision_score(
                    y_val, probabilities
                ),

            "roc_auc": roc_auc_score(
                y_val, probabilities
            )
        }

        # Log metrics to MLflow
        mlflow.log_metrics(metrics)

        # Create confusion matrix
        tn, fp, fn, tp = confusion_matrix(
            y_val,
            predictions,
            labels=[0, 1]
        ).ravel()

        mlflow.log_metrics({
            "true_positive": int(tp),
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn)
        })

        # Create model signature
        signature = infer_signature(
            X_train,
            pipeline.predict(X_train)
        )

        # Log trained model
        model_info = mlflow.sklearn.log_model(
    sk_model=pipeline,
    name="model",
    signature=signature,
    input_example=X_train.head(3),
    serialization_format="skops",
    skops_trusted_types=["sklearn.tree._tree.Tree"]
)

        # Save feature information
        mlflow.log_dict(
            {
                "features": X_train.columns.tolist(),
                "target": TARGET
            },
            "feature_schema.json"
        )

        # Save results
        results.append({
            "Model": model_name,
            "Run ID": run.info.run_id,
            **metrics
        })

        print(f"Run ID: {run.info.run_id}")

        for metric, value in metrics.items():

            print(f"{metric}: {value:.4f}")

        print("Experiment logged successfully!")


# Compare all experiments
results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="f1_score",
    ascending=False
)

print("\n===== MLFLOW EXPERIMENT COMPARISON =====")

print(results_df.to_string(index=False))

print("\n===== BEST EXPERIMENT =====")

print(results_df.iloc[0].to_string())

print("\nAll experiments completed successfully!")