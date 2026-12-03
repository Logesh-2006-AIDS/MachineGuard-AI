from pathlib import Path

import pandas as pd
import joblib
import numpy as np
import mlflow.sklearn

from mlflow.tracking import MlflowClient
from sklearn.metrics import (
    f1_score,
    recall_score,
    precision_score
)

from mlflow_utils import setup_mlflow


ROOT_DIR = Path(__file__).resolve().parent.parent

config = setup_mlflow()

client = MlflowClient()

MODEL_NAME = config["model_registry_name"]

VERSION = "1"


# Retrieve registered model metadata
model_version = client.get_model_version(
    name=MODEL_NAME,
    version=VERSION
)

threshold = float(
    model_version.tags["classification_threshold"]
)


# Load registered model
model_uri = f"models:/{MODEL_NAME}/{VERSION}"

registered_model = mlflow.sklearn.load_model(
    model_uri
)


# Load original locally trained model
local_model = joblib.load(
    ROOT_DIR / "models" / "best_model.joblib"
)


# Load validation dataset
df = pd.read_csv(
    ROOT_DIR / "data" / "processed" / "validation.csv"
)

X = df.drop(columns=["Machine failure"])
y = df["Machine failure"]


# Generate prediction scores
registered_scores = registered_model.predict_proba(X)[:, 1]

local_scores = local_model.predict_proba(X)[:, 1]


# Verify model consistency
if not np.allclose(
    registered_scores,
    local_scores,
    rtol=0,
    atol=1e-10
):
    raise RuntimeError(
        "Registered model differs from the evaluated model"
    )

print("\n[PASS] Model consistency verification")


# Apply optimized threshold
predictions = (
    registered_scores >= threshold
).astype(int)


precision = precision_score(
    y, predictions, zero_division=0
)

recall = recall_score(
    y, predictions, zero_division=0
)

f1 = f1_score(
    y, predictions, zero_division=0
)


print("\n===== MODEL VALIDATION =====")

print(f"Threshold: {threshold}")
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1 Score: {f1:.4f}")


# Demonstration quality gates
if f1 < 0.65 or recall < 0.65:

    raise RuntimeError(
        "Model failed promotion quality gates"
    )


print("\n[PASS] Model quality gates")


# Store validation metrics as version metadata
client.set_model_version_tag(
    MODEL_NAME,
    VERSION,
    "validation_f1",
    str(f1)
)

client.set_model_version_tag(
    MODEL_NAME,
    VERSION,
    "validation_recall",
    str(recall)
)


# Assign champion alias
client.set_registered_model_alias(
    name=MODEL_NAME,
    alias="champion",
    version=VERSION
)


print("\n===== MODEL PROMOTED =====")

print("Model:", MODEL_NAME)
print("Version:", VERSION)
print("Alias: champion")

print("\nModel promotion completed successfully!")