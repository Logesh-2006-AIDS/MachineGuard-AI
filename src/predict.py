import pandas as pd
import mlflow.sklearn

from mlflow.tracking import MlflowClient
from mlflow_utils import setup_mlflow


config = setup_mlflow()

client = MlflowClient()

MODEL_NAME = config["model_registry_name"]


# Resolve champion model version
model_version = client.get_model_version_by_alias(
    name=MODEL_NAME,
    alias="champion"
)


# Load the exact resolved version
MODEL_URI = (
    f"models:/{MODEL_NAME}/{model_version.version}"
)

model = mlflow.sklearn.load_model(MODEL_URI)


# Load threshold from model version metadata
threshold = float(
    model_version.tags["classification_threshold"]
)


# Example sensor readings
sensor_data = pd.DataFrame([
    {
        "Type": "M",
        "Air temperature": 298.1,
        "Process temperature": 308.6,
        "Rotational speed": 1551,
        "Torque": 42.8,
        "Tool wear": 0
    },
    {
        "Type": "L",
        "Air temperature": 303.5,
        "Process temperature": 310.5,
        "Rotational speed": 1400,
        "Torque": 65.0,
        "Tool wear": 220
    }
])


# Generate failure scores
scores = model.predict_proba(sensor_data)[:, 1]


print("\n===== MODEL INFORMATION =====")

print("Model:", MODEL_NAME)
print("Version:", model_version.version)
print("Threshold:", threshold)


print("\n===== MACHINE PREDICTIONS =====")


for index, score in enumerate(scores):

    prediction = int(score >= threshold)

    status = (
        "Failure Detected"
        if prediction == 1
        else "Healthy"
    )

    print(f"\nMachine {index + 1}")
    print(f"Failure Score: {score * 100:.2f}%")
    print(f"Prediction: {status}")