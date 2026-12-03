from pathlib import Path
import json

import mlflow
import mlflow.sklearn

from mlflow.tracking import MlflowClient
from mlflow_utils import setup_mlflow


ROOT_DIR = Path(__file__).resolve().parent.parent

CONFIG_PATH = ROOT_DIR / "configs" / "model_config.json"

# Configure MLflow
config = setup_mlflow()

client = MlflowClient()

MODEL_NAME = config["model_registry_name"]

BEST_RUN_ID = "a4abb7f0ea8848eaa3758dde183f2a50"


# Retrieve the selected experiment run
run = client.get_run(BEST_RUN_ID)

if run.info.status != "FINISHED":
    raise RuntimeError("Selected training run is not finished")


print("\n===== SELECTED EXPERIMENT =====")

print("Run ID:", BEST_RUN_ID)
print("Algorithm:", run.data.params["model_name"])
print("F1 Score:", run.data.metrics["f1_score"])


# Find the experiment
experiment = client.get_experiment_by_name(
    config["experiment_name"]
)


# Find models logged by the selected run
logged_models = mlflow.search_logged_models(
    experiment_ids=[experiment.experiment_id],
    filter_string=f"source_run_id = '{BEST_RUN_ID}'",
    output_format="list"
)


if len(logged_models) != 1:
    raise RuntimeError(
        "Expected exactly one logged model for this run"
    )


logged_model = logged_models[0]

MODEL_URI = f"models:/{logged_model.model_id}"

print("\nLogged Model ID:", logged_model.model_id)
print("Model URI:", MODEL_URI)


# Load optimized threshold
with open(CONFIG_PATH, encoding="utf-8") as file:
    model_config = json.load(file)

threshold = model_config["threshold"]


# Verify that the logged model can be loaded
mlflow.sklearn.load_model(MODEL_URI)

print("Model loading verification passed!")


# Register the model
registered_model = mlflow.register_model(
    model_uri=MODEL_URI,
    name=MODEL_NAME
)

version = registered_model.version


# Update registered model description
client.update_registered_model(
    name=MODEL_NAME,
    description=(
        "MachineGuard AI industrial machine failure "
        "classification model."
    )
)


# Update model version description
client.update_model_version(
    name=MODEL_NAME,
    version=version,
    description=(
        "Random Forest pipeline trained on the "
        "AI4I 2020 predictive maintenance dataset."
    )
)


# Attach model version metadata
tags = {
    "algorithm": "Random Forest",
    "dataset": "AI4I 2020",
    "framework": "scikit-learn",
    "classification_threshold": str(threshold),
    "source_run_id": BEST_RUN_ID,
    "validation_f1_default": str(
        run.data.metrics["f1_score"]
    )
}

for key, value in tags.items():

    client.set_model_version_tag(
        name=MODEL_NAME,
        version=version,
        key=key,
        value=value
    )


print("\n===== MODEL REGISTERED =====")

print("Model Name:", MODEL_NAME)
print("Model Version:", version)
print("Threshold:", threshold)

print("\nModel registration completed successfully!")