from pathlib import Path
from time import perf_counter

import json
import pandas as pd
import mlflow
import mlflow.sklearn

from mlflow.tracking import MlflowClient

from backend.schemas import SensorInput


ROOT_DIR = Path(__file__).resolve().parent.parent

CONFIG_PATH = ROOT_DIR / "configs" / "mlflow_config.json"


class ModelService:

    def __init__(self):

        self.model = None
        self.model_name = None
        self.model_version = None
        self.threshold = None

    def load_model(self):

        with open(CONFIG_PATH, encoding="utf-8") as file:
            config = json.load(file)

        mlflow.set_tracking_uri(
            config["tracking_uri"]
        )

        client = MlflowClient()

        self.model_name = config["model_registry_name"]

        # Resolve champion model
        version = client.get_model_version_by_alias(
            name=self.model_name,
            alias="champion"
        )

        self.model_version = str(version.version)

        self.threshold = float(
            version.tags["classification_threshold"]
        )

        if not 0 <= self.threshold <= 1:
            raise ValueError("Invalid classification threshold")

        # Load exact registered version
        model_uri = (
            f"models:/{self.model_name}/"
            f"{self.model_version}"
        )

        self.model = mlflow.sklearn.load_model(
            model_uri
        )

        print("\n===== MODEL LOADED =====")
        print("Model:", self.model_name)
        print("Version:", self.model_version)
        print("Threshold:", self.threshold)

    def is_ready(self):

        return self.model is not None

    def predict(self, sensor: SensorInput):

        if not self.is_ready():
            raise RuntimeError("Model is not loaded")

        start_time = perf_counter()

        # Convert API input to training feature names
        features = pd.DataFrame([
            {
                "Type": sensor.machine_type,

                "Air temperature":
                    sensor.air_temperature,

                "Process temperature":
                    sensor.process_temperature,

                "Rotational speed":
                    sensor.rotational_speed,

                "Torque":
                    sensor.torque,

                "Tool wear":
                    sensor.tool_wear
            }
        ])

        # Generate failure score
        score = float(
            self.model.predict_proba(features)[0, 1]
        )

        prediction = int(
            score >= self.threshold
        )

        status = (
            "Failure Detected"
            if prediction == 1
            else "Healthy"
        )

        elapsed_time = (
            perf_counter() - start_time
        ) * 1000

        return {
            "machine_id": sensor.machine_id,

            "failure_score": score,

            "threshold": self.threshold,

            "prediction": prediction,

            "status": status,

            "model_name": self.model_name,

            "model_version": self.model_version,

            "inference_time_ms":
                round(elapsed_time, 3)
        }


model_service = ModelService()