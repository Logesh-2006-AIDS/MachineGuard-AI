from pathlib import Path
import json
import mlflow

ROOT_DIR = Path(__file__).resolve().parent.parent

CONFIG_PATH = (
    ROOT_DIR / "configs" / "mlflow_config.json"
)


def setup_mlflow():

    with open(CONFIG_PATH, encoding="utf-8") as file:
        config = json.load(file)

    mlflow.set_tracking_uri(
        config["tracking_uri"]
    )

    mlflow.set_experiment(
        config["experiment_name"]
    )

    print("MLflow configured successfully!")

    print(
        "Tracking URI:",
        config["tracking_uri"]
    )

    print(
        "Experiment:",
        config["experiment_name"]
    )

    return config