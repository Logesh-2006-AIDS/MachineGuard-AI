from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI, HTTPException

from backend.schemas import (
    SensorInput,
    PredictionResponse
)

from backend.model_service import model_service


logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):

    # Load model when application starts
    print("Starting MachineGuard AI API...")

    model_service.load_model()

    yield

    print("Shutting down MachineGuard AI API...")


app = FastAPI(
    title="MachineGuard AI API",

    description=(
        "Machine failure classification API "
        "powered by Machine Learning and MLOps."
    ),

    version="1.0.0",

    lifespan=lifespan
)


@app.get("/")
def root():

    return {
        "application": "MachineGuard AI",

        "version": "1.0.0",

        "message": "Prediction API is running"
    }


@app.get("/health")
def health_check():

    if not model_service.is_ready():

        raise HTTPException(
            status_code=503,
            detail="Model unavailable"
        )

    return {
        "status": "healthy",

        "model_loaded": True
    }


@app.get("/model/info")
def model_info():

    return {
        "model_name": model_service.model_name,

        "model_version": model_service.model_version,

        "threshold": model_service.threshold,

        "model_loaded": model_service.is_ready()
    }


@app.post(
    "/predict",
    response_model=PredictionResponse
)
def predict(sensor: SensorInput):

    if not model_service.is_ready():

        raise HTTPException(
            status_code=503,
            detail="Model unavailable"
        )

    try:

        return model_service.predict(sensor)

    except Exception:

        logger.exception("Prediction failed")

        raise HTTPException(
            status_code=500,
            detail="Prediction failed"
        )