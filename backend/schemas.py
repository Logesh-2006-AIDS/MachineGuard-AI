from typing import Literal

from pydantic import BaseModel, Field, ConfigDict


class SensorInput(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False
    )

    machine_id: str = Field(
        min_length=1,
        max_length=50
    )

    machine_type: Literal["L", "M", "H"]

    air_temperature: float = Field(gt=0)

    process_temperature: float = Field(gt=0)

    rotational_speed: int = Field(gt=0)

    torque: float = Field(ge=0)

    tool_wear: int = Field(ge=0)


class PredictionResponse(BaseModel):

    machine_id: str

    failure_score: float

    threshold: float

    prediction: int

    status: str

    model_name: str

    model_version: str

    inference_time_ms: float