import os
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

from traffic_ml.schema import FEATURES

app = FastAPI(title="Network Traffic Classifier", version="1.0.0")


class ConnectionDetails(BaseModel):
    model_config = ConfigDict(extra="forbid")

    connection_duration_sec: float = Field(ge=0)
    bytes_transferred: float = Field(ge=0)
    packet_count: int = Field(ge=0)
    failed_login_attempts: int = Field(ge=0)
    service_port: str = Field(min_length=1)
    protocol: str = Field(min_length=1)
    source_reputation_score: float


@lru_cache(maxsize=1)
def load_model():
    model_path = Path(
        os.environ.get(
            "MODEL_PATH",
            Path(__file__).resolve().parents[1]
            / "artifacts"
            / "selected_model.joblib",
        )
    )
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Model artifact not found at {model_path}. Run the training pipeline first."
        )
    return joblib.load(model_path)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/predict")
def predict(connection: ConnectionDetails) -> dict:
    row = pd.DataFrame([connection.model_dump()], columns=FEATURES)
    model = load_model()
    label = str(model.predict(row)[0])
    probabilities = model.predict_proba(row)[0]
    return {
        "traffic_label": label,
        "probabilities": {
            str(class_name): float(probability)
            for class_name, probability in zip(model.classes_, probabilities)
        },
    }
