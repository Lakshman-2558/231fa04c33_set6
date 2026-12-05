import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="Network Traffic Classifier")
model = joblib.load("model.joblib")


class ConnectionInput(BaseModel):
    connection_duration_sec: float
    bytes_transferred: float
    packet_count: int
    failed_login_attempts: int
    service_port: int | str
    protocol: str
    source_reputation_score: float


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(data: ConnectionInput):
    df = pd.DataFrame([data.model_dump()])
    pred = model.predict(df)[0]
    return {"traffic_label": str(pred)}
