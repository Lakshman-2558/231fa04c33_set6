import os

import joblib
import mlflow
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

app = FastAPI(title="MLOps Network Traffic Dashboard")
model = joblib.load("model.joblib")

ALLOWED_PLOTS = {
    "class_distribution.png",
    "feature_relationship.png",
    "confusion_matrix.png",
}


class ConnectionInput(BaseModel):
    connection_duration_sec: float
    bytes_transferred: float
    packet_count: int
    failed_login_attempts: int
    service_port: int | str
    protocol: str
    source_reputation_score: float


@app.get("/api/runs")
def get_runs():
    df = mlflow.search_runs(experiment_names=["network_traffic_classification"])
    if df.empty:
        return []
    cols = [
        "tags.mlflow.runName",
        "metrics.accuracy",
        "metrics.precision",
        "metrics.recall",
        "metrics.f1_score",
        "status",
    ]
    existing = [c for c in cols if c in df.columns]
    return df[existing].fillna("").to_dict(orient="records")


@app.get("/plots/{name}")
def get_plot(name: str):
    if name not in ALLOWED_PLOTS or not os.path.exists(name):
        raise HTTPException(status_code=404, detail="Plot not found")
    return FileResponse(name)


@app.post("/predict")
def predict(data: ConnectionInput):
    df = pd.DataFrame([data.model_dump()])
    return {"traffic_label": str(model.predict(df)[0])}


@app.get("/", response_class=HTMLResponse)
def index():
    return """<!doctype html>
<html>
<head>
  <meta charset="utf-8"/>
  <title>Network Traffic MLOps Dashboard</title>
  <style>
    body {
      font-family: system-ui, sans-serif; max-width: 1000px; margin: 24px auto;
      padding: 0 16px; background: #0f172a; color: #e2e8f0;
    }
    h1, h2 { color: #38bdf8; }
    a { color: #38bdf8; }
    .card { background: #1e293b; padding: 16px; border-radius: 10px; margin-bottom: 20px; }
    table { width: 100%; border-collapse: collapse; }
    th, td { padding: 8px 10px; border-bottom: 1px solid #334155; text-align: left; }
    .plots { display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 12px; }
    .plots img { width: 100%; border-radius: 8px; background: #fff; }
    form { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 10px; }
    label { display: flex; flex-direction: column; font-size: 13px; gap: 4px; }
    input, select, button {
      padding: 8px; border-radius: 6px; border: 1px solid #475569;
      background: #0f172a; color: #e2e8f0;
    }
    button { background: #0284c7; border: none; font-weight: 600; cursor: pointer; align-self: end; }
    #result { margin-top: 12px; font-weight: 600; font-size: 16px; }
  </style>
</head>
<body>
  <h1>Network Traffic Classification Dashboard</h1>
  <p>MLflow UI: <a href="http://127.0.0.1:5000" target="_blank">http://127.0.0.1:5000</a></p>

  <div class="card">
    <h2>MLflow Experiment Runs</h2>
    <table><thead><tr><th>Run</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1-Score</th><th>Status</th></tr></thead>
    <tbody id="runs"></tbody></table>
  </div>

  <div class="card">
    <h2>Live Traffic Prediction</h2>
    <form id="predForm">
      <label>Duration (sec)<input name="connection_duration_sec" type="number" step="0.01"
        value="12.5" required/></label>
      <label>Bytes Transferred<input name="bytes_transferred" type="number" step="1" value="4096" required/></label>
      <label>Packet Count<input name="packet_count" type="number" value="30" required/></label>
      <label>Failed Logins<input name="failed_login_attempts" type="number" value="2" required/></label>
      <label>Service Port<input name="service_port" type="text" value="22" required/></label>
      <label>Protocol<input name="protocol" type="text" value="TCP" required/></label>
      <label>Reputation Score<input name="source_reputation_score" type="number" step="0.01"
        value="0.25" required/></label>
      <button type="submit">Predict</button>
    </form>
    <div id="result"></div>
  </div>

  <div class="card">
    <h2>EDA &amp; Confusion Matrix</h2>
    <div class="plots">
      <img src="/plots/class_distribution.png" alt="Class Distribution"/>
      <img src="/plots/feature_relationship.png" alt="Feature Relationship"/>
      <img src="/plots/confusion_matrix.png" alt="Confusion Matrix"/>
    </div>
  </div>

  <script>
    fetch('/api/runs').then(r => r.json()).then(rows => {
      const fmt = v => typeof v === 'number' ? v.toFixed(4) : v;
      document.getElementById('runs').innerHTML = rows.map(r =>
        `<tr><td>${r['tags.mlflow.runName'] || ''}</td><td>${fmt(r['metrics.accuracy'])}</td>` +
        `<td>${fmt(r['metrics.precision'])}</td><td>${fmt(r['metrics.recall'])}</td>` +
        `<td>${fmt(r['metrics.f1_score'])}</td><td>${r.status || ''}</td></tr>`
      ).join('');
    });
    document.getElementById('predForm').onsubmit = async (e) => {
      e.preventDefault();
      const fd = new FormData(e.target);
      const body = Object.fromEntries(fd.entries());
      ['connection_duration_sec', 'bytes_transferred', 'source_reputation_score'].forEach(
        k => body[k] = parseFloat(body[k])
      );
      ['packet_count', 'failed_login_attempts'].forEach(k => body[k] = parseInt(body[k], 10));
      const res = await fetch('/predict', {
        method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)
      });
      const data = await res.json();
      document.getElementById('result').textContent = 'Predicted Traffic Label: ' + data.traffic_label;
    };
  </script>
</body>
</html>"""
