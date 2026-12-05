# Network Traffic Classification (Set 6)

Place `set6_network_traffic.csv` in this folder, then run:

## 1. Install dependencies
```bash
pip install -r requirements.txt
```

## 2. (a & b) EDA, Training, Evaluation & MLflow Tracking
```bash
python eda_and_train.py
mlflow ui   # view experiment runs at http://127.0.0.1:5000
```

## 3. (c) Run Orchestration Pipeline (Prefect)
```bash
python pipeline.py
```

## 4. (d) CI/CD Validation & Tests
```bash
flake8 . --exclude=.venv --max-line-length=120
python -m pytest -v
```

## 5. (e) FastAPI & Docker Deployment
```bash
docker build -t traffic-api .
docker run -d -p 8000:8000 --name traffic-api-container traffic-api
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"connection_duration_sec": 12.5, "bytes_transferred": 4096, "packet_count": 30, "failed_login_attempts": 2, "service_port": 22, "protocol": "TCP", "source_reputation_score": 0.25}'
```
