FROM python:3.12-slim

WORKDIR /app
ENV MODEL_PATH=/app/artifacts/selected_model.joblib

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY traffic_ml ./traffic_ml
COPY artifacts/selected_model.joblib ./artifacts/selected_model.joblib

EXPOSE 8000
CMD ["uvicorn", "traffic_ml.api:app", "--host", "0.0.0.0", "--port", "8000"]
