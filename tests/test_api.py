from fastapi.testclient import TestClient

from traffic_ml.api import app, load_model

client = TestClient(app)


def test_prediction_api_returns_label_and_probabilities():
    load_model.cache_clear()
    response = client.post(
        "/predict",
        json={
            "connection_duration_sec": 1.8,
            "bytes_transferred": 304,
            "packet_count": 39,
            "failed_login_attempts": 0,
            "service_port": "dns",
            "protocol": "tcp",
            "source_reputation_score": 21.8,
        },
    )
    assert response.status_code == 200
    result = response.json()
    assert result["traffic_label"] in {"normal", "suspicious"}
    assert set(result["probabilities"]) == {"normal", "suspicious"}


def test_prediction_api_rejects_negative_counts():
    response = client.post(
        "/predict",
        json={
            "connection_duration_sec": 1,
            "bytes_transferred": 100,
            "packet_count": -1,
            "failed_login_attempts": 0,
            "service_port": "dns",
            "protocol": "tcp",
            "source_reputation_score": 50,
        },
    )
    assert response.status_code == 422
