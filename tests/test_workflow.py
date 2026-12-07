from pathlib import Path

import pandas as pd
import pytest

from traffic_ml.modeling import build_preprocessor, load_data, train_candidates
from traffic_ml.schema import FEATURES, LABELS, TARGET

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "set6_network_traffic.csv"


def test_load_data_removes_duplicates_and_normalizes_labels(tmp_path):
    row = {
        "connection_duration_sec": 1.0,
        "bytes_transferred": 100,
        "packet_count": 5,
        "failed_login_attempts": 0,
        "service_port": "dns",
        "protocol": "udp",
        "source_reputation_score": 50.0,
        "traffic_label": " NORMAL ",
    }
    path = tmp_path / "duplicate.csv"
    pd.DataFrame([row, row]).to_csv(path, index=False)
    data = load_data(path)
    assert len(data) == 1
    assert data.loc[0, TARGET] == "normal"


def test_preprocessor_accepts_missing_values_and_unseen_category():
    frame = pd.DataFrame(
        [
            [1.0, 100, 5, 0, 50.0, "dns", "udp"],
            [2.0, 200, 8, 1, 25.0, "https", "tcp"],
            [None, 300, 10, 0, 35.0, "new-service", "udp"],
        ],
        columns=FEATURES,
    )
    transformed = build_preprocessor().fit_transform(frame)
    assert transformed.shape[0] == 3


def test_model_training_metrics_and_selected_artifact(tmp_path):
    data = load_data(DATA_PATH)
    result = train_candidates(data, tmp_path, min_f1=0.0, track_experiments=False)
    assert set(result["models"]) == {"logistic_regression", "random_forest"}
    assert result["selected_model"] in result["models"]
    assert (tmp_path / "selected_model.joblib").is_file()
    assert all(
        0.0 <= result["models"][name][metric] <= 1.0
        for name in result["models"]
        for metric in ("accuracy", "precision", "recall", "f1")
    )
    assert len(result["selected_metrics"]["confusion_matrix"]) == len(LABELS)


def test_pipeline_performance_gate_rejects_unmet_threshold(tmp_path):
    from traffic_ml.pipeline import run_pipeline

    with pytest.raises(RuntimeError, match="below required"):
        run_pipeline(
            DATA_PATH,
            tmp_path / "artifacts",
            min_f1=1.1,
            track_experiments=False,
        )
