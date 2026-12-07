import json
import tempfile
from contextlib import nullcontext
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from traffic_ml.schema import (
    CATEGORICAL_FEATURES,
    FEATURES,
    LABELS,
    NUMERIC_FEATURES,
    TARGET,
)


def load_data(data_path: Path) -> pd.DataFrame:
    data = pd.read_csv(data_path)
    required = set(FEATURES + [TARGET])
    missing_columns = sorted(required.difference(data.columns))
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {missing_columns}")
    data = data.loc[:, FEATURES + [TARGET]].copy()
    data[TARGET] = data[TARGET].astype("string").str.strip().str.lower()
    if data[TARGET].isna().any():
        raise ValueError("Target column contains missing labels.")
    unexpected_labels = sorted(set(data[TARGET].unique()).difference(LABELS))
    if unexpected_labels:
        raise ValueError(f"Unexpected traffic labels: {unexpected_labels}")
    data = data.drop_duplicates().reset_index(drop=True)
    if data.empty:
        raise ValueError("No rows remain after removing duplicate records.")
    return data


def build_preprocessor() -> ColumnTransformer:
    numeric = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        [
            ("numeric", numeric, NUMERIC_FEATURES),
            ("categorical", categorical, CATEGORICAL_FEATURES),
        ]
    )


def candidate_models() -> dict:
    return {
        "logistic_regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=42
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1
        ),
    }


def evaluate_model(model, x_test: pd.DataFrame, y_test: pd.Series) -> dict:
    prediction = model.predict(x_test)
    matrix = confusion_matrix(y_test, prediction, labels=LABELS)
    return {
        "accuracy": float(accuracy_score(y_test, prediction)),
        "precision": float(
            precision_score(y_test, prediction, pos_label="suspicious", zero_division=0)
        ),
        "recall": float(
            recall_score(y_test, prediction, pos_label="suspicious", zero_division=0)
        ),
        "f1": float(
            f1_score(y_test, prediction, pos_label="suspicious", zero_division=0)
        ),
        "confusion_matrix": matrix.tolist(),
    }


def train_candidates(
    data: pd.DataFrame,
    output_dir: Path,
    min_f1: float = 0.0,
    track_experiments: bool = True,
) -> dict:
    """Train, evaluate, track both candidates, and persist the selected pipeline."""
    output_dir.mkdir(parents=True, exist_ok=True)
    x_train, x_test, y_train, y_test = train_test_split(
        data[FEATURES],
        data[TARGET],
        test_size=0.2,
        random_state=42,
        stratify=data[TARGET],
    )

    if track_experiments:
        database_path = (output_dir / "mlflow.db").resolve().as_posix()
        tracking_uri = f"sqlite:///{database_path}"
        mlflow.set_tracking_uri(tracking_uri)
        experiment_name = "set6-network-traffic"
        experiment = mlflow.get_experiment_by_name(experiment_name)
        if experiment is None:
            mlflow.create_experiment(
                experiment_name,
                artifact_location=(output_dir / "mlartifacts").resolve().as_uri(),
            )
        mlflow.set_experiment(experiment_name)

    results = {}
    fitted_models = {}
    for model_name, estimator in candidate_models().items():
        model = Pipeline(
            [("preprocessor", build_preprocessor()), ("classifier", estimator)]
        )
        run = mlflow.start_run(run_name=model_name) if track_experiments else nullcontext()
        with run:
            model.fit(x_train, y_train)
            metrics = evaluate_model(model, x_test, y_test)
            params = estimator.get_params()
            if track_experiments:
                mlflow.log_params(
                    {
                        "model": model_name,
                        "test_size": 0.2,
                        "random_state": 42,
                        "numeric_features": ",".join(NUMERIC_FEATURES),
                        "categorical_features": ",".join(CATEGORICAL_FEATURES),
                        "target": TARGET,
                        "class_weight": params.get("class_weight"),
                        "classifier_parameters": json.dumps(params, default=str),
                    }
                )
                mlflow.log_metrics(
                    {key: metrics[key] for key in ("accuracy", "precision", "recall", "f1")}
                )
                mlflow.log_dict(
                    {"labels": LABELS, "matrix": metrics["confusion_matrix"]},
                    "confusion_matrix.json",
                )
                with tempfile.TemporaryDirectory() as temp_dir:
                    model_file = Path(temp_dir) / "candidate_pipeline.joblib"
                    joblib.dump(model, model_file)
                    mlflow.log_artifact(
                        str(model_file), artifact_path="model_artifact"
                    )
                mlflow.sklearn.log_model(
                    model,
                    artifact_path="model",
                    skops_trusted_types=["numpy.dtype"],
                )
            results[model_name] = metrics
            fitted_models[model_name] = model

    selected_name = max(
        results, key=lambda name: (results[name]["f1"], results[name]["accuracy"])
    )
    selected_metrics = results[selected_name]
    joblib.dump(fitted_models[selected_name], output_dir / "selected_model.joblib")
    result = {
        "split": {
            "train_rows": int(len(x_train)),
            "test_rows": int(len(x_test)),
            "random_state": 42,
            "test_size": 0.2,
        },
        "positive_class": "suspicious",
        "confusion_matrix_labels": LABELS,
        "models": results,
        "selected_model": selected_name,
        "selected_metrics": selected_metrics,
    }
    (output_dir / "metrics.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    if selected_metrics["f1"] < min_f1:
        raise RuntimeError(
            f"Selected model F1 {selected_metrics['f1']:.3f} is below required {min_f1:.3f}"
        )
    return result
