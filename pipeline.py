import os

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

os.environ.setdefault("PREFECT_SERVER_ANALYTICS_ENABLED", "false")
os.environ.setdefault("DO_NOT_TRACK", "1")

from prefect import flow, task  # noqa: E402


@task
def load_data(path: str = "set6_network_traffic.csv") -> pd.DataFrame:
    return pd.read_csv(path).drop_duplicates()


@task
def preprocess_data(df: pd.DataFrame):
    X = df.drop(columns=["traffic_label"])
    y = df["traffic_label"]
    num_cols = X.select_dtypes(include="number").columns.tolist()
    cat_cols = X.select_dtypes(exclude="number").columns.tolist()

    preprocessor = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
        ("cat", Pipeline([
            ("imp", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore")),
        ]), cat_cols),
    ])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    return preprocessor, X_train, X_test, y_train, y_test


@task
def train_model(name: str, clf, preprocessor, X_train, y_train) -> Pipeline:
    pipe = Pipeline([("prep", preprocessor), ("clf", clf)])
    pipe.fit(X_train, y_train)
    return pipe


@task
def evaluate_model(name: str, pipe: Pipeline, X_test, y_test) -> dict:
    preds = pipe.predict(X_test)
    metrics = {
        "accuracy": accuracy_score(y_test, preds),
        "precision": precision_score(y_test, preds, average="weighted", zero_division=0),
        "recall": recall_score(y_test, preds, average="weighted", zero_division=0),
        "f1_score": f1_score(y_test, preds, average="weighted", zero_division=0),
    }
    with mlflow.start_run(run_name=name):
        mlflow.log_param("model", name)
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(pipe, name="model", serialization_format="cloudpickle")
    return {"name": name, "pipe": pipe, "metrics": metrics}


@flow(name="network-traffic-pipeline")
def ml_pipeline(data_path: str = "set6_network_traffic.csv"):
    mlflow.set_experiment("network_traffic_classification")
    df = load_data(data_path)
    preprocessor, X_train, X_test, y_train, y_test = preprocess_data(df)

    candidates = [
        ("LogisticRegression", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ("RandomForest", RandomForestClassifier(n_estimators=100, random_state=42, class_weight="balanced")),
    ]
    results = []
    for name, clf in candidates:
        pipe = train_model(name, clf, preprocessor, X_train, y_train)
        results.append(evaluate_model(name, pipe, X_test, y_test))

    best = max(results, key=lambda r: r["metrics"]["f1_score"])
    joblib.dump(best["pipe"], "model.joblib")
    print(f"Best model: {best['name']} -> {best['metrics']}")


if __name__ == "__main__":
    ml_pipeline()
