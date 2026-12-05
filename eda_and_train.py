import joblib
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def main():
    # (a) Load data & EDA
    df = pd.read_csv("set6_network_traffic.csv")
    print("Shape:", df.shape)
    print("\nData types:\n", df.dtypes)
    print("\nSummary statistics:\n", df.describe(include="all"))
    print("\nMissing values:\n", df.isnull().sum())
    print("\nDuplicate records:", df.duplicated().sum())

    # Plot target distribution
    df["traffic_label"].value_counts().plot(kind="bar", title="Traffic Label Distribution")
    plt.tight_layout()
    plt.savefig("class_distribution.png")
    plt.close()

    # Plot relationship between first numeric feature and traffic_label
    num_cols = df.select_dtypes(include="number").columns.tolist()
    if num_cols:
        df.boxplot(column=num_cols[0], by="traffic_label")
        plt.title(f"{num_cols[0]} vs traffic_label")
        plt.suptitle("")
        plt.tight_layout()
        plt.savefig("feature_relationship.png")
        plt.close()

    # Preprocess
    df = df.drop_duplicates()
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

    models = {
        "LogisticRegression": (
            LogisticRegression(max_iter=1000, class_weight="balanced"),
            {"max_iter": 1000, "class_weight": "balanced"},
        ),
        "RandomForest": (
            RandomForestClassifier(n_estimators=100, random_state=42, class_weight="balanced"),
            {"n_estimators": 100, "class_weight": "balanced"},
        ),
    }

    # (b) MLflow tracking & model selection
    mlflow.set_experiment("network_traffic_classification")
    best_f1, best_name, best_pipe = -1.0, None, None

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for idx, (name, (clf, params)) in enumerate(models.items()):
        pipe = Pipeline([("prep", preprocessor), ("clf", clf)])
        with mlflow.start_run(run_name=name):
            pipe.fit(X_train, y_train)
            preds = pipe.predict(X_test)

            metrics = {
                "accuracy": accuracy_score(y_test, preds),
                "precision": precision_score(y_test, preds, average="weighted", zero_division=0),
                "recall": recall_score(y_test, preds, average="weighted", zero_division=0),
                "f1_score": f1_score(y_test, preds, average="weighted", zero_division=0),
            }
            mlflow.log_params({"model": name, **params})
            mlflow.log_metrics(metrics)
            mlflow.sklearn.log_model(pipe, name="model", serialization_format="cloudpickle")

            print(f"\n{name} metrics:", {k: round(v, 4) for k, v in metrics.items()})
            cm = confusion_matrix(y_test, preds, labels=pipe.classes_)
            ConfusionMatrixDisplay(cm, display_labels=pipe.classes_).plot(ax=axes[idx])
            axes[idx].set_title(name)

            if metrics["f1_score"] > best_f1:
                best_f1, best_name, best_pipe = metrics["f1_score"], name, pipe

    plt.tight_layout()
    plt.savefig("confusion_matrix.png")
    plt.close()

    joblib.dump(best_pipe, "model.joblib")
    print(f"\nSelected best model: {best_name} (F1={best_f1:.4f}) -> saved to model.joblib")


if __name__ == "__main__":
    main()
