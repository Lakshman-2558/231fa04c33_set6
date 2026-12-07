# Set 6: Network Traffic Classification

Roll number: `231FA04C33`

This project trains and serves a binary classifier for `traffic_label` (`normal`
or `suspicious`) using the supplied network-traffic CSV. The input features are
connection duration, bytes transferred, packet count, failed login attempts,
service port, protocol, and source reputation score.

## Project layout

```text
231FA04C33_Set6/
|-- data/set6_network_traffic.csv
|-- traffic_ml/                 # EDA, preprocessing, training, orchestration, API
|-- tests/
|-- artifacts/                  # Selected serialized model and evaluation outputs
|-- reports/                    # EDA plots and data-quality summary
|-- .github/workflows/ci.yml
|-- Dockerfile
|-- requirements.txt
`-- README.md
```

## Reproduce locally (PowerShell)

From the folder containing this project:

```powershell
cd .\231FA04C33_Set6
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install pytest
python -m traffic_ml.eda --data .\data\set6_network_traffic.csv --output .\reports
python -m traffic_ml.pipeline --data .\data\set6_network_traffic.csv --output .\artifacts --min-f1 0.30
python -m pytest
```

EDA creates `reports/eda_summary.json`, a class-distribution plot, and a
connection-duration-by-label plot. The training pipeline logs both runs and
their model artifacts to the local MLflow database and artifact store under
`artifacts`, saves comparison metrics and a confusion-matrix plot, and writes the selected model to
`artifacts/selected_model.joblib`.

![Normal and suspicious class counts](reports/traffic_label_distribution.png)

![Connection duration grouped by target](reports/duration_by_label.png)

## EDA and preprocessing

The supplied CSV contains **700 rows and 8 columns**. All columns have zero
missing values, there are zero exact duplicate records, and the target counts
are 609 `normal` and 91 `suspicious` (13.0% suspicious). Numeric fields are
`float64` for duration, bytes, and source reputation; packet count and failed
login attempts are `int64`; service port, protocol, and label are categorical
text fields.

The EDA step records row/column counts, types, descriptive statistics, null
counts, and duplicate counts. It visualizes class balance and connection
duration by label. The training loader validates the required columns and
labels, removes exact duplicate records, and splits the data using a fixed,
stratified 80/20 split. Numeric fields are median-imputed and standardized;
categorical fields are most-frequent-imputed and one-hot encoded. All fitted
preprocessing is kept inside each model pipeline to prevent train/test leakage.

## Training, experiment tracking, and selection

Two candidates are trained: logistic regression and a random forest. Each
MLflow run logs model parameters, accuracy, precision, recall, F1-score,
confusion-matrix counts, and the fitted sklearn pipeline. The selected model is
the run with the highest suspicious-class F1-score (accuracy breaks ties).
Metrics are calculated for the positive `suspicious` class; the confusion
matrix uses the fixed order `normal`, `suspicious`.

The essential fit-and-log sequence is:

```python
model = Pipeline([
    ("preprocessor", build_preprocessor()),
    ("classifier", estimator),
])
model.fit(x_train, y_train)
metrics = evaluate_model(model, x_test, y_test)
mlflow.log_metrics({name: metrics[name] for name in
                    ("accuracy", "precision", "recall", "f1")})
mlflow.sklearn.log_model(model, artifact_path="model")
```

The holdout contains 140 connections and uses stratification to preserve the
label ratio. Since the sample is imbalanced, accuracy alone is misleading:
the random forest predicts every holdout connection as normal (87.14% accuracy
but 0 suspicious recall), so logistic regression is selected for its higher
suspicious-class F1. The F1 gate is deliberately modest and should be increased
only after validating a representative dataset; the observed precision also
shows substantial false-positive risk.

Results from the run on the supplied data:

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Logistic regression | 0.7214 | 0.2308 | 0.5000 | 0.3158 |
| Random forest | 0.8714 | 0.0000 | 0.0000 | 0.0000 |
| Selected: logistic regression | 0.7214 | 0.2308 | 0.5000 | 0.3158 |

`artifacts/metrics.json` is the authoritative run output, including confusion
matrices, selected model, and the requested metric values. The selected model's
confusion matrix (rows are actual; columns are predicted, in `normal`,
`suspicious` order) is `[[92, 30], [9, 9]]`.

![Selected-model confusion matrix](artifacts/confusion_matrix.png)

## Orchestration and CI/CD

`traffic_ml.pipeline` is the local orchestration entry point and coordinates
four explicit stages: data loading, EDA, preprocessing/model training, and
evaluation/model selection. The GitHub Actions workflow provides push and pull
request orchestration: it installs dependencies, runs preprocessing/training
tests, then executes the full training workflow with a minimum suspicious-class F1 performance gate
of `0.30` for this small, imbalanced sample. The pipeline can also be started
manually with `workflow_dispatch`.

View the persisted experiment locally with:

```powershell
mlflow ui --backend-store-uri sqlite:///artifacts/mlflow.db
```

```mermaid
flowchart LR
    CSV[Traffic CSV] --> Load[Load and validate]
    Load --> EDA[EDA and plots]
    Load --> Prep[Split and preprocess]
    Prep --> Train[Train logistic regression and random forest]
    Train --> Eval[Evaluate metrics and confusion matrices]
    Eval --> Track[Log both MLflow runs]
    Track --> Select[Select by F1, save model]
    Select --> API[FastAPI prediction service]
    Push[Git push / pull request] --> CI[GitHub Actions]
    CI --> Tests[Unit and performance checks]
    Tests --> Pipeline[Run training pipeline]
```

## Prediction API

Start the API after running the pipeline:

```powershell
python -m uvicorn traffic_ml.api:app --host 0.0.0.0 --port 8000
```

Open `http://127.0.0.1:8000/docs` for the interactive API docs. Example:

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict `
  -ContentType 'application/json' `
  -Body '{"connection_duration_sec":1.8,"bytes_transferred":304,"packet_count":39,"failed_login_attempts":0,"service_port":"dns","protocol":"tcp","source_reputation_score":21.8}'
```

The response contains the predicted `traffic_label` and class probabilities.
The Docker image copies the selected artifact into the container:

```powershell
docker build -t set6-network-traffic .
docker run --rm -p 8000:8000 set6-network-traffic
```

Only load model artifacts produced by a trusted training run: joblib/pickle
deserialization can execute code.

The dataset is small and synthetic-looking; scores are evaluation results for
this fixed holdout split, not a guarantee of real-world security performance.
For deployment, retrain and validate on representative, time-aware production
data, monitor drift and false negatives, and protect the endpoint with
authentication and network controls.
