import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from traffic_ml.schema import TARGET


def run_eda(data_path: Path, output_dir: Path) -> dict:
    """Write a data-quality summary and two label-focused EDA plots."""
    data = pd.read_csv(data_path)
    if TARGET not in data.columns:
        raise ValueError(f"Dataset is missing target column: {TARGET}")

    output_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "shape": [int(data.shape[0]), int(data.shape[1])],
        "dtypes": {key: str(value) for key, value in data.dtypes.items()},
        "summary_statistics": json.loads(
            data.describe(include="all").to_json(orient="index", default_handler=str)
        ),
        "missing_values": {key: int(value) for key, value in data.isna().sum().items()},
        "duplicate_records": int(data.duplicated().sum()),
        "traffic_label_distribution": {
            str(key): int(value)
            for key, value in data[TARGET].value_counts(dropna=False).items()
        },
    }
    (output_dir / "eda_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(6, 4))
    sns.countplot(data=data, x=TARGET, order=data[TARGET].value_counts().index)
    plt.title("Network traffic label distribution")
    plt.tight_layout()
    plt.savefig(output_dir / "traffic_label_distribution.png", dpi=150)
    plt.close()

    if "connection_duration_sec" in data.columns:
        plt.figure(figsize=(7, 4))
        sns.boxplot(data=data, x=TARGET, y="connection_duration_sec")
        plt.title("Connection duration by traffic label")
        plt.tight_layout()
        plt.savefig(output_dir / "duration_by_label.png", dpi=150)
        plt.close()
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Explore network traffic data.")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run_eda(args.data, args.output), indent=2))


if __name__ == "__main__":
    main()
