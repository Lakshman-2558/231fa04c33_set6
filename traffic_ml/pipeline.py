import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from traffic_ml.eda import run_eda
from traffic_ml.modeling import load_data, train_candidates


def run_pipeline(
    data_path: Path,
    output_dir: Path,
    min_f1: float = 0.0,
    track_experiments: bool = True,
) -> dict:
    """Orchestrate data loading, EDA, preprocessing, training, and evaluation."""
    output_dir.mkdir(parents=True, exist_ok=True)
    report_dir = output_dir.parent / "reports"
    run_eda(data_path, report_dir)
    data = load_data(data_path)
    result = train_candidates(
        data, output_dir, min_f1=min_f1, track_experiments=track_experiments
    )

    matrix = result["selected_metrics"]["confusion_matrix"]
    plt.figure(figsize=(5, 4))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=result["confusion_matrix_labels"],
        yticklabels=result["confusion_matrix_labels"],
    )
    plt.xlabel("Predicted label")
    plt.ylabel("Actual label")
    plt.title(f"Confusion matrix: {result['selected_model']}")
    plt.tight_layout()
    plt.savefig(output_dir / "confusion_matrix.png", dpi=150)
    plt.close()
    print(json.dumps(result, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the network traffic ML pipeline.")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-f1", type=float, default=0.0)
    args = parser.parse_args()
    run_pipeline(args.data, args.output, min_f1=args.min_f1)


if __name__ == "__main__":
    main()
