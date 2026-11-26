"""Recompute published churn decision metrics from aggregate evidence."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def wilson_interval(success: int, total: int) -> list[float]:
    """Approximate 95% binomial interval for a fixed decision threshold."""
    z = 1.959963984540054
    rate = success / total
    factor = 1 + z * z / total
    center = (rate + z * z / (2 * total)) / factor
    radius = z * math.sqrt(rate * (1 - rate) / total + z * z / (4 * total * total)) / factor
    return [max(0.0, center - radius), min(1.0, center + radius)]


def build_report(results: Path) -> dict:
    contenders = read_rows(results / "churn_model_metrics.csv")
    if not contenders:
        raise ValueError("The published model metrics table is empty")
    selected = max(contenders, key=lambda row: float(row["roc_auc"]))
    snapshots = read_rows(results / "churn_behavior_ablation.csv")
    if len(snapshots) != 1:
        raise ValueError("Expected a single released behavioral ablation result")
    ablation = snapshots[0]

    matrix_rows = read_rows(results / "churn_confusion_matrix.csv")
    matrix = {row[""]: row for row in matrix_rows}
    if len(matrix_rows) != 2 or set(matrix) != {"actual_0", "actual_1"}:
        raise ValueError("Expected one confusion row for each binary class")
    tn, fp = int(matrix["actual_0"]["predicted_0"]), int(matrix["actual_0"]["predicted_1"])
    fn, tp = int(matrix["actual_1"]["predicted_0"]), int(matrix["actual_1"]["predicted_1"])
    negative, positive = tn + fp, fn + tp
    total = negative + positive
    if min(tn, fp, fn, tp) < 0 or not negative or not positive:
        raise ValueError("Expected nonnegative counts and observations in both classes")

    fixed_threshold = {
        "accuracy": (tn + tp) / total,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / positive,
        "f1": 2 * tp / (2 * tp + fp + fn),
    }
    for metric, recomputed in fixed_threshold.items():
        if not math.isclose(recomputed, float(selected[metric]), rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError(f"Model {selected['model']} {metric} disagrees with the confusion counts")

    return {
        "cohort": "synthetic holdout; observations are not time-stamped",
        "model": selected["model"],
        "threshold": 0.5,
        "holdout_size": total,
        "churn_prevalence": positive / total,
        "counts": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "recomputed_from_counts": {
            **fixed_threshold,
            "specificity": tn / negative,
            "false_positive_rate": fp / negative,
        },
        "wilson_95pct": {
            "recall": wilson_interval(tp, positive),
            "false_positive_rate": wilson_interval(fp, negative),
            "scope": "Binomial intervals conditional on this synthetic cohort and threshold",
        },
        "published_ranking_scores": {
            "roc_auc": float(selected["roc_auc"]),
            "pr_auc": float(selected["pr_auc"]),
            "no_skill_pr_auc": positive / total,
            "ablation_roc_auc": float(ablation["roc_auc"]),
            "ablation_pr_auc": float(ablation["pr_auc"]),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path(__file__).resolve().parents[1] / "results")
    parser.add_argument("--output", type=Path, help="Write a JSON file; otherwise print to stdout")
    args = parser.parse_args()
    report = json.dumps(build_report(args.results_dir), indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(report, encoding="utf-8")
    else:
        print(report, end="")


if __name__ == "__main__":
    main()
