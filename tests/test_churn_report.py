import csv
import tempfile
import unittest
from pathlib import Path
from shutil import copyfile

from src.audit_churn_report import build_report, wilson_interval


RESULTS = Path(__file__).resolve().parents[1] / "results"


class ChurnAuditTests(unittest.TestCase):
    def test_published_counts_reproduce_classifier_threshold_metrics(self):
        report = build_report(RESULTS)
        self.assertEqual(report["holdout_size"], 1500)
        self.assertEqual(sum(report["counts"].values()), report["holdout_size"])
        self.assertAlmostEqual(report["recomputed_from_counts"]["recall"], 736 / 754)
        self.assertAlmostEqual(report["recomputed_from_counts"]["false_positive_rate"], 19 / 746)
        self.assertAlmostEqual(report["published_ranking_scores"]["no_skill_pr_auc"], 754 / 1500)

    def test_count_change_is_detected_when_metrics_have_not_been_updated(self):
        with tempfile.TemporaryDirectory() as folder:
            changed = Path(folder)
            for name in ("churn_model_metrics.csv", "churn_behavior_ablation.csv"):
                copyfile(RESULTS / name, changed / name)
            path = changed / "churn_confusion_matrix.csv"
            with path.open("w", encoding="utf-8", newline="") as file:
                csv.writer(file).writerows([
                    ("", "predicted_0", "predicted_1"), ("actual_0", 726, 20), ("actual_1", 18, 736),
                ])
            with self.assertRaisesRegex(ValueError, "disagrees with the confusion counts"):
                build_report(changed)

    def test_keeps_zero_and_full_success_interval_within_probability_bounds(self):
        for count in (0, 10):
            lower, upper = wilson_interval(count, 10)
            self.assertTrue(0 <= lower < upper <= 1)
