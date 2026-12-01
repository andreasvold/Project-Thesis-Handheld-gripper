import json
import sys
import tempfile
import unittest
from pathlib import Path

from openpyxl import load_workbook

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from summarize_detection_runs import build_report, export_excel


def write_metrics(path, confusion, window_count):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "window_count": window_count,
                "known_label_count": window_count - 2,
                "ambiguous_label_count": 2,
                "logistic_regression": {
                    "training_label_count": 20,
                    "test_label_count": sum(sum(row) for row in confusion),
                    "metrics": {
                        "confusion_matrix_true_rows_0_1_pred_columns_0_1": confusion
                    },
                },
            }
        ),
        encoding="utf-8",
    )


class SummarizeDetectionRunsTests(unittest.TestCase):
    def test_build_report_compares_runs_with_pooled_and_macro_metrics(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            result_root = root / "Detection results"
            write_metrics(
                result_root / "dry" / "run A" / "Accel" / "PLA" / "first_detection_metrics.json",
                [[90, 10], [5, 5]],
                112,
            )
            write_metrics(
                result_root / "dry" / "run A" / "PiezoDisk" / "PLA" / "second_detection_metrics.json",
                [[9, 1], [9, 1]],
                22,
            )
            write_metrics(
                result_root / "dry" / "run B" / "Accel" / "PLA" / "third_detection_metrics.json",
                [[8, 2], [1, 9]],
                20,
            )
            write_metrics(
                result_root
                / "wet"
                / "another-environment"
                / "Accel"
                / "PLA"
                / "other_detection_metrics.json",
                [[1, 0], [0, 1]],
                2,
            )
            write_metrics(
                result_root
                / "dry"
                / "batch_runs"
                / "ignored"
                / "not-a-run_detection_metrics.json",
                [[1, 0], [0, 1]],
                2,
            )

            report = build_report(result_root, "dry")

            self.assertEqual(report["run_count"], 2)
            run_a = report["runs"]["run A"]["models"]["logistic_regression"]
            self.assertEqual(run_a["condition_count"], 2)
            self.assertEqual(run_a["confusion_matrix"], [[99, 11], [14, 6]])
            self.assertAlmostEqual(
                run_a["pooled_scores"]["balanced_accuracy"], 0.6
            )
            self.assertAlmostEqual(
                run_a["macro_scores"]["balanced_accuracy"]["mean"], 0.6
            )
            self.assertAlmostEqual(run_a["window_count"], 134)
            self.assertEqual(run_a["known_label_count"], 130)
            self.assertEqual(run_a["ambiguous_label_count"], 4)
            self.assertEqual(len(run_a["conditions"]), 2)

    def test_missing_environment_results_are_reported(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            with self.assertRaisesRegex(ValueError, "does not exist"):
                build_report(Path(temporary_directory), "ice cube")

    def test_excel_export_has_analysis_sheets_tables_and_charts(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            results_root = root / "Detection results"
            write_metrics(
                results_root / "dry" / "baseline" / "Accel" / "PLA" / "test_detection_metrics.json",
                [[8, 2], [1, 9]],
                20,
            )
            report = build_report(results_root, "dry")
            output_path = root / "analysis.xlsx"

            export_excel(report, output_path)

            workbook = load_workbook(output_path)
            self.assertEqual(
                workbook.sheetnames,
                ["Run Summary", "Conditions", "Charts", "Read Me"],
            )
            summary = workbook["Run Summary"]
            self.assertEqual(summary["A1"].value, "Run / model")
            self.assertEqual(summary["B2"].value, "baseline")
            self.assertAlmostEqual(summary["N2"].value, 0.8571428571428571)
            self.assertEqual(len(summary.tables), 1)
            self.assertEqual(len(workbook["Charts"]._charts), 2)


if __name__ == "__main__":
    unittest.main()
