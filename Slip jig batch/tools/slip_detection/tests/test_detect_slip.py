import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from detect_slip import (
    _features_for_row,
    _channel_columns,
    run_detection,
    threshold_prediction,
)


class SlipDetectionTests(unittest.TestCase):
    def test_threshold_uses_separate_slip_no_slip_and_ambiguous_ranges(self):
        self.assertEqual(threshold_prediction(0.1, 0.2, 0.8), 0)
        self.assertEqual(threshold_prediction(0.8, 0.2, 0.8), 1)
        self.assertEqual(threshold_prediction(0.5, 0.2, 0.8), -1)

    def test_features_include_centered_rms_and_peak_to_peak(self):
        channels = _channel_columns(
            ["timestamp_ms_sample_0000", "value_sample_0000", "value_sample_0001"]
        )
        row = {"value_sample_0000": "1", "value_sample_0001": "3"}

        features, aggregate = _features_for_row(row, channels)

        self.assertEqual(features["value__mean"], 2)
        self.assertEqual(features["value__ac_rms"], 1)
        self.assertEqual(features["value__peak_to_peak"], 2)
        self.assertEqual(aggregate["ac_rms"], 1)

    def test_logistic_metrics_are_evaluated_on_held_out_trials(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            input_path = root / "windows.csv"
            output_dir = root / "results"
            fields = [
                "trial",
                "window_index",
                "label",
                "value_sample_0000",
                "value_sample_0001",
                "value_sample_0002",
            ]
            with input_path.open("w", newline="", encoding="utf-8") as output:
                writer = csv.DictWriter(output, fieldnames=fields)
                writer.writeheader()
                for trial in range(1, 7):
                    for window_index, (label, value) in enumerate(
                        [(0, 1), (0, 1.2), (1, 8), (1, 10), (-1, 4)]
                    ):
                        writer.writerow(
                            {
                                "trial": trial,
                                "window_index": window_index,
                                "label": label,
                                "value_sample_0000": value,
                                "value_sample_0001": value + 0.1,
                                "value_sample_0002": value - 0.1,
                            }
                        )

            predictions_path, metrics_path = run_detection(
                input_path,
                output_dir,
                no_slip_threshold=0.5,
                slip_threshold=3,
                threshold_feature="ac_rms",
                test_size=0.33,
                random_state=11,
            )

            summary = json.loads(metrics_path.read_text(encoding="utf-8"))
            with predictions_path.open(newline="", encoding="utf-8") as generated:
                predictions = list(csv.DictReader(generated))
            plot_path = output_dir / summary["plot_png"]
            plot_signature = plot_path.read_bytes()[:8]

        self.assertEqual(summary["split"]["strategy"], "GroupShuffleSplit by trial")
        self.assertEqual(len(summary["split"]["test_trials"]), 2)
        self.assertEqual(len(predictions), 10)
        self.assertTrue(all(int(row["trial"]) in summary["split"]["test_trials"] for row in predictions))
        self.assertTrue(all(row["logistic_prediction"] in {"0", "1"} for row in predictions))
        self.assertEqual(plot_signature, b"\x89PNG\r\n\x1a\n")


if __name__ == "__main__":
    unittest.main()
