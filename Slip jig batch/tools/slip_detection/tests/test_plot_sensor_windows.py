import csv
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "labeling"))
from plot_sensor_windows import (
    _read_ground_truth,
    generate_plots,
    select_windows,
)


def window(trial, window_index, label=-1):
    return {
        "trial": trial,
        "window_index": window_index,
        "label": label,
        "label_method": "test",
        "timestamps": [0.0, 0.5, 1.0],
        "values": {"value": [1.0, 2.0, 1.5]},
    }


class PlotSensorWindowsTests(unittest.TestCase):
    def test_ground_truth_csv_is_read_by_trial(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            gt_path = Path(temporary_directory) / "gt.csv"
            gt_path.write_text(
                "trial,time_ms,label\n"
                "2,20.0,slip\n"
                "1,10.0,no_slip\n"
                "1,5.0,unknown\n",
                encoding="utf-8",
            )

            ground_truth = _read_ground_truth(gt_path)

            self.assertEqual(
                ground_truth[1],
                [(5.0, -1), (10.0, 0)],
            )
            self.assertEqual(ground_truth[2], [(20.0, 1)])

    def test_random_selection_is_repeatable_and_respects_count(self):
        windows = [window(1, index) for index in range(10)]

        first = select_windows(windows, "random", 3, [], 17)
        second = select_windows(windows, "random", 3, [], 17)

        self.assertEqual(
            [(item["trial"], item["window_index"]) for item in first],
            [(item["trial"], item["window_index"]) for item in second],
        )
        self.assertEqual(len(first), 3)

    def test_specific_selection_fails_for_missing_window(self):
        with self.assertRaisesRegex(ValueError, "not found"):
            select_windows([window(1, 0)], "specific", 1, [
                {"trial": 2, "window_index": 0}
            ], 42)

    def test_specific_window_is_rendered_to_png(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            input_path = root / "labeled.csv"
            fields = [
                "trial",
                "window_index",
                "label",
                "label_method",
                "gt_rows_inside",
                "timestamp_ms_sample_0000",
                "timestamp_ms_sample_0001",
                "value_sample_0000",
                "value_sample_0001",
            ]
            with input_path.open("w", newline="", encoding="utf-8") as output:
                writer = csv.DictWriter(output, fieldnames=fields)
                writer.writeheader()
                writer.writerow({
                    "trial": 3,
                    "window_index": 4,
                    "label": -1,
                    "label_method": "ambiguous",
                    "gt_rows_inside": 0,
                    "timestamp_ms_sample_0000": 1.0,
                    "timestamp_ms_sample_0001": 2.0,
                    "value_sample_0000": 8,
                    "value_sample_0001": 10,
                })

            paths = generate_plots(
                input_path,
                root / "plots",
                "specific",
                1,
                [{"trial": 3, "window_index": 4}],
                42,
            )

            self.assertEqual(len(paths), 1)
            self.assertEqual(
                paths[0].name, "labeled_trial_3_window_4.png"
            )
            self.assertEqual(paths[0].read_bytes()[:8], b"\x89PNG\r\n\x1a\n")


if __name__ == "__main__":
    unittest.main()
