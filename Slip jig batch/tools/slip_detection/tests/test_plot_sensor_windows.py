import csv
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "labeling"))
import plot_sensor_windows as plot_sensor_windows_module
from plot_sensor_windows import (
    _model_decision_text,
    _read_ground_truth,
    _read_predictions,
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

    def test_test_window_plot_includes_model_decisions(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            input_path = root / "labeled.csv"
            input_path.write_text(
                "trial,window_index,label,label_method,"
                "gt_rows_inside,"
                "timestamp_ms_sample_0000,timestamp_ms_sample_0001,"
                "value_sample_0000,value_sample_0001\n"
                "3,4,1,overlap,1,1.0,2.0,8,10\n",
                encoding="utf-8",
            )
            predictions_path = root / "predictions.csv"
            predictions_path.write_text(
                "trial,window_index,split,true_label,logistic_prediction,"
                "logistic_probability_slip,spectral_power_prediction,"
                "spectral_power_probability_slip\n"
                "3,4,train,1,0,0.25,1,0.8\n",
                encoding="utf-8",
            )

            predictions = _read_predictions(predictions_path)[(3, 4)]
            titles = []
            original_subplots = plot_sensor_windows_module.plt.subplots

            def capture_title(*args, **kwargs):
                figure, axis = original_subplots(*args, **kwargs)
                original_set_title = axis.set_title

                def set_title(title, *title_args, **title_kwargs):
                    titles.append(title)
                    return original_set_title(
                        title, *title_args, **title_kwargs
                    )

                axis.set_title = set_title
                return figure, axis

            with patch.object(
                plot_sensor_windows_module.plt,
                "subplots",
                side_effect=capture_title,
            ):
                paths = generate_plots(
                    input_path,
                    root / "plots",
                    "specific",
                    1,
                    [{"trial": 3, "window_index": 4}],
                    42,
                    predictions_path=predictions_path,
                )

            self.assertEqual(
                _model_decision_text(predictions),
                "Model decision: Logistic regression: NO-SLIP "
                "(P(slip)=25%); Spectral power: SLIP (P(slip)=80%)",
            )
            self.assertEqual(len(paths), 1)
            self.assertEqual(paths[0].read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
            self.assertIn("True label: SLIP", titles[0])
            self.assertIn("GT rows inside: 1 | Label method: overlap", titles[0])
            self.assertIn("Logistic regression: NO-SLIP (P(slip)=25%)", titles[0])
            self.assertIn("Spectral power: SLIP (P(slip)=80%)", titles[0])

    def test_test_set_predictions_are_rejected_for_window_plots(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            predictions_path = Path(temporary_directory) / "predictions.csv"
            predictions_path.write_text(
                "trial,window_index,split,true_label,logistic_prediction,"
                "logistic_probability_slip\n"
                "3,4,test,1,1,0.8\n",
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "only accept training"):
                _read_predictions(predictions_path)


if __name__ == "__main__":
    unittest.main()
