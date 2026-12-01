import csv
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "detection"))
from clean_detection_data import (
    _features_for_row,
    _spectral_features_for_row,
    _channel_columns,
    prepare_data,
    validate_spectral_power_config,
)
from detect_slip import (
    run_detection,
)


class SlipDetectionTests(unittest.TestCase):
    def test_accelerometer_spectral_features_use_sensor_rate_and_keep_axes(self):
        bands = [
            {"name": "90_110Hz", "low_hz": 90, "high_hz": 110},
            {"name": "190_210Hz", "low_hz": 190, "high_hz": 210},
            {"name": "290_310Hz", "low_hz": 290, "high_hz": 310},
        ]
        config = validate_spectral_power_config(
            {
                "sample_rate_hz": 2000,
                "window_function": "rectangular",
                "bands": bands,
                "sensor_overrides": {
                    "accel": {
                        "sample_rate_hz": 800,
                        "bands": bands,
                    }
                },
            }
        )
        channels = {
            axis: [(index, f"{axis}_sample_{index:04d}") for index in range(64)]
            for axis in ("ax", "ay", "az")
        }
        row = {"sensor": "accel"}
        for axis, frequency in zip(("ax", "ay", "az"), (100, 200, 300)):
            for index, column in channels[axis]:
                row[column] = str(
                    math.sin(2 * math.pi * frequency * index / 800)
                )

        features = _spectral_features_for_row(row, channels, [], config)

        self.assertEqual(len(features), 9)
        self.assertEqual(
            {
                axis: max(
                    bands,
                    key=lambda band: features[
                        f"{axis}__spectral_power__{band['name']}"
                    ],
                )["name"]
                for axis in ("ax", "ay", "az")
            },
            {
                "ax": "90_110Hz",
                "ay": "190_210Hz",
                "az": "290_310Hz",
            },
        )

    def test_features_include_centered_rms_and_peak_to_peak(self):
        channels = _channel_columns(
            ["timestamp_ms_sample_0000", "value_sample_0000", "value_sample_0001"]
        )
        row = {"value_sample_0000": "1", "value_sample_0001": "3"}

        features = _features_for_row(row, channels)

        self.assertEqual(features["value__mean"], 2)
        self.assertEqual(features["value__ac_rms"], 1)
        self.assertEqual(features["value__peak_to_peak"], 2)

    def test_logistic_metrics_are_evaluated_on_held_out_trials(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            input_path = root / "windows.csv"
            output_dir = root / "results"
            fields = [
                "trial",
                "window_index",
                "label",
                "gt_rows_inside",
                "gt_overlap_ms",
                "slip_overlap_fraction",
                "no_slip_overlap_fraction",
                "slip_overlap_threshold",
                "no_slip_overlap_threshold",
                "inside_gt_label",
                "next_future_gt_label",
                "gt_overlap_ms",
                "slip_overlap_fraction",
                "no_slip_overlap_fraction",
                "inside_gt_label",
                "next_future_gt_label",
                "gt_frame_count",
                "gt_unknown_frame_count",
                "gt_unknown_frames_discarded",
                "gt_interval_count_all_frames",
                "gt_interval_count_known_frames_only",
                "gt_mean_interval_ms_all_frames",
                "gt_mean_interval_ms_known_frames_only",
                "label_method",
                "value_sample_0000",
                "value_sample_0001",
                "value_sample_0002",
            ]
            with input_path.open("w", newline="", encoding="utf-8") as output:
                writer = csv.DictWriter(output, fieldnames=fields)
                writer.writeheader()
                for trial in range(1, 7):
                    for window_index, (label, value) in enumerate(
                        [(0, 1), (1, 8), (1, 9), (1, 10), (-1, 4)]
                    ):
                        writer.writerow(
                            {
                                "trial": trial,
                                "window_index": window_index,
                                "label": (
                                    -1
                                    if trial == 1 and window_index == 0
                                    else label
                                ),
                                "gt_rows_inside": 0 if window_index == 0 else 1,
                                "gt_overlap_ms": 10 if window_index else "",
                                "slip_overlap_fraction": (
                                    [0.2, 0.6, 0.8, 0.4][window_index - 1]
                                    if window_index
                                    else ""
                                ),
                                "no_slip_overlap_fraction": (
                                    [0.8, 0.4, 0.2, 0.4][window_index - 1]
                                    if window_index
                                    else ""
                                ),
                                "slip_overlap_threshold": 0.5,
                                "no_slip_overlap_threshold": 0.98,
                                "inside_gt_label": (
                                    [0, 1, 1, -1][window_index - 1]
                                    if window_index
                                    else ""
                                ),
                                "next_future_gt_label": (
                                    [None, 0, 0, 1][window_index - 1]
                                    if window_index
                                    else ""
                                ),
                                "gt_frame_count": 30,
                                "gt_unknown_frame_count": 6,
                                "gt_unknown_frames_discarded": 0,
                                "gt_interval_count_all_frames": 24,
                                "gt_interval_count_known_frames_only": 18,
                                "gt_mean_interval_ms_all_frames": 10,
                                "gt_mean_interval_ms_known_frames_only": 15,
                                "label_method": (
                                    "next_future_gt"
                                    if window_index == 0
                                    else "one_gt_weighted_with_neighbors"
                                ),
                                "value_sample_0000": value,
                                "value_sample_0001": value + 0.1,
                                "value_sample_0002": value - 0.1,
                            }
                        )

            predictions_path, metrics_path = run_detection(
                input_path,
                output_dir,
                test_size=0.33,
                random_state=11,
                feature_types=["ac_rms"],
                spectral_power_config={
                    "enabled": True,
                    "sample_rate_hz": 10,
                    "window_function": "rectangular",
                    "bands": [
                        {"name": "low", "low_hz": 0, "high_hz": 3},
                        {"name": "high", "low_hz": 3, "high_hz": 5},
                    ],
                    "logistic_regression": {
                        "C": 1.0,
                        "max_iter": 5000,
                    },
                },
                balance_override_noslipmax=True,
            )

            summary = json.loads(metrics_path.read_text(encoding="utf-8"))
            self.assertNotIn("threshold_algorithm", summary)
            for model_metrics in (
                summary["logistic_regression"]["metrics"],
                summary["spectral_power_model"]["metrics"],
            ):
                confusion = model_metrics[
                    "confusion_matrix_true_rows_0_1_pred_columns_0_1"
                ]
                self.assertEqual(len(confusion), 2)
                self.assertTrue(all(len(row) == 2 for row in confusion))
                self.assertNotIn("prediction_coverage", model_metrics)
            self.assertEqual(
                summary["logistic_regression"]["metrics"]["balanced_accuracy"],
                1.0,
            )
            self.assertEqual(
                summary["spectral_power_model"]["metrics"]["balanced_accuracy"],
                0.5,
            )
            prepared_path = output_dir / "windows_detection_prepared.csv"
            manifest_path = output_dir / "windows_detection_manifest.json"
            model_path = output_dir / "windows_detection_model.joblib"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertIn("ground_truth_velocity", manifest)
            self.assertIsNone(manifest["ground_truth_velocity"])
            training_sampling = manifest["training_sampling"]
            self.assertTrue(training_sampling["balance_override_noslipmax"])
            self.assertEqual(
                training_sampling["actual_slip_count"],
                training_sampling["actual_no_slip_count"],
            )
            self.assertEqual(
                manifest["window_counts"]["known_train_sampled_out"],
                9,
            )
            self.assertEqual(manifest["window_counts"]["test"], 8)
            _, limited_manifest_path = prepare_data(
                input_path,
                output_dir / "limited",
                test_size=0.33,
                random_state=11,
                training_slip_count=1,
                training_no_slip_count=2,
            )
            limited_manifest = json.loads(
                limited_manifest_path.read_text(encoding="utf-8")
            )
            self.assertEqual(
                limited_manifest["training_sampling"]["actual_slip_count"],
                1,
            )
            self.assertEqual(
                limited_manifest["training_sampling"]["actual_no_slip_count"],
                2,
            )
            self.assertEqual(limited_manifest["window_counts"]["test"], 8)

            no_slip_majority_input = output_dir / "no_slip_majority.csv"
            with input_path.open(newline="", encoding="utf-8") as source:
                reader = csv.DictReader(source)
                with no_slip_majority_input.open(
                    "w", newline="", encoding="utf-8"
                ) as output:
                    writer = csv.DictWriter(output, fieldnames=reader.fieldnames)
                    writer.writeheader()
                    for row in reader:
                        row["label"] = (
                            0
                            if int(row["window_index"]) < 3
                            else 1
                            if int(row["window_index"]) == 3
                            else -1
                        )
                        writer.writerow(row)

            balanced_output_dir = output_dir / "balanced"
            run_detection(
                no_slip_majority_input,
                balanced_output_dir,
                test_size=0.33,
                random_state=11,
                feature_types=["ac_rms"],
                balance_override_noslipmax=True,
            )
            balanced_path = (
                balanced_output_dir
                / "no_slip_majority_detection_prepared.csv"
            )
            balanced_manifest_path = (
                balanced_output_dir
                / "no_slip_majority_detection_manifest.json"
            )
            balanced_manifest = json.loads(
                balanced_manifest_path.read_text(encoding="utf-8")
            )
            balanced_sampling = balanced_manifest["training_sampling"]
            self.assertEqual(balanced_sampling["requested_slip_count"], 4)
            self.assertEqual(balanced_sampling["requested_no_slip_count"], 4)
            self.assertEqual(balanced_sampling["actual_slip_count"], 4)
            self.assertEqual(balanced_sampling["actual_no_slip_count"], 4)
            self.assertEqual(
                balanced_sampling["oversampled_slip_duplicates"], 0
            )
            self.assertEqual(
                balanced_manifest["window_counts"]["known_train_sampled_out"],
                8,
            )
            self.assertEqual(balanced_manifest["window_counts"]["test"], 8)
            with balanced_path.open(newline="", encoding="utf-8") as prepared:
                balanced_rows = list(csv.DictReader(prepared))
            self.assertEqual(
                sum(row["split"] == "train" for row in balanced_rows),
                8,
            )

            training_summary = json.loads(
                (output_dir / "windows_detection_training.json").read_text(
                    encoding="utf-8"
                )
            )
            spectral_training_summary = json.loads(
                (
                    output_dir
                    / "windows_detection_spectral_power_training.json"
                ).read_text(encoding="utf-8")
            )
            training_loss_plot = (
                output_dir / training_summary["training_loss_plot"]
            )
            spectral_training_loss_plot = (
                output_dir / spectral_training_summary["training_loss_plot"]
            )
            training_loss_plot_signature = training_loss_plot.read_bytes()[:8]
            spectral_training_loss_plot_signature = (
                spectral_training_loss_plot.read_bytes()[:8]
            )
            with prepared_path.open(newline="", encoding="utf-8") as prepared:
                prepared_rows = list(csv.DictReader(prepared))
            model_exists = model_path.is_file()
            spectral_model_exists = (
                output_dir / "windows_detection_spectral_power_model.joblib"
            ).is_file()
            with predictions_path.open(newline="", encoding="utf-8") as generated:
                predictions = list(csv.DictReader(generated))
            training_predictions_path = (
                output_dir / summary["training_predictions_csv"]
            )
            with training_predictions_path.open(
                newline="", encoding="utf-8"
            ) as generated:
                training_predictions = list(csv.DictReader(generated))
            plot_path = output_dir / summary["plot_png"]
            plot_signature = plot_path.read_bytes()[:8]

        self.assertTrue(model_exists)
        self.assertTrue(spectral_model_exists)
        self.assertEqual(training_loss_plot.parent.name, "training_loss_plots")
        self.assertEqual(
            spectral_training_loss_plot.parent.name,
            "training_loss_plots",
        )
        self.assertEqual(
            training_loss_plot_signature,
            b"\x89PNG\r\n\x1a\n",
        )
        self.assertEqual(
            spectral_training_loss_plot_signature,
            b"\x89PNG\r\n\x1a\n",
        )
        self.assertEqual(
            spectral_training_summary["spectral_power_settings"]["bands"][0]["name"],
            "low",
        )
        self.assertGreaterEqual(training_summary["training_accuracy"], 0.0)
        self.assertLessEqual(training_summary["training_accuracy"], 1.0)
        self.assertEqual(
            summary["logistic_regression"]["training_accuracy"],
            training_summary["training_accuracy"],
        )
        self.assertEqual(
            summary["spectral_power_model"]["training_accuracy"],
            spectral_training_summary["training_accuracy"],
        )
        self.assertIn("spectral_power_model", summary)
        self.assertEqual(training_summary["feature_types"], ["ac_rms"])
        self.assertEqual(training_summary["feature_names"], ["value__ac_rms"])
        self.assertEqual(
            manifest["window_counts"]["unknown_train_excluded"]
            + manifest["window_counts"]["unknown_test_excluded"],
            7,
        )
        self.assertGreater(manifest["window_counts"]["unknown_train_excluded"], 0)
        self.assertGreater(manifest["window_counts"]["unknown_test_excluded"], 0)
        self.assertTrue(
            all(
                row["label"] != "-1"
                for row in prepared_rows
                if row["split"] == "train"
            )
        )
        self.assertTrue(
            any(row["split"] == "excluded_unknown" for row in prepared_rows)
        )
        self.assertEqual(summary["split"]["strategy"], "GroupShuffleSplit by trial")
        self.assertEqual(len(summary["split"]["test_trials"]), 2)
        self.assertEqual(len(predictions), 8)
        self.assertEqual(
            len(training_predictions),
            sum(row["split"] == "train" for row in prepared_rows),
        )
        self.assertTrue(
            all(
                row["split"] == "train"
                and int(row["trial"]) in summary["split"]["train_trials"]
                and row["true_label"] in {"0", "1"}
                for row in training_predictions
            )
        )
        self.assertTrue(
            all(
                "spectral_power_prediction" in row
                and "spectral_power_probability_slip" in row
                and "threshold_prediction" not in row
                and "threshold_score" not in row
                for row in predictions
            )
        )
        self.assertEqual(summary["no_gt_inside_window_count"], 6)
        self.assertEqual(
            summary["no_gt_inside_method_counts"],
            {"next_future_gt": 6},
        )
        inside_one = summary["inside_one_gt_statistics"]
        self.assertEqual(inside_one["window_count"], 24)
        self.assertEqual(
            inside_one["middle_gt_label_counts"],
            {"slip": 12, "no_slip": 6, "unknown": 6, "missing": 0},
        )
        self.assertEqual(
            inside_one["next_future_gt_label_counts"],
            {"slip": 6, "no_slip": 12, "unknown": 0, "missing": 6},
        )
        self.assertAlmostEqual(inside_one["mean_slip_overlap_fraction"], 0.5)
        self.assertAlmostEqual(inside_one["mean_no_slip_overlap_fraction"], 0.45)
        self.assertEqual(inside_one["slip_overlap_threshold"], 0.5)
        self.assertEqual(inside_one["no_slip_overlap_threshold"], 0.98)
        timing = summary["ground_truth_timing_statistics"]
        self.assertEqual(timing["unknown_gt_frame_count"], 6)
        self.assertEqual(timing["unknown_gt_frames_discarded_by_labeler"], 0)
        self.assertEqual(timing["unknown_labeled_window_count"], 7)
        self.assertEqual(
            timing["unknown_labeled_window_counts_by_gt_rows_inside"],
            {"0": 1, "1": 6, "2": 0, "3_plus": 0, "unknown": 0},
        )
        self.assertEqual(timing["mean_interval_ms_all_frames"], 10)
        self.assertEqual(timing["mean_interval_ms_known_frames_only"], 15)
        self.assertEqual(
            inside_one["gt_label_pair_statistics"]["slip->no_slip"][
                "window_count"
            ],
            12,
        )
        self.assertIn("0>none", inside_one["plot_summary"])
        self.assertIn("-1>1", inside_one["plot_summary"])
        self.assertTrue(
            all(
                "inside_gt_label" in row
                and "next_future_gt_label" in row
                and "slip_overlap_fraction" in row
                and "no_slip_overlap_fraction" in row
                and "slip_overlap_threshold" in row
                and "no_slip_overlap_threshold" in row
                for row in predictions
            )
        )
        labeling = summary["labeling_statistics"]["gt_rows_inside_counts"]
        self.assertEqual(labeling["0"], 6)
        self.assertEqual(
            sum(
                labeling[key]
                for key in ("0", "1", "2", "3_plus", "unknown")
            ),
            summary["window_count"],
        )
        train_test = summary["train_test_window_count"]
        self.assertEqual(train_test["sum"], train_test["window_count"])
        self.assertTrue(
            all(
                row["split"] == "test"
                and int(row["trial"]) in summary["split"]["test_trials"]
                for row in predictions
            )
        )
        self.assertTrue(all(row["logistic_prediction"] in {"0", "1"} for row in predictions))
        self.assertEqual(plot_signature, b"\x89PNG\r\n\x1a\n")


if __name__ == "__main__":
    unittest.main()
