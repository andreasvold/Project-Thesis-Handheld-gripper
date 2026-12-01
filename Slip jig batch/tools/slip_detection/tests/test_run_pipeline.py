import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from main import load_config, run_pipeline, validate_inputs


class RunPipelineTests(unittest.TestCase):
    def test_config_loader_accepts_utf8_bom(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            config_path = Path(temporary_directory) / "config.json"
            config_path.write_text(
                json.dumps({"paths": {}}), encoding="utf-8-sig"
            )

            self.assertEqual(load_config(config_path), {"paths": {}})

    def test_config_root_must_be_an_object(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            config_path = Path(temporary_directory) / "config.json"
            config_path.write_text("[]", encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "root must be a JSON object"):
                load_config(config_path)

    def test_selected_label_stage_reports_missing_ground_truth(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            captures = root / "captures"
            captures.mkdir()

            with self.assertRaisesRegex(
                ValueError, "GT CSV required by label_sensor_windows"
            ):
                validate_inputs(
                    {"label_sensor_windows"},
                    captures,
                    root / "data" / "GT dry" / "condition.csv",
                    root / "data" / "Labeled dry" / "windows.csv",
                )

    def test_detection_preparation_and_plot_report_missing_labeled_windows(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)

            with self.assertRaisesRegex(
                ValueError,
                "labeled windows CSV required by prepare_detection_data and plot_sensor_windows",
            ):
                validate_inputs(
                    {"prepare_detection_data", "plot_sensor_windows"},
                    root / "captures",
                    root / "data" / "GT dry" / "condition.csv",
                    root / "data" / "Labeled dry" / "windows.csv",
                )

    def test_test_stage_requires_prepared_data_and_a_trained_model(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)

            with self.assertRaisesRegex(
                ValueError,
                "prepared detection data required by test_detection",
            ):
                validate_inputs(
                    {"test_detection"},
                    root / "captures",
                    root / "data" / "GT dry" / "condition.csv",
                    root / "data" / "Labeled dry" / "windows.csv",
                    root / "data" / "Detection results" / "prepared.csv",
                    root / "data" / "Detection results" / "manifest.json",
                    root / "data" / "Detection results" / "model.joblib",
                )

    def test_plot_only_selection_runs_without_upstream_stages(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            labeled_dir = root / "data" / "Labeled dry"
            labeled_dir.mkdir(parents=True)
            labeled_csv = labeled_dir / "condition_N2.csv"
            labeled_csv.write_text(
                "trial,window_index,label,label_method,"
                "timestamp_ms_sample_0000,timestamp_ms_sample_0001,"
                "value_sample_0000,value_sample_0001\n"
                "1,0,-1,test,1.0,2.0,4.0,5.0\n",
                encoding="utf-8",
            )
            gt_dir = root / "data" / "GT dry"
            gt_dir.mkdir(parents=True)
            (gt_dir / "condition.csv").write_text(
                "trial,time_ms,label\n1,1.5,unknown\n",
                encoding="utf-8",
            )
            config = {
                "run_steps": ["plot_sensor_windows"],
                "paths": {
                    "captures_dir": "missing captures",
                    "ground_truth_dir": "data/GT dry",
                    "labeled_dir": "data/Labeled dry",
                    "detection_dir": "data/Detection results",
                    "plots_dir": "data/Window plots",
                },
                "ground_truth": {
                    "sigma_multiplier": 3,
                    "expected_trials": 10,
                    "threshold_dx_per_ms": None,
                },
                "dataset": {
                    "condition": "condition",
                },
                "labeling": {
                    "window_size": 2,
                    "slip_overlap_threshold": 0.5,
                    "no_slip_overlap_threshold": 0.98,
                },
                "detection": {
                    "train": {
                        "logistic_regression_max_iter": 2000,
                        "random_state": 42,
                    },
                    "test": {
                        "test_size": 0.2,
                        "random_state": 42,
                    },
                },
                "plots": {
                    "mode": "specific",
                    "count": 1,
                    "random_state": 42,
                    "specific_windows": [{"trial": 1, "window_index": 0}],
                },
            }
            config_path = root / "config.json"
            config_path.write_text(json.dumps(config), encoding="utf-8")

            run_pipeline(config_path)

            plot_path = root / "data" / "Window plots" / "condition_N2_trial_1_window_0.png"
            self.assertTrue(plot_path.is_file())

    def test_selected_stages_run_plots_after_detection_with_predictions(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            (root / "captures").mkdir()
            config = {
                "run_steps": [
                    "generate_ground_truth",
                    "label_sensor_windows",
                    "plot_sensor_windows",
                    "prepare_detection_data",
                    "train_detection",
                    "test_detection",
                ],
                "paths": {
                    "captures_dir": "captures",
                    "ground_truth_dir": "data/GT dry",
                    "labeled_dir": "data/Labeled dry",
                    "detection_dir": "data/Detection results",
                    "plots_dir": "data/Window plots",
                },
                "ground_truth": {
                    "sigma_multiplier": 3,
                    "expected_trials": 10,
                    "threshold_dx_per_ms": None,
                },
                "dataset": {
                    "condition": "condition",
                },
                "labeling": {
                    "window_size": 2,
                    "slip_overlap_threshold": 0.5,
                    "no_slip_overlap_threshold": 0.98,
                },
                "detection": {
                    "train": {
                        "logistic_regression_max_iter": 2000,
                        "random_state": 42,
                        "features": ["ac_rms"],
                        "spectral_power": {
                            "enabled": True,
                            "logistic_regression": {
                                "C": 1.0,
                                "max_iter": 5000,
                            },
                        },
                    },
                    "test": {
                        "test_size": 0.2,
                        "random_state": 42,
                    },
                },
                "plots": {
                    "mode": "specific",
                    "count": 1,
                    "random_state": 42,
                    "specific_windows": [{"trial": 1, "window_index": 0}],
                },
            }
            config_path = root / "config.json"
            config_path.write_text(json.dumps(config), encoding="utf-8")
            stage_calls = []

            def fake_generate_gt(*args):
                stage_calls.append("generate_ground_truth")
                output_dir = args[1]
                output_dir.mkdir(parents=True, exist_ok=True)
                (output_dir / "condition.csv").write_text("", encoding="utf-8")

            def fake_label_windows(*args):
                stage_calls.append("label_sensor_windows")
                output_path = args[4]
                output_path.parent.mkdir(parents=True, exist_ok=True)
                output_path.write_text("", encoding="utf-8")

            def fake_plots(*args):
                stage_calls.append("plot_sensor_windows")

            def fake_prepare(*args):
                stage_calls.append("prepare_detection_data")

            def fake_train(*args):
                stage_calls.append("train_detection")

            def fake_train_spectral(*args):
                stage_calls.append("train_spectral_power_model")

            def fake_test(*args):
                stage_calls.append("test_detection")
                return (
                    root / "data" / "Detection results" / "condition_N2_detection_predictions.csv",
                    root / "data" / "Detection results" / "condition_N2_metrics.json",
                )

            with (
                patch("main.generate_ground_truth", side_effect=fake_generate_gt),
                patch(
                    "main.generate_labeled_windows",
                    side_effect=fake_label_windows,
                ) as label_windows_mock,
                patch("main.generate_plots", side_effect=fake_plots) as plot_mock,
                patch("main.prepare_data", side_effect=fake_prepare) as prepare_mock,
                patch("main.train_model", side_effect=fake_train) as train_model_mock,
                patch(
                    "main.train_spectral_power_model", side_effect=fake_train_spectral
                ) as spectral_train_mock,
                patch("main.run_test", side_effect=fake_test),
            ):
                run_pipeline(config_path)

            self.assertIsNone(label_windows_mock.call_args.args[2])
            self.assertEqual(
                label_windows_mock.call_args.args[4].name,
                "condition_N2.csv",
            )
            self.assertEqual(train_model_mock.call_args.args[-1], ["ac_rms"])
            self.assertTrue(prepare_mock.call_args.args[4]["enabled"])
            self.assertFalse(prepare_mock.call_args.args[7])
            self.assertEqual(spectral_train_mock.call_args.args[-2], 1.0)
            self.assertEqual(
                stage_calls,
                [
                    "generate_ground_truth",
                    "label_sensor_windows",
                    "prepare_detection_data",
                    "train_detection",
                    "train_spectral_power_model",
                    "test_detection",
                    "plot_sensor_windows",
                ],
            )
            self.assertEqual(
                Path(plot_mock.call_args.args[-1]).name,
                "condition_N2_detection_training_predictions.csv",
            )


if __name__ == "__main__":
    unittest.main()
