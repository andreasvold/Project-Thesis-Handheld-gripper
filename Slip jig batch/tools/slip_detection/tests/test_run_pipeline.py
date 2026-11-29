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
                    root / "GT dry" / "condition.csv",
                    root / "Labeled dry" / "windows.csv",
                )

    def test_detection_and_plot_report_missing_labeled_windows(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)

            with self.assertRaisesRegex(
                ValueError, "labeled windows CSV required by detect_slip and plot_sensor_windows"
            ):
                validate_inputs(
                    {"detect_slip", "plot_sensor_windows"},
                    root / "captures",
                    root / "GT dry" / "condition.csv",
                    root / "Labeled dry" / "windows.csv",
                )

    def test_plot_only_selection_runs_without_upstream_stages(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            labeled_dir = root / "Labeled dry"
            labeled_dir.mkdir()
            labeled_csv = labeled_dir / "condition_piezodisk_N2.csv"
            labeled_csv.write_text(
                "trial,window_index,label,label_method,"
                "timestamp_ms_sample_0000,timestamp_ms_sample_0001,"
                "value_sample_0000,value_sample_0001\n"
                "1,0,-1,test,1.0,2.0,4.0,5.0\n",
                encoding="utf-8",
            )
            gt_dir = root / "GT dry"
            gt_dir.mkdir()
            (gt_dir / "condition.csv").write_text(
                "trial,time_ms,label\n1,1.5,unknown\n",
                encoding="utf-8",
            )
            config = {
                "run_steps": ["plot_sensor_windows"],
                "paths": {
                    "captures_dir": "missing captures",
                    "ground_truth_dir": "GT dry",
                    "labeled_dir": "Labeled dry",
                    "detection_dir": "Detection results",
                    "plots_dir": "Window plots",
                },
                "ground_truth": {
                    "sigma_multiplier": 3,
                    "expected_trials": 10,
                    "threshold_dx_per_ms": None,
                },
                "dataset": {
                    "condition": "condition",
                    "sensor": "piezodisk",
                },
                "labeling": {
                    "window_size": 2,
                    "slip_overlap_threshold": 0.5,
                    "no_slip_overlap_threshold": 0.98,
                },
                "detection": {
                    "no_slip_feature_threshold": 0.4,
                    "slip_feature_threshold": 0.5,
                    "threshold_feature": "ac_rms",
                    "test_size": 0.2,
                    "random_state": 42,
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

            plot_path = root / "Window plots" / "condition_piezodisk_N2_trial_1_window_0.png"
            self.assertTrue(plot_path.is_file())

    def test_selected_stages_run_in_plot_before_detection_order(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            (root / "captures").mkdir()
            config = {
                "run_steps": [
                    "generate_gt_dry",
                    "label_sensor_windows",
                    "detect_slip",
                    "plot_sensor_windows",
                ],
                "paths": {
                    "captures_dir": "captures",
                    "ground_truth_dir": "GT dry",
                    "labeled_dir": "Labeled dry",
                    "detection_dir": "Detection results",
                    "plots_dir": "Window plots",
                },
                "ground_truth": {
                    "sigma_multiplier": 3,
                    "expected_trials": 10,
                    "threshold_dx_per_ms": None,
                },
                "dataset": {
                    "condition": "condition",
                    "sensor": "piezodisk",
                },
                "labeling": {
                    "window_size": 2,
                    "slip_overlap_threshold": 0.5,
                    "no_slip_overlap_threshold": 0.98,
                },
                "detection": {
                    "no_slip_feature_threshold": 0.4,
                    "slip_feature_threshold": 0.5,
                    "threshold_feature": "ac_rms",
                    "test_size": 0.2,
                    "random_state": 42,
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
                stage_calls.append("generate_gt_dry")
                output_dir = args[1]
                output_dir.mkdir(parents=True, exist_ok=True)
                (output_dir / "condition.csv").write_text("", encoding="utf-8")

            def fake_label_windows(*args):
                stage_calls.append("label_sensor_windows")
                output_path = args[4]
                output_path.parent.mkdir(parents=True, exist_ok=True)
                output_path.write_text("", encoding="utf-8")

            def fake_detection(*args):
                stage_calls.append("detect_slip")

            def fake_plots(*args):
                stage_calls.append("plot_sensor_windows")

            with (
                patch("main.generate_ground_truth", side_effect=fake_generate_gt),
                patch("main.generate_labeled_windows", side_effect=fake_label_windows),
                patch("main.run_detection", side_effect=fake_detection),
                patch("main.generate_plots", side_effect=fake_plots),
            ):
                run_pipeline(config_path)

            self.assertEqual(
                stage_calls,
                [
                    "generate_gt_dry",
                    "label_sensor_windows",
                    "plot_sensor_windows",
                    "detect_slip",
                ],
            )


if __name__ == "__main__":
    unittest.main()
