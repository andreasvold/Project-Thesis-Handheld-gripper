import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_all_experiments import _config_for_condition, run_all


class RunAllExperimentsTests(unittest.TestCase):
    def test_config_uses_each_condition_and_keeps_paths_separated(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            config = {
                "run_steps": ["test_detection"],
                "paths": {
                    "captures_dir": "captures",
                    "ground_truth_dir": "data/GT dry/dry/PiezoDisk/smoothPLA",
                    "labeled_dir": "data/Labeled dry/dry/PiezoDisk/smoothPLA",
                    "detection_dir": "data/Detection results/dry/PiezoDisk/smoothPLA",
                    "plots_dir": "data/Window plots/dry/PiezoDisk/smoothPLA",
                },
                "dataset": {"condition": "old_condition"},
            }

            experiment = _config_for_condition(
                config,
                root,
                "groovePLA_Accel_Silicone_5mm_aluminium_doublesidedtape",
                "20261201_165959_123456",
            )

            self.assertEqual(
                experiment["dataset"]["condition"],
                "groovePLA_Accel_Silicone_5mm_aluminium_doublesidedtape",
            )
            for key, category in (
                ("ground_truth_dir", "GT dry"),
                ("labeled_dir", "Labeled dry"),
                ("detection_dir", "Detection results"),
                ("plots_dir", "Window plots"),
            ):
                self.assertEqual(
                    experiment["paths"][key],
                    str(
                        root
                        / "data"
                        / category
                        / "dry"
                        / "20261201_165959_123456"
                        / "Accel"
                        / "groovePLA"
                    ),
                )
            self.assertEqual(
                experiment["run_steps"],
                [
                    "generate_ground_truth",
                    "label_sensor_windows",
                    "prepare_detection_data",
                    "train_detection",
                    "test_detection",
                    "plot_sensor_windows",
                ],
            )
            self.assertEqual(config["dataset"]["condition"], "old_condition")

    def test_entered_folder_name_is_used_for_batch_outputs(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            config = {
                "run_steps": [],
                "paths": {
                    "captures_dir": "captures",
                    "ground_truth_dir": "data/GT dry/dry/PiezoDisk/smoothPLA",
                    "labeled_dir": "data/Labeled dry/dry/PiezoDisk/smoothPLA",
                    "detection_dir": "data/Detection results/dry/PiezoDisk/smoothPLA",
                    "plots_dir": "data/Window plots/dry/PiezoDisk/smoothPLA",
                },
                "ground_truth": {"expected_trials": 2},
                "labeling": {"window_size": 64},
                "detection": {"train": {"spectral_power": {"bands": []}}},
                "dataset": {"condition": "old_condition"},
            }
            config_path = root / "config.json"
            config_path.write_text(json.dumps(config), encoding="utf-8")
            experiment_configs = []

            def fake_subprocess(command, **kwargs):
                experiment_configs.append(
                    json.loads(Path(command[-1]).read_text(encoding="utf-8"))
                )
                return SimpleNamespace(
                    stdout="pipeline complete",
                    stderr="",
                    returncode=0,
                )

            with (
                patch(
                    "run_all_experiments.discover_datasets",
                    return_value={"smoothPLA_Accel_tape": []},
                ),
                patch(
                    "builtins.input",
                    return_value="trial batch 1",
                ),
                patch(
                    "run_all_experiments.subprocess.run",
                    side_effect=fake_subprocess,
                ),
            ):
                self.assertEqual(run_all(config_path), 0)

            batch_dir = (
                root / "data" / "Detection results" / "batch_runs" / "trial batch 1"
            )
            summary = json.loads(
                (batch_dir / "summary.json").read_text(encoding="utf-8")
            )
            self.assertEqual(summary["run_id"], "trial batch 1")
            self.assertEqual(len(experiment_configs), 1)
            self.assertIn(
                str(
                    root
                    / "data"
                    / "GT dry"
                    / "dry"
                    / "trial batch 1"
                    / "Accel"
                    / "smoothPLA"
                ),
                experiment_configs[0]["paths"]["ground_truth_dir"],
            )

    def test_invalid_entered_folder_name_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            config = {
                "paths": {
                    "captures_dir": "captures",
                    "ground_truth_dir": "data/GT dry/dry/PiezoDisk/smoothPLA",
                    "labeled_dir": "data/Labeled dry/dry/PiezoDisk/smoothPLA",
                    "detection_dir": "data/Detection results/dry/PiezoDisk/smoothPLA",
                    "plots_dir": "data/Window plots/dry/PiezoDisk/smoothPLA",
                },
                "ground_truth": {"expected_trials": 1},
            }
            config_path = root / "config.json"
            config_path.write_text(json.dumps(config), encoding="utf-8")

            with (
                patch(
                    "run_all_experiments.discover_datasets",
                    return_value={"smoothPLA_Accel_tape": []},
                ),
                patch("builtins.input", return_value="../outside"),
                self.assertRaisesRegex(ValueError, "single valid name"),
            ):
                run_all(config_path)

    def test_dry_run_discovers_conditions_without_creating_outputs(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            captures = root / "captures"
            captures.mkdir()
            condition = "smoothPLA_Accel_Silicone_5mm"
            for trial in range(1, 3):
                (captures / f"Mov{trial}_{condition}.txt").write_text(
                    "", encoding="utf-8"
                )
            config = {
                "run_steps": [],
                "paths": {
                    "captures_dir": str(captures),
                    "ground_truth_dir": str(root / "GT dry" / "dry" / "Accel" / "smoothPLA"),
                    "labeled_dir": str(root / "Labeled dry" / "dry" / "Accel" / "smoothPLA"),
                    "detection_dir": str(
                        root / "Detection results" / "dry" / "Accel" / "smoothPLA"
                    ),
                    "plots_dir": str(root / "Window plots" / "dry" / "Accel" / "smoothPLA"),
                },
                "ground_truth": {"expected_trials": 2},
                "dataset": {"condition": condition},
                "labeling": {"window_size": 64},
                "detection": {"train": {"spectral_power": {"bands": []}}},
            }
            config_path = root / "config.json"
            config_path.write_text(
                json.dumps(config),
                encoding="utf-8",
            )

            self.assertEqual(run_all(config_path, dry_run=True), 0)
            self.assertFalse((root / "Detection results").exists())


if __name__ == "__main__":
    unittest.main()
