import json
import sys
import tempfile
import unittest
from pathlib import Path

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
            )

            self.assertEqual(
                experiment["dataset"]["condition"],
                "groovePLA_Accel_Silicone_5mm_aluminium_doublesidedtape",
            )
            self.assertEqual(
                experiment["paths"]["detection_dir"],
                str(
                    (root / "data" / "Detection results" / "dry" / "Accel" / "groovePLA")
                ),
            )
            self.assertEqual(
                experiment["run_steps"],
                [
                    "generate_ground_truth",
                    "label_sensor_windows",
                    "plot_sensor_windows",
                    "prepare_detection_data",
                    "train_detection",
                    "test_detection",
                ],
            )
            self.assertEqual(config["dataset"]["condition"], "old_condition")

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
