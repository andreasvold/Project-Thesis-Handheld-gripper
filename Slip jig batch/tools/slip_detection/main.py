#!/usr/bin/env python3
"""Run selected slip-detection workflow stages from config.json."""

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, Set

from scripts.detection.clean_detection_data import (
    prepare_data,
    validate_spectral_power_config,
)
from scripts.detection.test_detection import run_test
from scripts.detection.train_detection import (
    train_model,
    train_spectral_power_model,
)
from scripts.ground_truth.generate_ground_truth import generate as generate_ground_truth
from scripts.labeling.label_sensor_windows import generate as generate_labeled_windows
from scripts.labeling.plot_sensor_windows import generate_plots


HERE = Path(__file__).resolve().parent
DEFAULT_CONFIG = HERE / "config.json"
STAGE_ORDER = (
    "generate_ground_truth",
    "label_sensor_windows",
    "prepare_detection_data",
    "train_detection",
    "test_detection",
    "plot_sensor_windows",
)
STAGE_DESCRIPTIONS = {
    "generate_ground_truth": "Generate camera ground-truth labels",
    "label_sensor_windows": "Label sensor windows",
    "plot_sensor_windows": "Create sensor-window review plots",
    "prepare_detection_data": "Extract features and exclude unknown training labels",
    "train_detection": "Train the configured slip detector models",
    "test_detection": "Evaluate trained models and create the results plot",
}


def _section(config: Dict[str, Any], name: str) -> Dict[str, Any]:
    value = config.get(name)
    if not isinstance(value, dict):
        raise ValueError(f"config section {name!r} must be an object")
    return value


def _path(paths: Dict[str, Any], name: str, config_dir: Path) -> Path:
    value = paths.get(name)
    if not isinstance(value, str) or not value:
        raise ValueError(f"config path {name!r} must be a non-empty string")
    path = Path(value)
    return path if path.is_absolute() else (config_dir / path).resolve()


def load_config(path: Path) -> Dict[str, Any]:
    try:
        config = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read config {path}: {error}") from error
    if not isinstance(config, dict):
        raise ValueError(f"config root must be a JSON object: {path}")
    return config


def _selected_steps(config: Dict[str, Any]) -> Set[str]:
    steps = config.get("run_steps")
    if not isinstance(steps, list) or not steps:
        raise ValueError("run_steps must be a non-empty list of stage names")
    if any(not isinstance(step, str) for step in steps):
        raise ValueError("every run_steps entry must be a stage name string")
    aliases = {"generate_gt_dry": "generate_ground_truth"}
    normalized_steps = [aliases.get(step, step) for step in steps]
    unknown_steps = sorted(set(normalized_steps) - set(STAGE_ORDER))
    if unknown_steps:
        raise ValueError(
            f"unknown run_steps value(s): {', '.join(unknown_steps)}; "
            f"choose from {', '.join(STAGE_ORDER)}"
        )
    if len(normalized_steps) != len(set(normalized_steps)):
        raise ValueError("run_steps cannot contain duplicate stage names")
    return set(normalized_steps)


def validate_inputs(
    selected_steps: Set[str],
    captures_dir: Path,
    gt_csv: Path,
    labeled_csv: Path,
    prepared_csv: Path | None = None,
    manifest_path: Path | None = None,
    model_path: Path | None = None,
    spectral_model_path: Path | None = None,
) -> None:
    missing = []

    needs_captures = bool(
        selected_steps.intersection(
            {"generate_ground_truth", "label_sensor_windows"}
        )
    )
    if needs_captures and not captures_dir.is_dir():
        missing.append(
            f"capture directory required by selected stages: {captures_dir}"
        )

    if "label_sensor_windows" in selected_steps and "generate_ground_truth" not in selected_steps and not gt_csv.is_file():
        missing.append(
            f"GT CSV required by label_sensor_windows: {gt_csv} "
            "(select generate_ground_truth or provide this file)"
        )

    labeled_consumers = selected_steps.intersection(
        {"prepare_detection_data", "plot_sensor_windows"}
    )
    if (
        labeled_consumers
        and "label_sensor_windows" not in selected_steps
        and not labeled_csv.is_file()
    ):
        requested = " and ".join(
            step
            for step in ("prepare_detection_data", "plot_sensor_windows")
            if step in labeled_consumers
        )
        missing.append(
            f"labeled windows CSV required by {requested}: {labeled_csv} "
            "(select label_sensor_windows or provide this file)"
        )

    prepared_consumers = selected_steps.intersection(
        {"train_detection", "test_detection"}
    )
    if (
        prepared_consumers
        and "prepare_detection_data" not in selected_steps
    ):
        missing_prepared = []
        if prepared_csv is None or not prepared_csv.is_file():
            missing_prepared.append(str(prepared_csv or "prepared detection CSV"))
        if manifest_path is None or not manifest_path.is_file():
            missing_prepared.append(str(manifest_path or "prepared-data manifest"))
        if missing_prepared:
            missing.append(
                "prepared detection data required by "
                + " and ".join(sorted(prepared_consumers))
                + ": "
                + ", ".join(missing_prepared)
                + " (select prepare_detection_data or provide these files)"
            )

    if (
        "test_detection" in selected_steps
        and "train_detection" not in selected_steps
        and (model_path is None or not model_path.is_file())
    ):
        missing.append(
            f"trained detector required by test_detection: "
            f"{model_path or 'trained model file'} "
            "(select train_detection or provide this file)"
        )

    if (
        "test_detection" in selected_steps
        and "train_detection" not in selected_steps
        and spectral_model_path is not None
        and not spectral_model_path.is_file()
    ):
        missing.append(
            f"trained spectral-power model required by test_detection: "
            f"{spectral_model_path} "
            "(select train_detection or provide this file)"
        )

    if missing:
        details = "\n".join(f"  - {item}" for item in missing)
        raise ValueError(f"missing input data for selected stages:\n{details}")


def run_pipeline(config_path: Path) -> None:
    config = load_config(config_path)
    selected_steps = _selected_steps(config)
    config_dir = config_path.resolve().parent
    paths = _section(config, "paths")
    ground_truth = _section(config, "ground_truth")
    dataset = _section(config, "dataset")
    labeling = _section(config, "labeling")
    detection = _section(config, "detection")
    detection_train = _section(detection, "train")
    detection_test = _section(detection, "test")
    plots = _section(config, "plots")
    spectral_power_config = detection_train.get("spectral_power")
    if spectral_power_config is not None and not isinstance(
        spectral_power_config, dict
    ):
        raise ValueError("detection.train.spectral_power must be an object")
    spectral_power_enabled = (
        bool(spectral_power_config.get("enabled", True))
        if spectral_power_config is not None
        else False
    )
    if spectral_power_config is not None and not isinstance(
        spectral_power_config.get("enabled", True), bool
    ):
        raise ValueError("detection.train.spectral_power.enabled must be a boolean")
    logistic_regression_features = detection_train.get("features")
    if logistic_regression_features is not None and (
        not isinstance(logistic_regression_features, list)
        or not logistic_regression_features
        or any(
            not isinstance(feature, str) or not feature
            for feature in logistic_regression_features
        )
    ):
        raise ValueError(
            "detection.train.features must be a non-empty list of feature names"
        )
    training_sampling = detection_train.get("training_sampling", {})
    if not isinstance(training_sampling, dict):
        raise ValueError("detection.train.training_sampling must be an object")
    balance_override_noslipmax = training_sampling.get(
        "balance_override_noslipmax", False
    )
    training_slip_count = training_sampling.get("slip_count")
    training_no_slip_count = training_sampling.get("no_slip_count")
    if not isinstance(balance_override_noslipmax, bool):
        raise ValueError(
            "detection.train.training_sampling.balance_override_noslipmax "
            "must be a boolean"
        )
    for name, value in (
        ("slip_count", training_slip_count),
        ("no_slip_count", training_no_slip_count),
    ):
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, int) or value < 0
        ):
            raise ValueError(
                f"detection.train.training_sampling.{name} "
                "must be a non-negative integer or null"
            )

    captures_dir = _path(paths, "captures_dir", config_dir)
    gt_dir = _path(paths, "ground_truth_dir", config_dir)
    labeled_dir = _path(paths, "labeled_dir", config_dir)
    detection_dir = _path(paths, "detection_dir", config_dir)
    plots_dir = _path(paths, "plots_dir", config_dir)

    condition = dataset.get("condition")
    if not isinstance(condition, str) or not condition:
        raise ValueError("dataset.condition must be a non-empty string")
    try:
        window_size = int(labeling["window_size"])
        expected_trials = int(ground_truth["expected_trials"])
        sigma_multiplier = float(ground_truth["sigma_multiplier"])
        slip_overlap_threshold = float(labeling["slip_overlap_threshold"])
        no_slip_overlap_threshold = float(labeling["no_slip_overlap_threshold"])
        no_gt_inside_method = str(
            labeling.get("no_gt_inside_method", "latest_previous_gt")
        )
        spike_multiplier = float(labeling.get("spike_multiplier", 100.0))
        test_size = float(detection_test["test_size"])
        random_state = int(detection_test["random_state"])
        logistic_regression_max_iter = int(
            detection_train["logistic_regression_max_iter"]
        )
        logistic_regression_random_state = int(detection_train["random_state"])
        plot_mode = str(plots["mode"])
        plot_count = int(plots["count"])
        plot_random_state = int(plots["random_state"])
        specific_windows = plots.get("specific_windows", [])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"invalid or missing pipeline setting: {error}") from error
    if no_gt_inside_method not in ("latest_previous_gt", "next_future_gt"):
        raise ValueError(
            "labeling.no_gt_inside_method must be one of: "
            "latest_previous_gt, next_future_gt"
        )
    if (
        not math.isfinite(spike_multiplier)
        or spike_multiplier <= 0
    ):
        raise ValueError(
            "labeling.spike_multiplier must be a finite positive number"
        )
    if specific_windows is None:
        specific_windows = []
    if not isinstance(specific_windows, list) or any(
        not isinstance(item, dict) for item in specific_windows
    ):
        raise ValueError("plots.specific_windows must be a list of window objects")
    threshold_override = ground_truth.get("threshold_dx_per_ms")
    if threshold_override is not None:
        try:
            threshold_override = float(threshold_override)
        except (TypeError, ValueError) as error:
            raise ValueError(
                "ground_truth.threshold_dx_per_ms must be a number or null"
            ) from error

    gt_csv = gt_dir / f"{condition}.csv"
    labeled_csv = labeled_dir / f"{condition}_N{window_size}.csv"
    detection_prefix = f"{labeled_csv.stem}_detection"
    prepared_csv = detection_dir / f"{detection_prefix}_prepared.csv"
    manifest_path = detection_dir / f"{detection_prefix}_manifest.json"
    model_path = detection_dir / f"{detection_prefix}_model.joblib"
    spectral_model_path = (
        detection_dir / f"{detection_prefix}_spectral_power_model.joblib"
    )
    validate_inputs(
        selected_steps,
        captures_dir,
        gt_csv,
        labeled_csv,
        prepared_csv,
        manifest_path,
        model_path,
        spectral_model_path if spectral_power_enabled else None,
    )
    if (
        spectral_power_enabled
        and "train_detection" in selected_steps
        and "prepare_detection_data" not in selected_steps
    ):
        try:
            prepared_manifest = json.loads(
                manifest_path.read_text(encoding="utf-8")
            )
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(
                f"cannot read prepared-data manifest {manifest_path}: {error}"
            ) from error
        current_spectral_settings = validate_spectral_power_config(
            spectral_power_config
        )
        prepared_spectral_settings = (
            prepared_manifest.get("spectral_power")
            if isinstance(prepared_manifest, dict)
            else None
        )
        extraction_settings = (
            "sample_rate_hz",
            "window_function",
            "remove_mean",
            "log_transform",
            "power_floor",
            "bands",
            "sensor_overrides",
        )
        if not isinstance(prepared_spectral_settings, dict) or any(
            prepared_spectral_settings.get(key) != current_spectral_settings[key]
            for key in extraction_settings
        ):
            raise ValueError(
                "spectral-power settings differ from the prepared data; "
                "select prepare_detection_data before training"
            )

    print(
        "Selected stages: "
        + ", ".join(stage for stage in STAGE_ORDER if stage in selected_steps)
    )
    training_predictions_path = None
    for stage_number, stage in enumerate(STAGE_ORDER, start=1):
        if stage not in selected_steps:
            print(f"Skipping {stage}: not selected")
            continue
        print(f"{stage_number}/{len(STAGE_ORDER)}: {STAGE_DESCRIPTIONS[stage]}")
        if stage == "generate_ground_truth":
            generate_ground_truth(
                captures_dir,
                gt_dir,
                sigma_multiplier,
                expected_trials,
                threshold_override,
                condition,
            )
        elif stage == "label_sensor_windows":
            generate_labeled_windows(
                gt_csv,
                captures_dir,
                None,
                window_size,
                labeled_csv,
                slip_overlap_threshold,
                no_slip_overlap_threshold,
                no_gt_inside_method,
                spike_multiplier,
            )
        elif stage == "prepare_detection_data":
            prepare_data(
                labeled_csv,
                detection_dir,
                test_size,
                random_state,
                spectral_power_config if spectral_power_enabled else None,
                gt_csv,
                gt_dir / "dataset_summary.json",
                balance_override_noslipmax,
                training_slip_count,
                training_no_slip_count,
            )
        elif stage == "train_detection":
            train_model(
                prepared_csv,
                manifest_path,
                detection_dir,
                logistic_regression_max_iter,
                logistic_regression_random_state,
                logistic_regression_features,
            )
            if spectral_power_enabled:
                classifier_config = spectral_power_config.get(
                    "logistic_regression", {}
                )
                if not isinstance(classifier_config, dict):
                    raise ValueError(
                        "detection.train.spectral_power.logistic_regression "
                        "must be an object"
                    )
                try:
                    spectral_max_iter = int(classifier_config.get("max_iter", 5000))
                    spectral_c = float(classifier_config.get("C", 1.0))
                except (TypeError, ValueError) as error:
                    raise ValueError(
                        "invalid spectral-power logistic-regression settings"
                    ) from error
                spectral_class_weight = classifier_config.get("class_weight")
                train_spectral_power_model(
                    prepared_csv,
                    manifest_path,
                    detection_dir,
                    spectral_max_iter,
                    logistic_regression_random_state,
                    spectral_c,
                    spectral_class_weight,
                )
        elif stage == "test_detection":
            run_test(
                prepared_csv,
                manifest_path,
                model_path,
                detection_dir,
                spectral_model_path if spectral_power_enabled else None,
            )
            training_predictions_path = (
                detection_dir / f"{detection_prefix}_training_predictions.csv"
            )
        elif stage == "plot_sensor_windows":
            generate_plots(
                labeled_csv,
                plots_dir,
                plot_mode,
                plot_count,
                specific_windows,
                plot_random_state,
                gt_csv,
                training_predictions_path,
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help=f"pipeline JSON config (default: {DEFAULT_CONFIG})",
    )
    args = parser.parse_args()
    try:
        run_pipeline(args.config)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    main()
