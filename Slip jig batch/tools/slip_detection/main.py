#!/usr/bin/env python3
"""Run selected slip-detection workflow stages from config.json."""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Set

from generate_gt_dry import generate as generate_ground_truth
from label_sensor_windows import generate as generate_labeled_windows
from plot_sensor_windows import generate_plots


def run_detection(*args):
    from detect_slip import run_detection as detect

    return detect(*args)


HERE = Path(__file__).resolve().parent
DEFAULT_CONFIG = HERE / "config.json"
STAGE_ORDER = (
    "generate_gt_dry",
    "label_sensor_windows",
    "plot_sensor_windows",
    "detect_slip",
)
STAGE_DESCRIPTIONS = {
    "generate_gt_dry": "Generate camera ground-truth labels",
    "label_sensor_windows": "Label sensor windows",
    "detect_slip": "Run slip detection",
    "plot_sensor_windows": "Create sensor-window review plots",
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
    unknown_steps = sorted(set(steps) - set(STAGE_ORDER))
    if unknown_steps:
        raise ValueError(
            f"unknown run_steps value(s): {', '.join(unknown_steps)}; "
            f"choose from {', '.join(STAGE_ORDER)}"
        )
    if len(steps) != len(set(steps)):
        raise ValueError("run_steps cannot contain duplicate stage names")
    return set(steps)


def validate_inputs(
    selected_steps: Set[str],
    captures_dir: Path,
    gt_csv: Path,
    labeled_csv: Path,
) -> None:
    missing = []

    needs_captures = bool(
        selected_steps.intersection(
            {"generate_gt_dry", "label_sensor_windows"}
        )
    )
    if needs_captures and not captures_dir.is_dir():
        missing.append(
            f"capture directory required by selected stages: {captures_dir}"
        )

    if (
        "label_sensor_windows" in selected_steps
        and "generate_gt_dry" not in selected_steps
        and not gt_csv.is_file()
    ):
        missing.append(
            f"GT CSV required by label_sensor_windows: {gt_csv} "
            "(select generate_gt_dry or provide this file)"
        )

    needs_labeled_csv = bool(
        selected_steps.intersection({"detect_slip", "plot_sensor_windows"})
    )
    if (
        needs_labeled_csv
        and "label_sensor_windows" not in selected_steps
        and not labeled_csv.is_file()
    ):
        requested = " and ".join(
            step
            for step in ("detect_slip", "plot_sensor_windows")
            if step in selected_steps
        )
        missing.append(
            f"labeled windows CSV required by {requested}: {labeled_csv} "
            "(select label_sensor_windows or provide this file)"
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
    plots = _section(config, "plots")

    captures_dir = _path(paths, "captures_dir", config_dir)
    gt_dir = _path(paths, "ground_truth_dir", config_dir)
    labeled_dir = _path(paths, "labeled_dir", config_dir)
    detection_dir = _path(paths, "detection_dir", config_dir)
    plots_dir = _path(paths, "plots_dir", config_dir)

    condition = dataset.get("condition")
    sensor = dataset.get("sensor")
    if not isinstance(condition, str) or not condition:
        raise ValueError("dataset.condition must be a non-empty string")
    if not isinstance(sensor, str) or not sensor:
        raise ValueError("dataset.sensor must be a non-empty string")
    try:
        window_size = int(labeling["window_size"])
        expected_trials = int(ground_truth["expected_trials"])
        sigma_multiplier = float(ground_truth["sigma_multiplier"])
        slip_overlap_threshold = float(labeling["slip_overlap_threshold"])
        no_slip_overlap_threshold = float(labeling["no_slip_overlap_threshold"])
        no_gt_inside_method = str(
            labeling.get("no_gt_inside_method", "latest_previous_gt")
        )
        no_slip_feature_threshold = float(detection["no_slip_feature_threshold"])
        slip_feature_threshold = float(detection["slip_feature_threshold"])
        threshold_feature = str(detection["threshold_feature"])
        test_size = float(detection["test_size"])
        random_state = int(detection["random_state"])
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
    labeled_csv = labeled_dir / f"{condition}_{sensor}_N{window_size}.csv"
    validate_inputs(selected_steps, captures_dir, gt_csv, labeled_csv)

    print(
        "Selected stages: "
        + ", ".join(stage for stage in STAGE_ORDER if stage in selected_steps)
    )
    for stage_number, stage in enumerate(STAGE_ORDER, start=1):
        if stage not in selected_steps:
            print(f"Skipping {stage}: not selected")
            continue
        print(f"{stage_number}/4: {STAGE_DESCRIPTIONS[stage]}")
        if stage == "generate_gt_dry":
            generate_ground_truth(
                captures_dir,
                gt_dir,
                sigma_multiplier,
                expected_trials,
                threshold_override,
            )
        elif stage == "label_sensor_windows":
            generate_labeled_windows(
                gt_csv,
                captures_dir,
                sensor,
                window_size,
                labeled_csv,
                slip_overlap_threshold,
                no_slip_overlap_threshold,
                no_gt_inside_method,
            )
        elif stage == "detect_slip":
            run_detection(
                labeled_csv,
                detection_dir,
                no_slip_feature_threshold,
                slip_feature_threshold,
                threshold_feature,
                test_size,
                random_state,
            )
        else:
            generate_plots(
                labeled_csv,
                plots_dir,
                plot_mode,
                plot_count,
                specific_windows,
                plot_random_state,
                gt_csv,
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
