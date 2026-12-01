#!/usr/bin/env python3
"""Run the configured slip-detection pipeline for every complete capture condition."""

import argparse
import copy
import json
import re
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

from main import DEFAULT_CONFIG, STAGE_ORDER, _path, load_config
from scripts.ground_truth.generate_ground_truth import discover_datasets


HERE = Path(__file__).resolve().parent
MAIN_SCRIPT = HERE / "main.py"
OUTPUT_KEYS = (
    "ground_truth_dir",
    "labeled_dir",
    "detection_dir",
    "plots_dir",
)


def _experiment_output_path(
    configured_path: Path,
    condition: str,
    run_id: str,
) -> Path:
    parts = condition.split("_", maxsplit=2)
    if len(parts) != 3:
        raise ValueError(
            f"condition {condition!r} must begin with material and sensor names"
        )
    material, sensor, _ = parts
    category_root = configured_path.parents[2]
    relative_path = configured_path.relative_to(category_root)
    if len(relative_path.parts) != 3:
        raise ValueError(
            f"configured dataset directory must have the form "
            f"<category>/<environment>/<sensor>/<material>: {configured_path}"
        )
    environment = relative_path.parts[0]
    return category_root / environment / run_id / sensor / material


def _config_for_condition(
    base_config: Dict[str, Any],
    config_dir: Path,
    condition: str,
    run_id: str,
) -> Dict[str, Any]:
    config = copy.deepcopy(base_config)
    paths = config.get("paths")
    if not isinstance(paths, dict):
        raise ValueError("config.paths must be an object")

    capture_dir = _path(paths, "captures_dir", config_dir)
    for key in OUTPUT_KEYS:
        configured_path = _path(paths, key, config_dir)
        paths[key] = str(
            _experiment_output_path(configured_path, condition, run_id)
        )
    paths["captures_dir"] = str(capture_dir)
    config["run_steps"] = list(STAGE_ORDER)

    dataset = config.get("dataset")
    if not isinstance(dataset, dict):
        raise ValueError("config.dataset must be an object")
    dataset["condition"] = condition
    return config


def _validate_run_id(value: str) -> str:
    if (
        not value
        or value in (".", "..")
        or re.search(r'[<>:"/\\|?*]', value)
        or value.endswith((".", " "))
    ):
        raise ValueError(
            "folder name must be a single valid name without path separators "
            "or Windows-invalid characters"
        )
    return value


def run_all(config_path: Path, dry_run: bool = False) -> int:
    config = load_config(config_path)
    config_dir = config_path.resolve().parent
    paths = config.get("paths")
    ground_truth = config.get("ground_truth")
    if not isinstance(paths, dict) or not isinstance(ground_truth, dict):
        raise ValueError("config.paths and config.ground_truth must be objects")
    try:
        expected_trials = int(ground_truth["expected_trials"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("ground_truth.expected_trials must be an integer") from error
    if expected_trials < 1:
        raise ValueError("ground_truth.expected_trials must be at least one")

    captures_dir = _path(paths, "captures_dir", config_dir)
    datasets = discover_datasets(captures_dir, expected_trials)
    conditions = sorted(datasets)
    if not conditions:
        raise ValueError(f"no complete capture conditions found in {captures_dir}")
    default_run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_id = default_run_id
    if not dry_run:
        entered_run_id = input(
            "Enter a folder name for this experiment batch "
            "(leave blank to use a timestamp): "
        ).strip()
        if entered_run_id:
            run_id = _validate_run_id(entered_run_id)
    experiment_configs = [
        (condition, _config_for_condition(config, config_dir, condition, run_id))
        for condition in conditions
    ]

    labeling = config.get("labeling")
    detection = config.get("detection")
    detection_train = detection.get("train") if isinstance(detection, dict) else None
    spectral = (
        detection_train.get("spectral_power")
        if isinstance(detection_train, dict)
        else None
    )
    window_size = labeling.get("window_size") if isinstance(labeling, dict) else None
    bands = spectral.get("bands", []) if isinstance(spectral, dict) else []
    print(
        f"Found {len(conditions)} complete conditions "
        f"({expected_trials} trials each); using window_size={window_size} "
        f"and {len(bands)} spectral bands from {config_path}"
    )
    for condition in conditions:
        print(f"  {condition}")
    if dry_run:
        print("Dry run: no pipeline stages were run and no files were written.")
        return 0

    configured_detection_dir = _path(paths, "detection_dir", config_dir)
    detection_root = configured_detection_dir.parents[2]
    batch_dir = detection_root / "batch_runs" / run_id
    batch_dir.mkdir(parents=True, exist_ok=False)

    results: List[Dict[str, Any]] = []
    for index, (condition, experiment_config) in enumerate(
        experiment_configs, start=1
    ):
        print(f"\n[{index}/{len(conditions)}] {condition}")
        config_name = re.sub(r"[^A-Za-z0-9._-]+", "_", condition) + ".json"
        with tempfile.TemporaryDirectory(prefix="slip-experiment-") as temporary:
            temporary_config = Path(temporary) / config_name
            temporary_config.write_text(
                json.dumps(experiment_config, indent=2) + "\n",
                encoding="utf-8",
            )
            try:
                completed = subprocess.run(
                    [
                        sys.executable,
                        str(MAIN_SCRIPT),
                        "--config",
                        str(temporary_config),
                    ],
                    cwd=str(HERE),
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    check=False,
                )
                output = completed.stdout
                if completed.stderr:
                    output += "\n--- stderr ---\n" + completed.stderr
                status = "success" if completed.returncode == 0 else "failed"
                return_code = completed.returncode
            except OSError as error:
                output = f"Could not start pipeline: {error}\n"
                status = "failed"
                return_code = None

        log_path = batch_dir / f"{config_name[:-5]}.log"
        log_path.write_text(output, encoding="utf-8")
        results.append(
            {
                "condition": condition,
                "status": status,
                "return_code": return_code,
                "log": log_path.name,
            }
        )
        print(f"{status}: {log_path}")

    summary_path = batch_dir / "summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "config": str(config_path.resolve()),
                "run_id": run_id,
                "window_size": window_size,
                "spectral_bands": bands,
                "expected_trials": expected_trials,
                "results": results,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    succeeded = sum(result["status"] == "success" for result in results)
    failed = len(results) - succeeded
    print(
        f"\nBatch complete: {succeeded} succeeded, {failed} failed. "
        f"Summary: {summary_path}"
    )
    return 1 if failed else 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help=f"pipeline config (default: {DEFAULT_CONFIG})",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="list complete capture conditions without running the pipeline",
    )
    args = parser.parse_args()
    try:
        exit_code = run_all(args.config, args.dry_run)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(2, f"error: {error}\n")
    raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
