#!/usr/bin/env python3
"""Generate camera-velocity slip labels for capture trials.

Run from any directory:
    python tools/slip_detection/scripts/ground_truth/generate_ground_truth.py
    python tools/slip_detection/scripts/ground_truth/generate_ground_truth.py --sigma-multiplier 4

The default output is tools/slip_detection/data/GT dry/, with one CSV per
material/sensor condition and a dataset_summary.json manifest.
"""

import argparse
import csv
import json
import math
import re
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


HERE = Path(__file__).resolve().parent
BASE_DIR = HERE.parent
DEFAULT_CAPTURE_DIR = HERE.parents[2] / "captures" / "dry"
DEFAULT_OUTPUT_DIR = HERE.parents[1] / "data" / "GT dry"
TRIAL_NAME = re.compile(r"^Mov(?P<trial>\d+)_(?P<condition>.+)\.txt$")
CSV_FIELDS = (
    "trial",
    "frame_index",
    "time_ms",
    "latency_ms",
    "dt_ms",
    "dx",
    "velocity_dx_per_ms",
    "abs_velocity_dx_per_ms",
    "noise_mean_abs_velocity_dx_per_ms",
    "noise_std_abs_velocity_dx_per_ms",
    "threshold_dx_per_ms",
    "label",
)


@dataclass(frozen=True)
class Frame:
    time_ms: float
    dx: float
    latency_ms: Optional[float]


@dataclass(frozen=True)
class NoiseThreshold:
    mean_abs_velocity: float
    std_abs_velocity: float
    threshold: float
    valid_intervals: int


def read_aruco_frames(path: Path) -> List[Frame]:
    """Read the t_ms, dx and optional lat_ms columns from one capture."""
    frames = []
    in_aruco = False
    found_aruco = False
    columns = None

    with path.open("r", encoding="utf-8") as capture:
        for line_number, raw_line in enumerate(capture, start=1):
            line = raw_line.strip()
            if not line:
                continue

            if line.startswith("#SENSOR "):
                in_aruco = line.split(maxsplit=2)[1] == "aruco"
                if in_aruco:
                    if found_aruco:
                        raise ValueError(f"{path}:{line_number}: duplicate aruco block")
                    found_aruco = True
                    columns = None
                continue

            if not in_aruco:
                continue
            if line == "#END" or line.startswith("#END "):
                in_aruco = False
                continue
            if line.startswith("#"):
                continue

            if columns is None:
                columns = [column.strip() for column in line.split(",")]
                if "t_ms" not in columns or "dx" not in columns:
                    raise ValueError(
                        f"{path}:{line_number}: aruco block must contain t_ms and dx"
                    )
                continue

            values = [value.strip() for value in line.split(",")]
            if len(values) != len(columns):
                raise ValueError(f"{path}:{line_number}: malformed aruco row")
            try:
                row = dict(zip(columns, (float(value) for value in values)))
            except ValueError as error:
                raise ValueError(f"{path}:{line_number}: non-numeric aruco row") from error
            frames.append(
                Frame(
                    time_ms=row["t_ms"],
                    dx=row["dx"],
                    latency_ms=row.get("lat_ms"),
                )
            )

    if not found_aruco or len(frames) < 2:
        raise ValueError(f"{path}: expected an aruco block with at least two frames")
    return frames


def compute_noise_threshold(
    frames: Sequence[Frame], sigma_multiplier: float
) -> NoiseThreshold:
    """Estimate a speed threshold from consecutive static-camera frames."""
    absolute_velocities = []
    for previous, current in zip(frames, frames[1:]):
        dt_ms = current.time_ms - previous.time_ms
        if dt_ms <= 0:
            continue
        absolute_velocities.append(abs((current.dx - previous.dx) / dt_ms))

    if len(absolute_velocities) < 2:
        raise ValueError("static aruco data needs at least two positive-time intervals")

    mean_abs_velocity = statistics.mean(absolute_velocities)
    std_abs_velocity = statistics.stdev(absolute_velocities)
    return NoiseThreshold(
        mean_abs_velocity=mean_abs_velocity,
        std_abs_velocity=std_abs_velocity,
        threshold=mean_abs_velocity + sigma_multiplier * std_abs_velocity,
        valid_intervals=len(absolute_velocities),
    )


def discover_datasets(capture_dir: Path, expected_trials: int) -> Dict[str, List[Tuple[int, Path]]]:
    datasets = {}
    for path in sorted(capture_dir.glob("Mov*.txt")):
        match = TRIAL_NAME.match(path.name)
        if not match:
            print(f"Skipping unnumbered movement capture: {path.name}", file=sys.stderr)
            continue
        condition = match.group("condition")
        datasets.setdefault(condition, []).append((int(match.group("trial")), path))

    if not datasets:
        raise ValueError(f"no numbered MovN captures found in {capture_dir}")

    expected_numbers = set(range(1, expected_trials + 1))
    for condition, trials in sorted(datasets.items()):
        numbers = [trial_number for trial_number, _ in trials]
        if len(numbers) != len(set(numbers)):
            raise ValueError(f"{condition}: duplicate trial number")
        if set(numbers) != expected_numbers:
            missing = sorted(expected_numbers - set(numbers))
            unexpected = sorted(set(numbers) - expected_numbers)
            raise ValueError(
                f"{condition}: expected trials 1..{expected_trials}; "
                f"missing={missing}, unexpected={unexpected}"
            )
        trials.sort(key=lambda item: item[0])
    return datasets


def static_reference_for(condition: str, capture_dir: Path) -> Path:
    # The first condition token is the material; the rest identifies its sensor.
    _, separator, sensor_condition = condition.partition("_")
    if not separator:
        raise ValueError(f"cannot identify sensor configuration in {condition!r}")
    path = capture_dir / f"Static_{sensor_condition}.txt"
    if not path.is_file():
        raise ValueError(f"static reference file not found: {path}")
    return path


def write_trial_csv(
    output_path: Path,
    trials: Iterable[Tuple[int, Path]],
    thresholds: NoiseThreshold,
    threshold: float,
) -> int:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    row_count = 0
    with output_path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for trial_number, capture_path in trials:
            frames = read_aruco_frames(capture_path)
            for frame_index, current in enumerate(frames):
                previous = frames[frame_index - 1] if frame_index else None
                dt_ms = current.time_ms - previous.time_ms if previous else None
                velocity = None
                if dt_ms is not None and dt_ms > 0:
                    velocity = (current.dx - previous.dx) / dt_ms
                speed = abs(velocity) if velocity is not None else None
                position_change = (
                    current.dx - previous.dx if previous is not None else None
                )
                if speed is None or (
                    position_change is not None and position_change < 0
                ):
                    label = "unknown"
                else:
                    label = "slip" if speed > threshold else "no_slip"
                writer.writerow(
                    {
                        "trial": trial_number,
                        "frame_index": frame_index,
                        "time_ms": current.time_ms,
                        "latency_ms": current.latency_ms,
                        "dt_ms": dt_ms,
                        "dx": current.dx,
                        "velocity_dx_per_ms": velocity,
                        "abs_velocity_dx_per_ms": speed,
                        "noise_mean_abs_velocity_dx_per_ms": thresholds.mean_abs_velocity,
                        "noise_std_abs_velocity_dx_per_ms": thresholds.std_abs_velocity,
                        "threshold_dx_per_ms": threshold,
                        "label": label,
                    }
                )
                row_count += 1
    return row_count


def generate(
    capture_dir: Path,
    output_dir: Path,
    sigma_multiplier: float,
    expected_trials: int,
    threshold_override: Optional[float],
    condition: Optional[str] = None,
) -> None:
    if sigma_multiplier < 0 or not math.isfinite(sigma_multiplier):
        raise ValueError("sigma multiplier must be a finite non-negative number")
    if threshold_override is not None and (
        threshold_override < 0 or not math.isfinite(threshold_override)
    ):
        raise ValueError("absolute threshold must be a finite non-negative number")
    if not capture_dir.is_dir():
        raise ValueError(f"capture directory not found: {capture_dir}")

    datasets = discover_datasets(capture_dir, expected_trials)
    if condition is not None:
        if condition not in datasets:
            raise ValueError(
                f"condition {condition!r} not found in capture directory: {capture_dir}"
            )
        datasets = {condition: datasets[condition]}
    manifest = {
        "method": "signed dx velocity between consecutive camera frames; labels use its magnitude",
        "velocity_unit": "dx units per millisecond",
        "sigma_multiplier": sigma_multiplier,
        "threshold_formula": "mean(abs(static_velocity)) + sigma_multiplier * sample_std(abs(static_velocity))",
        "threshold_override_dx_per_ms": threshold_override,
        "latency_note": (
            "Camera frame latency and irregular frame timing can make consecutive intervals "
            "uneven; dividing by a very short interval amplifies position noise. The raw "
            "interval and reported latency are retained for inspection."
        ),
        "datasets": {},
    }

    # Validate all inputs and derive thresholds before writing any dataset.
    prepared = {}
    for condition, trials in datasets.items():
        static_path = static_reference_for(condition, capture_dir)
        noise_thresholds = compute_noise_threshold(
            read_aruco_frames(static_path), sigma_multiplier
        )
        for _, trial_path in trials:
            read_aruco_frames(trial_path)
        selected_threshold = (
            noise_thresholds.threshold
            if threshold_override is None
            else threshold_override
        )
        prepared[condition] = (
            trials,
            static_path,
            noise_thresholds,
            selected_threshold,
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    for condition, (trials, static_path, thresholds, threshold) in sorted(prepared.items()):
        csv_path = output_dir / f"{condition}.csv"
        row_count = write_trial_csv(csv_path, trials, thresholds, threshold)
        manifest["datasets"][condition] = {
            "csv": csv_path.name,
            "trials": [trial_number for trial_number, _ in trials],
            "frame_rows": row_count,
            "static_reference": static_path.name,
            "static_valid_intervals": thresholds.valid_intervals,
            "noise_mean_abs_velocity_dx_per_ms": thresholds.mean_abs_velocity,
            "noise_std_abs_velocity_dx_per_ms": thresholds.std_abs_velocity,
            "threshold_dx_per_ms": threshold,
            "threshold_source": (
                "absolute_override" if threshold_override is not None else "static_noise_estimate"
            ),
        }
        print(
            f"{csv_path.name}: {len(trials)} trials, {row_count} frames, "
            f"threshold={threshold:.8g} dx/ms"
        )
        if threshold == 0:
            print(
                f"warning: {condition} has a zero threshold from the static data; "
                "use --threshold-dx-per-ms if a non-zero noise floor is needed",
                file=sys.stderr,
            )

    summary_path = output_dir / "dataset_summary.json"
    summary_path.write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Wrote {summary_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--captures-dir",
        type=Path,
        default=DEFAULT_CAPTURE_DIR,
        help=f"input capture directory (default: {DEFAULT_CAPTURE_DIR})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"generated dataset directory (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--sigma-multiplier",
        type=float,
        default=3.0,
        help="number of static-noise standard deviations above its mean magnitude (default: 3)",
    )
    parser.add_argument(
        "--threshold-dx-per-ms",
        type=float,
        help="optional absolute slip-speed threshold; overrides the static-noise estimate",
    )
    parser.add_argument(
        "--expected-trials",
        type=int,
        default=10,
        help="required numbered trials per condition (default: 10)",
    )
    args = parser.parse_args()
    if args.expected_trials < 1:
        parser.error("--expected-trials must be at least 1")
    try:
        generate(
            args.captures_dir,
            args.output_dir,
            args.sigma_multiplier,
            args.expected_trials,
            args.threshold_dx_per_ms,
        )
    except (OSError, ValueError) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    main()
