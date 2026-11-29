#!/usr/bin/env python3
"""Extract window features, split by trial, and exclude unknowns from training."""

import argparse
import csv
import json
import math
import re
import statistics
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from sklearn.model_selection import GroupShuffleSplit


HERE = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = HERE.parents[1] / "data" / "Detection results"
SAMPLE_COLUMN = re.compile(r"^(?P<channel>.+)_sample_(?P<index>\d+)$")
THRESHOLD_FEATURES = (
    "rms",
    "ac_rms",
    "std",
    "mean_abs_ac",
    "peak_to_peak",
    "max_abs_ac",
)
CHANNEL_FEATURES = (
    "mean",
    "rms",
    "ac_rms",
    "std",
    "mean_abs_ac",
    "peak_to_peak",
    "min",
    "max",
    "max_abs_ac",
)
OUTPUT_METADATA = (
    "trial",
    "window_index",
    "sensor",
    "window_size",
    "first_sensor_index",
    "last_sensor_index",
    "start_time_ms",
    "end_time_ms",
    "gt_rows_inside",
    "gt_overlap_ms",
    "slip_overlap_fraction",
    "no_slip_overlap_fraction",
    "slip_overlap_threshold",
    "no_slip_overlap_threshold",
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
)


def _channel_columns(fieldnames: Sequence[str]) -> Dict[str, List[Tuple[int, str]]]:
    channels: Dict[str, List[Tuple[int, str]]] = {}
    for field in fieldnames:
        match = SAMPLE_COLUMN.match(field)
        if not match or match.group("channel") == "timestamp_ms":
            continue
        channel = match.group("channel")
        channels.setdefault(channel, []).append((int(match.group("index")), field))
    if not channels:
        raise ValueError("input CSV has no flattened sensor sample columns")

    sample_indexes = None
    for channel, columns in channels.items():
        columns.sort()
        indexes = [index for index, _ in columns]
        if indexes != list(range(len(indexes))):
            raise ValueError(f"{channel}: sample columns must be numbered from zero")
        if sample_indexes is None:
            sample_indexes = indexes
        elif indexes != sample_indexes:
            raise ValueError("sensor channels have different window sizes")
    return channels


def _features_for_row(
    row: Dict[str, str],
    channels: Dict[str, List[Tuple[int, str]]],
) -> Tuple[Dict[str, float], Dict[str, float]]:
    features = {}
    threshold_values = {name: [] for name in THRESHOLD_FEATURES}
    for channel, indexed_columns in channels.items():
        try:
            values = [float(row[column]) for _, column in indexed_columns]
        except (TypeError, ValueError) as error:
            raise ValueError(f"{channel}: sensor values must be numeric") from error
        if not values or any(not math.isfinite(value) for value in values):
            raise ValueError(f"{channel}: sensor values must be finite and non-empty")

        mean = statistics.mean(values)
        centered = [value - mean for value in values]
        ac_rms = math.sqrt(statistics.mean(value * value for value in centered))
        channel_features = {
            "mean": mean,
            "rms": math.sqrt(statistics.mean(value * value for value in values)),
            "ac_rms": ac_rms,
            "std": ac_rms,
            "mean_abs_ac": statistics.mean(abs(value) for value in centered),
            "peak_to_peak": max(values) - min(values),
            "min": min(values),
            "max": max(values),
            "max_abs_ac": max(abs(value) for value in centered),
        }
        for name, value in channel_features.items():
            features[f"{channel}__{name}"] = value
        for name in THRESHOLD_FEATURES:
            threshold_values[name].append(channel_features[name])

    aggregate_thresholds = {
        name: statistics.mean(values) for name, values in threshold_values.items()
    }
    return features, aggregate_thresholds


def _read_windows(path: Path):
    with path.open("r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames is None:
            raise ValueError(f"{path}: missing CSV header")
        required = {"trial", "window_index", "label"}
        if not required.issubset(reader.fieldnames):
            raise ValueError(f"{path}: requires trial, window_index and label columns")
        channels = _channel_columns(reader.fieldnames)
        metadata_names = [name for name in OUTPUT_METADATA if name in reader.fieldnames]
        rows = []
        for line_number, row in enumerate(reader, start=2):
            try:
                trial = int(row["trial"])
                window_index = int(row["window_index"])
                label = int(row["label"])
            except (TypeError, ValueError) as error:
                raise ValueError(f"{path}:{line_number}: invalid window metadata") from error
            if label not in (-1, 0, 1):
                raise ValueError(f"{path}:{line_number}: label must be -1, 0 or 1")
            features, threshold_features = _features_for_row(row, channels)
            rows.append(
                {
                    "trial": trial,
                    "window_index": window_index,
                    "label": label,
                    "metadata": {name: row.get(name, "") for name in metadata_names},
                    "features": features,
                    "threshold_features": threshold_features,
                }
            )
    if not rows:
        raise ValueError(f"{path}: no windows found")
    return rows, channels, metadata_names


def prepare_data(
    input_path: Path,
    output_dir: Path,
    test_size: float,
    random_state: int,
) -> Tuple[Path, Path]:
    if not input_path.is_file():
        raise ValueError(f"input CSV not found: {input_path}")
    if not math.isfinite(test_size) or not 0 < test_size < 1:
        raise ValueError("test size must be between 0 and 1")

    rows, channels, metadata_names = _read_windows(input_path)
    feature_names = sorted(rows[0]["features"])
    known_rows = [row for row in rows if row["label"] in (0, 1)]
    if len(known_rows) < 4:
        raise ValueError("at least four known (0/1) windows are required")

    known_trials = [row["trial"] for row in known_rows]
    known_labels = [row["label"] for row in known_rows]
    unique_trials = sorted(set(known_trials))
    if len(unique_trials) < 2:
        raise ValueError("logistic regression requires at least two distinct trials")

    splitter = GroupShuffleSplit(
        n_splits=1, test_size=test_size, random_state=random_state
    )
    train_positions, test_positions = next(
        splitter.split(known_rows, known_labels, groups=known_trials)
    )
    train_trials = sorted({known_trials[index] for index in train_positions})
    test_trials = sorted({known_trials[index] for index in test_positions})
    train_labels = {known_labels[index] for index in train_positions}
    test_labels = {known_labels[index] for index in test_positions}
    if train_labels != {0, 1} or test_labels != {0, 1}:
        raise ValueError(
            "trial-level split must contain both classes in train and test; "
            "try a different random state or test size"
        )

    unassigned_trials = sorted(
        {row["trial"] for row in rows} - set(train_trials) - set(test_trials)
    )
    test_trials.extend(unassigned_trials)
    train_trial_set = set(train_trials)
    test_trial_set = set(test_trials)
    for row in rows:
        if row["trial"] in train_trial_set:
            row["split"] = (
                "train" if row["label"] in (0, 1) else "excluded_unknown"
            )
        elif row["trial"] in test_trial_set:
            row["split"] = "test"
        else:
            raise ValueError(f"trial {row['trial']} was not assigned to a split")

    output_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"{input_path.stem}_detection"
    prepared_path = output_dir / f"{prefix}_prepared.csv"
    manifest_path = output_dir / f"{prefix}_manifest.json"
    threshold_fields = [f"threshold_{name}" for name in THRESHOLD_FEATURES]
    output_fields = (
        ["split", "label"]
        + metadata_names
        + threshold_fields
        + feature_names
    )
    with prepared_path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=output_fields)
        writer.writeheader()
        for row in rows:
            prepared_row = {
                "split": row["split"],
                "label": row["label"],
                **row["metadata"],
                **{
                    f"threshold_{name}": value
                    for name, value in row["threshold_features"].items()
                },
                **row["features"],
            }
            writer.writerow(prepared_row)

    training_rows = [
        row for row in rows if row["split"] == "train" and row["label"] in (0, 1)
    ]
    test_rows = [row for row in rows if row["split"] == "test"]
    manifest = {
        "input_csv": str(input_path.resolve()),
        "prepared_csv": prepared_path.name,
        "feature_names": feature_names,
        "channel_names": list(channels),
        "threshold_features": list(THRESHOLD_FEATURES),
        "metadata_fields": metadata_names,
        "split": {
            "strategy": "GroupShuffleSplit by trial",
            "test_size": test_size,
            "random_state": random_state,
            "train_trials": train_trials,
            "test_trials": test_trials,
        },
        "window_counts": {
            "total": len(rows),
            "train": sum(
                row["split"] in ("train", "excluded_unknown") for row in rows
            ),
            "test": len(test_rows),
            "known_train": len(training_rows),
            "known_test": sum(row["label"] in (0, 1) for row in test_rows),
            "unknown_train_excluded": sum(
                row["split"] == "excluded_unknown" for row in rows
            ),
            "unknown_test_retained": sum(
                row["split"] == "test" and row["label"] == -1 for row in rows
            ),
        },
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Wrote prepared dataset {prepared_path} and manifest {manifest_path}")
    return prepared_path, manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="labeled windows CSV")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"prepared dataset output directory (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()
    try:
        prepare_data(args.input, args.output_dir, args.test_size, args.random_state)
    except (OSError, ValueError) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    main()
