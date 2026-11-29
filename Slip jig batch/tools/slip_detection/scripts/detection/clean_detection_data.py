#!/usr/bin/env python3
"""Extract window features, split by trial, and exclude unknowns from training."""

import argparse
import csv
import json
import math
import re
import statistics
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from sklearn.model_selection import GroupShuffleSplit


HERE = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = HERE.parents[1] / "data" / "Detection results"
SAMPLE_COLUMN = re.compile(r"^(?P<channel>.+)_sample_(?P<index>\d+)$")
TIMESTAMP_COLUMN = re.compile(r"^timestamp_ms_sample_(?P<index>\d+)$")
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
DEFAULT_SPECTRAL_POWER_CONFIG = {
    "enabled": True,
    "sample_rate_hz": 2000.0,
    "window_function": "hann",
    "remove_mean": True,
    "log_transform": True,
    "power_floor": 1e-20,
    "bands": [
        {"name": "0_200Hz", "low_hz": 0.0, "high_hz": 200.0},
        {"name": "200_400Hz", "low_hz": 200.0, "high_hz": 400.0},
        {"name": "400_600Hz", "low_hz": 400.0, "high_hz": 600.0},
        {"name": "600_800Hz", "low_hz": 600.0, "high_hz": 800.0},
        {"name": "800_1000Hz", "low_hz": 800.0, "high_hz": 1000.0},
    ],
    "logistic_regression": {
        "C": 1.0,
        "max_iter": 5000,
    },
}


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


def validate_spectral_power_config(config: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(config, dict):
        raise ValueError("spectral_power settings must be an object")
    classifier_config = config.get("logistic_regression", {})
    if not isinstance(classifier_config, dict):
        raise ValueError("spectral_power.logistic_regression must be an object")
    settings = {
        **DEFAULT_SPECTRAL_POWER_CONFIG,
        **config,
        "logistic_regression": {
            **DEFAULT_SPECTRAL_POWER_CONFIG["logistic_regression"],
            **classifier_config,
        },
    }
    if not isinstance(settings["enabled"], bool):
        raise ValueError("spectral_power.enabled must be a boolean")
    if not settings["enabled"]:
        return settings

    sample_rate = settings["sample_rate_hz"]
    if sample_rate is not None:
        try:
            sample_rate = float(sample_rate)
        except (TypeError, ValueError) as error:
            raise ValueError("spectral_power.sample_rate_hz must be a positive number or null") from error
        if not math.isfinite(sample_rate) or sample_rate <= 0:
            raise ValueError("spectral_power.sample_rate_hz must be a positive number or null")
        settings["sample_rate_hz"] = sample_rate

    if settings["window_function"] not in ("hann", "rectangular"):
        raise ValueError(
            "spectral_power.window_function must be 'hann' or 'rectangular'"
        )
    if not isinstance(settings["remove_mean"], bool):
        raise ValueError("spectral_power.remove_mean must be a boolean")
    if not isinstance(settings["log_transform"], bool):
        raise ValueError("spectral_power.log_transform must be a boolean")
    try:
        power_floor = float(settings["power_floor"])
    except (TypeError, ValueError) as error:
        raise ValueError("spectral_power.power_floor must be a positive number") from error
    if not math.isfinite(power_floor) or power_floor <= 0:
        raise ValueError("spectral_power.power_floor must be a positive number")
    settings["power_floor"] = power_floor

    bands = settings["bands"]
    if not isinstance(bands, list) or not bands:
        raise ValueError("spectral_power.bands must be a non-empty list")
    band_names = set()
    normalized_bands = []
    for band in bands:
        if not isinstance(band, dict):
            raise ValueError("each spectral_power.bands entry must be an object")
        name = band.get("name")
        if not isinstance(name, str) or not name.strip() or name in band_names:
            raise ValueError("spectral power band names must be non-empty and unique")
        try:
            low_hz = float(band["low_hz"])
            high_hz = float(band["high_hz"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(
                f"spectral power band {name!r} needs numeric low_hz and high_hz"
            ) from error
        if (
            not math.isfinite(low_hz)
            or not math.isfinite(high_hz)
            or low_hz < 0
            or high_hz <= low_hz
        ):
            raise ValueError(
                f"spectral power band {name!r} needs finite bounds with "
                "0 <= low_hz < high_hz"
            )
        if sample_rate is not None and high_hz > sample_rate / 2:
            raise ValueError(
                f"spectral power band {name!r} exceeds the Nyquist frequency "
                f"({sample_rate / 2:g} Hz)"
            )
        band_names.add(name)
        normalized_bands.append(
            {"name": name, "low_hz": low_hz, "high_hz": high_hz}
        )
    settings["bands"] = normalized_bands

    classifier = settings["logistic_regression"]
    try:
        classifier_c = float(classifier["C"])
        max_iter = int(classifier["max_iter"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(
            "spectral_power.logistic_regression needs numeric C and max_iter"
        ) from error
    if not math.isfinite(classifier_c) or classifier_c <= 0 or max_iter < 1:
        raise ValueError(
            "spectral_power.logistic_regression C and max_iter must be positive"
        )
    classifier["C"] = classifier_c
    classifier["max_iter"] = max_iter
    return settings


def _spectral_features_for_row(
    row: Dict[str, str],
    channels: Dict[str, List[Tuple[int, str]]],
    timestamp_columns: Sequence[Tuple[int, str]],
    config: Dict[str, Any],
) -> Dict[str, float]:
    sample_rate_hz = config["sample_rate_hz"]
    if sample_rate_hz is None:
        try:
            timestamps = [
                float(row[column]) for _, column in timestamp_columns
            ]
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("spectral power needs valid window timestamps") from error
        intervals = [
            current - previous
            for previous, current in zip(timestamps, timestamps[1:])
        ]
        if not intervals or any(interval <= 0 for interval in intervals):
            raise ValueError("spectral power needs increasing window timestamps")
        sample_rate_hz = 1000.0 / statistics.median(intervals)

    if not math.isfinite(sample_rate_hz) or sample_rate_hz <= 0:
        raise ValueError("spectral power sampling rate must be positive")
    nyquist_hz = sample_rate_hz / 2
    sample_count = len(next(iter(channels.values())))
    if sample_count < 3 and config["window_function"] == "hann":
        raise ValueError("Hann spectral windows need at least three samples")

    if config["window_function"] == "hann":
        window = np.hanning(sample_count)
    else:
        window = np.ones(sample_count)
    window_energy = float(np.sum(window * window))
    if window_energy <= 0:
        raise ValueError("spectral window has zero energy")

    frequency_bins = np.fft.rfftfreq(sample_count, d=1.0 / sample_rate_hz)
    frequency_resolution_hz = sample_rate_hz / sample_count
    features = {}
    for channel, indexed_columns in channels.items():
        try:
            values = np.asarray(
                [float(row[column]) for _, column in indexed_columns],
                dtype=float,
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"{channel}: spectral samples must be numeric") from error
        if values.size != sample_count or not np.isfinite(values).all():
            raise ValueError(f"{channel}: spectral samples must be finite")
        if config["remove_mean"]:
            values = values - float(np.mean(values))
        spectrum = np.fft.rfft(values * window)
        power_spectrum = np.abs(spectrum) ** 2 / (
            sample_rate_hz * window_energy
        )
        if sample_count % 2 == 0:
            power_spectrum[1:-1] *= 2
        else:
            power_spectrum[1:] *= 2

        for band in config["bands"]:
            low_hz = band["low_hz"]
            high_hz = band["high_hz"]
            if high_hz > nyquist_hz:
                raise ValueError(
                    f"spectral power band {band['name']!r} exceeds the "
                    f"window Nyquist frequency ({nyquist_hz:g} Hz)"
                )
            includes_nyquist = math.isclose(high_hz, nyquist_hz)
            in_band = (frequency_bins >= low_hz) & (
                frequency_bins <= high_hz
                if includes_nyquist
                else frequency_bins < high_hz
            )
            if not np.any(in_band):
                raise ValueError(
                    f"spectral power band {band['name']!r} contains no FFT bins; "
                    "widen the band or increase the window size"
                )
            band_power = float(
                np.sum(power_spectrum[in_band]) * frequency_resolution_hz
            )
            if config["log_transform"]:
                band_power = math.log10(max(band_power, config["power_floor"]))
            features[
                f"{channel}__spectral_power__{band['name']}"
            ] = band_power
    return features


def _read_windows(
    path: Path,
    spectral_power_config: Dict[str, Any] | None = None,
):
    with path.open("r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames is None:
            raise ValueError(f"{path}: missing CSV header")
        required = {"trial", "window_index", "label"}
        if not required.issubset(reader.fieldnames):
            raise ValueError(f"{path}: requires trial, window_index and label columns")
        channels = _channel_columns(reader.fieldnames)
        timestamp_columns = sorted(
            (
                int(match.group("index")),
                field,
            )
            for field in reader.fieldnames
            if (match := TIMESTAMP_COLUMN.match(field))
        )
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
            spectral_features = (
                _spectral_features_for_row(
                    row,
                    channels,
                    timestamp_columns,
                    spectral_power_config,
                )
                if spectral_power_config is not None
                else {}
            )
            rows.append(
                {
                    "trial": trial,
                    "window_index": window_index,
                    "label": label,
                    "metadata": {name: row.get(name, "") for name in metadata_names},
                    "features": features,
                    "spectral_features": spectral_features,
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
    spectral_power_config: Dict[str, Any] | None = None,
) -> Tuple[Path, Path]:
    if not input_path.is_file():
        raise ValueError(f"input CSV not found: {input_path}")
    if not math.isfinite(test_size) or not 0 < test_size < 1:
        raise ValueError("test size must be between 0 and 1")

    spectral_settings = (
        validate_spectral_power_config(spectral_power_config)
        if spectral_power_config is not None
        else None
    )
    if spectral_settings is not None and not spectral_settings["enabled"]:
        spectral_settings = None
    rows, channels, metadata_names = _read_windows(
        input_path,
        spectral_settings,
    )
    feature_names = sorted(rows[0]["features"])
    spectral_feature_names = sorted(rows[0]["spectral_features"])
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
        + spectral_feature_names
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
                **row["spectral_features"],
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
        "spectral_feature_names": spectral_feature_names,
        "spectral_power": (
            spectral_settings
            if spectral_settings is not None
            else {"enabled": False}
        ),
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
