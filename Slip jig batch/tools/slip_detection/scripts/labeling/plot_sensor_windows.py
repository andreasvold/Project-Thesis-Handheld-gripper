#!/usr/bin/env python3
"""Plot selected labeled sensor windows, with red lines at each window edge."""

import argparse
import csv
import math
import random
import re
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


HERE = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = HERE.parents[1] / "data" / "Window plots"
SAMPLE_COLUMN = re.compile(r"^(?P<channel>.+)_sample_(?P<index>\d+)$")
TIMESTAMP_COLUMN = re.compile(r"^timestamp_ms_sample_(?P<index>\d+)$")
LABEL_NAMES = {1: "SLIP", 0: "NO-SLIP", -1: "UNKNOWN"}
LABEL_COLORS = {1: "tab:red", 0: "tab:green", -1: "tab:gray"}
GT_LABEL_NAMES = {1: "SLIP", 0: "NO-SLIP", -1: "UNKNOWN"}
GT_LABEL_COLORS = {1: "tab:red", 0: "tab:green", -1: "tab:gray"}


def _parse_gt_label(value: str) -> int:
    normalized = value.strip().lower()
    return {
        "slip": 1,
        "1": 1,
        "no_slip": 0,
        "no-slip": 0,
        "0": 0,
        "unknown": -1,
        "-1": -1,
    }.get(normalized, -1)


def _read_ground_truth(path: Path) -> Dict[int, List[Tuple[float, int]]]:
    frames: Dict[int, List[Tuple[float, int]]] = {}
    with path.open("r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        required = {"trial", "time_ms", "label"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(
                f"{path}: expected CSV columns {', '.join(sorted(required))}"
            )
        for line_number, row in enumerate(reader, start=2):
            try:
                trial = int(row["trial"])
                time_ms = float(row["time_ms"])
            except (TypeError, ValueError, KeyError) as error:
                raise ValueError(
                    f"{path}:{line_number}: invalid GT row: {error}"
                ) from error
            if not math.isfinite(time_ms):
                raise ValueError(
                    f"{path}:{line_number}: non-finite GT timestamp"
                )
            frames.setdefault(trial, []).append(
                (time_ms, _parse_gt_label(row["label"]))
            )
    for trial_frames in frames.values():
        trial_frames.sort(key=lambda item: item[0])
    return frames


def _read_windows(path: Path) -> Tuple[List[Dict[str, object]], List[str]]:
    windows = []
    with path.open("r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        required = {"trial", "window_index", "label", "label_method"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(
                f"{path}: expected CSV columns {', '.join(sorted(required))}"
            )
        has_gt_rows_inside = "gt_rows_inside" in reader.fieldnames

        timestamp_columns = {}
        channel_columns: Dict[str, Dict[int, str]] = {}
        for field in reader.fieldnames:
            timestamp_match = TIMESTAMP_COLUMN.match(field)
            if timestamp_match:
                timestamp_columns[int(timestamp_match.group("index"))] = field
                continue
            sample_match = SAMPLE_COLUMN.match(field)
            if sample_match:
                channel_columns.setdefault(sample_match.group("channel"), {})[
                    int(sample_match.group("index"))
                ] = field

        sample_indexes = sorted(timestamp_columns)
        if not sample_indexes or sample_indexes != list(range(len(sample_indexes))):
            raise ValueError(f"{path}: timestamp sample columns must start at zero")
        if not channel_columns:
            raise ValueError(f"{path}: no flattened sensor sample columns found")
        for channel, columns in channel_columns.items():
            if sorted(columns) != sample_indexes:
                raise ValueError(f"{path}: incomplete sample columns for {channel}")

        channel_names = sorted(channel_columns)
        for line_number, row in enumerate(reader, start=2):
            try:
                trial = int(row["trial"])
                window_index = int(row["window_index"])
                label = int(row["label"])
                if label not in LABEL_NAMES:
                    raise ValueError(f"unsupported label {label}")
                gt_rows_inside = (
                    int(row["gt_rows_inside"]) if has_gt_rows_inside else None
                )
                timestamps = [
                    float(row[timestamp_columns[index]]) for index in sample_indexes
                ]
                values = {
                    channel: [
                        float(row[channel_columns[channel][index]])
                        for index in sample_indexes
                    ]
                    for channel in channel_names
                }
            except (TypeError, ValueError, KeyError) as error:
                raise ValueError(
                    f"{path}:{line_number}: invalid sensor window: {error}"
                ) from error
            if any(not math.isfinite(value) for value in timestamps):
                raise ValueError(f"{path}:{line_number}: non-finite sensor timestamp")
            if any(
                not math.isfinite(value)
                for channel_values in values.values()
                for value in channel_values
            ):
                raise ValueError(f"{path}:{line_number}: non-finite sensor value")
            if any(
                current < previous
                for previous, current in zip(timestamps, timestamps[1:])
            ):
                raise ValueError(f"{path}:{line_number}: timestamps go backwards")
            windows.append(
                {
                    "trial": trial,
                    "window_index": window_index,
                    "label": label,
                    "label_method": row["label_method"],
                    "gt_rows_inside": gt_rows_inside,
                    "timestamps": timestamps,
                    "values": values,
                }
            )

    if not windows:
        raise ValueError(f"{path}: no sensor windows found")
    keys = [(row["trial"], row["window_index"]) for row in windows]
    if len(keys) != len(set(keys)):
        raise ValueError(f"{path}: duplicate trial/window identifiers")
    return windows, channel_names


def _read_predictions(path: Path) -> Dict[Tuple[int, int], Dict[str, object]]:
    predictions = {}
    with path.open("r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        required = {
            "trial",
            "window_index",
            "split",
            "true_label",
            "logistic_prediction",
            "logistic_probability_slip",
        }
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(
                f"{path}: expected CSV columns {', '.join(sorted(required))}"
            )
        has_spectral_prediction = {
            "spectral_power_prediction",
            "spectral_power_probability_slip",
        }.issubset(reader.fieldnames)
        if (
            ("spectral_power_prediction" in reader.fieldnames)
            != ("spectral_power_probability_slip" in reader.fieldnames)
        ):
            raise ValueError(
                f"{path}: spectral-power prediction and probability columns "
                "must appear together"
            )
        for line_number, row in enumerate(reader, start=2):
            try:
                key = (int(row["trial"]), int(row["window_index"]))
                true_label = int(row["true_label"])
                logistic_prediction = int(row["logistic_prediction"])
                logistic_probability = float(row["logistic_probability_slip"])
                prediction = {
                    "true_label": true_label,
                    "logistic_prediction": logistic_prediction,
                    "logistic_probability_slip": logistic_probability,
                }
                if has_spectral_prediction:
                    prediction["spectral_power_prediction"] = int(
                        row["spectral_power_prediction"]
                    )
                    prediction["spectral_power_probability_slip"] = float(
                        row["spectral_power_probability_slip"]
                    )
            except (TypeError, ValueError, KeyError) as error:
                raise ValueError(
                    f"{path}:{line_number}: invalid prediction row: {error}"
                ) from error
            if row["split"] != "train":
                raise ValueError(
                    f"{path}:{line_number}: window plots only accept training "
                    f"predictions, got split={row['split']!r}"
                )
            if true_label not in LABEL_NAMES:
                raise ValueError(
                    f"{path}:{line_number}: unsupported true label {true_label}"
                )
            if logistic_prediction not in (0, 1):
                raise ValueError(
                    f"{path}:{line_number}: unsupported logistic prediction "
                    f"{logistic_prediction}"
                )
            probabilities = [logistic_probability]
            if has_spectral_prediction:
                spectral_prediction = prediction["spectral_power_prediction"]
                if spectral_prediction not in (0, 1):
                    raise ValueError(
                        f"{path}:{line_number}: unsupported spectral-power "
                        f"prediction {spectral_prediction}"
                    )
                probabilities.append(
                    prediction["spectral_power_probability_slip"]
                )
            if any(
                not math.isfinite(probability) or not 0 <= probability <= 1
                for probability in probabilities
            ):
                raise ValueError(
                    f"{path}:{line_number}: model probabilities must be "
                    "finite values between zero and one"
                )
            if key in predictions:
                raise ValueError(
                    f"{path}:{line_number}: duplicate prediction for "
                    f"trial={key[0]}, window_index={key[1]}"
                )
            predictions[key] = prediction
    if not predictions:
        raise ValueError(f"{path}: no model predictions found")
    return predictions


def select_windows(
    windows: Sequence[Dict[str, object]],
    mode: str,
    count: int,
    specific_windows: Sequence[Dict[str, int]],
    random_state: int,
) -> List[Dict[str, object]]:
    if mode not in ("random", "specific"):
        raise ValueError("plot mode must be 'random' or 'specific'")

    by_key = {
        (int(window["trial"]), int(window["window_index"])): window
        for window in windows
    }
    if mode == "specific":
        if not specific_windows:
            raise ValueError(
                "specific plot mode requires at least one specific_windows entry"
            )
        keys = []
        for item in specific_windows:
            try:
                key = (int(item["trial"]), int(item["window_index"]))
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(
                    "each specific window needs integer trial and window_index values"
                ) from error
            if key not in by_key:
                raise ValueError(
                    f"window trial={key[0]}, window_index={key[1]} not found"
                )
            keys.append(key)
        if len(keys) != len(set(keys)):
            raise ValueError("specific_windows contains duplicate entries")
        return [by_key[key] for key in keys]

    if count < 1:
        raise ValueError("random plot count must be at least one")
    if count > len(windows):
        raise ValueError(
            f"requested {count} random plots, but only {len(windows)} windows exist"
        )
    return random.Random(random_state).sample(list(windows), count)


def _model_decision_text(predictions: Dict[str, object] | None) -> str:
    if predictions is None:
        return ""
    decisions = [
        "Logistic regression: "
        f"{LABEL_NAMES[predictions['logistic_prediction']]} "
        f"(P(slip)={predictions['logistic_probability_slip']:.0%})"
    ]
    if "spectral_power_prediction" in predictions:
        decisions.append(
            "Spectral power: "
            f"{LABEL_NAMES[predictions['spectral_power_prediction']]} "
            f"(P(slip)="
            f"{predictions['spectral_power_probability_slip']:.0%})"
        )
    return "Model decision: " + "; ".join(decisions)


def _write_plot(
    window: Dict[str, object],
    channel_names: Sequence[str],
    output_path: Path,
    ground_truth: Dict[int, List[Tuple[float, int]]] | None = None,
) -> None:
    trial = int(window["trial"])
    window_index = int(window["window_index"])
    label = int(window["label"])
    timestamps = window["timestamps"]
    values = window["values"]
    label_name = LABEL_NAMES[label]
    color = LABEL_COLORS[label]
    gt_rows_inside = window["gt_rows_inside"]
    gt_count_text = (
        f"GT rows inside: {gt_rows_inside}"
        if gt_rows_inside is not None
        else "GT rows inside: unknown"
    )

    figure, axis = plt.subplots(figsize=(10, 4.5))
    for channel in channel_names:
        axis.plot(timestamps, values[channel], marker=".", linewidth=1, label=channel)

    start_time = timestamps[0]
    end_time = timestamps[-1]
    axis.axvline(start_time, color="red", linewidth=1.5, label="Window edge")
    if end_time != start_time:
        axis.axvline(end_time, color="red", linewidth=1.5)
        axis.axvspan(start_time, end_time, color=color, alpha=0.08)
        padding = max((end_time - start_time) * 0.08, 0.001)
        axis.set_xlim(start_time - padding, end_time + padding)
    else:
        axis.set_xlim(start_time - 0.001, end_time + 0.001)

    if ground_truth is not None:
        gt_added = set()
        for gt_time, gt_label in ground_truth.get(trial, []):
            if start_time <= gt_time <= end_time:
                gt_name = GT_LABEL_NAMES[gt_label]
                gt_key = (gt_name, gt_time)
                axis.axvline(
                    gt_time,
                    color=GT_LABEL_COLORS[gt_label],
                    linestyle="--",
                    linewidth=1.2,
                    alpha=0.9,
                    label=f"GT: {gt_name} @ {gt_time:g} ms"
                    if gt_key not in gt_added
                    else "_nolegend_",
                )
                gt_added.add(gt_key)

    title = (
        f"Trial {trial}, window {window_index} | True label: {label_name}\n"
        f"{gt_count_text} | Label method: {window['label_method']}"
    )
    model_decision = _model_decision_text(window.get("predictions"))
    if model_decision:
        title += f"\n{model_decision}"
    axis.set_title(title)
    axis.set_xlabel("Time (ms)")
    axis.set_ylabel("Sensor value")
    axis.grid(True, alpha=0.25)
    axis.legend(loc="best")
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def generate_plots(
    input_path: Path,
    output_dir: Path,
    mode: str,
    count: int,
    specific_windows: Sequence[Dict[str, int]],
    random_state: int,
    gt_csv: Path | None = None,
    predictions_path: Path | None = None,
) -> List[Path]:
    if not input_path.is_file():
        raise ValueError(f"labeled windows CSV not found: {input_path}")
    ground_truth = None
    if gt_csv is not None:
        if not gt_csv.is_file():
            raise ValueError(f"GT CSV not found: {gt_csv}")
        ground_truth = _read_ground_truth(gt_csv)
    windows, channel_names = _read_windows(input_path)
    if predictions_path is not None:
        if not predictions_path.is_file():
            raise ValueError(f"model predictions CSV not found: {predictions_path}")
        predictions_by_key = _read_predictions(predictions_path)
        windows_by_key = {
            (int(window["trial"]), int(window["window_index"])): window
            for window in windows
        }
        for key, prediction in predictions_by_key.items():
            window = windows_by_key.get(key)
            if window is None:
                raise ValueError(
                    f"{predictions_path}: prediction references missing labeled "
                    f"window trial={key[0]}, window_index={key[1]}"
                )
            if prediction["true_label"] != window["label"]:
                raise ValueError(
                    f"{predictions_path}: true label does not match labeled CSV "
                    f"for trial={key[0]}, window_index={key[1]}"
                )
            window["predictions"] = prediction
        windows = [window for window in windows if "predictions" in window]
        if not windows:
            raise ValueError(
                f"{predictions_path}: no predictions match labeled windows"
            )
    selected = select_windows(
        windows, mode, count, specific_windows, random_state
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_paths = []
    for window in selected:
        path = output_dir / (
            f"{input_path.stem}_trial_{window['trial']}"
            f"_window_{window['window_index']}.png"
        )
        _write_plot(window, channel_names, path, ground_truth)
        plot_paths.append(path)
    print(f"Wrote {len(plot_paths)} sensor-window plots to {output_dir}")
    return plot_paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="labeled windows CSV")
    parser.add_argument("--gt-csv", type=Path, help="camera ground-truth CSV")
    parser.add_argument(
        "--predictions",
        type=Path,
        help="held-out model predictions CSV to include in each plot",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--mode", choices=("random", "specific"), default="random")
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument(
        "--window",
        action="append",
        default=[],
        metavar="TRIAL:WINDOW_INDEX",
        help="specific window to plot; can be repeated (sets mode to specific)",
    )
    args = parser.parse_args()
    specific_windows = []
    try:
        for value in args.window:
            trial, window_index = value.split(":", maxsplit=1)
            specific_windows.append(
                {"trial": int(trial), "window_index": int(window_index)}
            )
        mode = "specific" if specific_windows else args.mode
        generate_plots(
            args.input,
            args.output_dir,
            mode,
            args.count,
            specific_windows,
            args.random_state,
            args.gt_csv,
            args.predictions,
        )
    except (OSError, ValueError) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    main()
