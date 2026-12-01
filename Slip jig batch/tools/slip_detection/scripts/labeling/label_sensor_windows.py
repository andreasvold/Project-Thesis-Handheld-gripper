#!/usr/bin/env python3
"""Create fixed-size sensor windows labeled from a camera GT CSV.

Example:
    python tools/slip_detection/scripts/labeling/label_sensor_windows.py \
        --gt-csv "tools/slip_detection/data/GT dry/example.csv" \
        --sensor piezodisk --window-size 20
"""

import argparse
import csv
import math
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple


HERE = Path(__file__).resolve().parent
BASE_DIR = HERE.parent
DEFAULT_CAPTURE_DIR = HERE.parents[2] / "captures" / "dry"
DEFAULT_OUTPUT_DIR = HERE.parents[1] / "data" / "Labeled dry"


@dataclass(frozen=True)
class SensorSample:
    time_ms: float
    values: Tuple[float, ...]


@dataclass(frozen=True)
class GroundTruthFrame:
    time_ms: float
    label: int
    dx: Optional[float] = None
    threshold_dx_per_ms: Optional[float] = None


@dataclass(frozen=True)
class LabelDecision:
    label: int
    inside_count: int
    overlap_ms: Optional[float]
    slip_fraction: Optional[float]
    no_slip_fraction: Optional[float]
    method: str
    inside_gt_label: Optional[int] = None
    next_future_gt_label: Optional[int] = None


def parse_label(value: str) -> int:
    normalized = value.strip().lower()
    labels = {
        "slip": 1,
        "1": 1,
        "no_slip": 0,
        "no-slip": 0,
        "0": 0,
        "unknown": -1,
        "-1": -1,
    }
    if normalized not in labels:
        raise ValueError(f"unsupported GT label {value!r}")
    return labels[normalized]


def read_ground_truth(path: Path) -> Dict[int, List[GroundTruthFrame]]:
    trials: Dict[int, List[Tuple[int, GroundTruthFrame]]] = {}
    with path.open("r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        required = {"trial", "frame_index", "time_ms", "label"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(
                f"{path}: expected CSV columns {', '.join(sorted(required))}"
            )
        for line_number, row in enumerate(reader, start=2):
            try:
                trial_number = int(row["trial"])
                frame_index = int(row["frame_index"])
                time_ms = float(row["time_ms"])
                label = parse_label(row["label"])
                dx = (
                    float(row["dx"])
                    if row.get("dx") not in (None, "")
                    else None
                )
                threshold = (
                    float(row["threshold_dx_per_ms"])
                    if row.get("threshold_dx_per_ms") not in (None, "")
                    else None
                )
            except (TypeError, ValueError) as error:
                raise ValueError(f"{path}:{line_number}: invalid GT row: {error}") from error
            if not math.isfinite(time_ms):
                raise ValueError(f"{path}:{line_number}: non-finite GT timestamp")
            trials.setdefault(trial_number, []).append(
                (frame_index, GroundTruthFrame(time_ms, label, dx, threshold))
            )

    if not trials:
        raise ValueError(f"{path}: no GT rows found")

    result = {}
    for trial_number, indexed_frames in trials.items():
        indices = [index for index, _ in indexed_frames]
        if len(indices) != len(set(indices)):
            raise ValueError(f"{path}: duplicate frame_index in trial {trial_number}")
        ordered = [frame for _, frame in sorted(indexed_frames, key=lambda item: item[0])]
        result[trial_number] = ordered
    return result


def _ground_truth_timing_statistics(
    trials: Dict[int, List[GroundTruthFrame]],
) -> Dict[str, object]:
    all_intervals = [
        current.time_ms - previous.time_ms
        for frames in trials.values()
        for previous, current in zip(frames, frames[1:])
    ]
    known_intervals = [
        current.time_ms - previous.time_ms
        for frames in trials.values()
        for previous, current in zip(
            [frame for frame in frames if frame.label != -1],
            [frame for frame in frames if frame.label != -1][1:],
        )
    ]
    return {
        "gt_frame_count": sum(len(frames) for frames in trials.values()),
        "gt_unknown_frame_count": sum(
            frame.label == -1
            for frames in trials.values()
            for frame in frames
        ),
        "gt_unknown_frames_discarded": 0,
        "gt_interval_count_all_frames": len(all_intervals),
        "gt_interval_count_known_frames_only": len(known_intervals),
        "gt_mean_interval_ms_all_frames": (
            statistics.mean(all_intervals) if all_intervals else None
        ),
        "gt_mean_interval_ms_known_frames_only": (
            statistics.mean(known_intervals) if known_intervals else None
        ),
    }


def _detect_sensor_name(path: Path) -> str:
    sensor_names = []
    with path.open("r", encoding="utf-8") as capture:
        for raw_line in capture:
            line = raw_line.strip()
            if line.startswith("#SENSOR "):
                sensor_name = line.split(maxsplit=2)[1]
                if sensor_name.lower() != "aruco":
                    sensor_names.append(sensor_name)
    unique_sensor_names = list(dict.fromkeys(sensor_names))
    if not unique_sensor_names:
        raise ValueError(f"{path}: no sensor block found")
    if len(unique_sensor_names) != 1:
        raise ValueError(
            f"{path}: multiple sensor blocks found "
            f"({', '.join(unique_sensor_names)}); specify --sensor"
        )
    return unique_sensor_names[0]


def read_sensor_block(
    path: Path,
    sensor_name: str | None = None,
) -> Tuple[List[str], List[SensorSample]]:
    """Read one sensor block; timestamps are normalized to milliseconds."""
    if sensor_name is None:
        sensor_name = _detect_sensor_name(path)
    found = False
    in_sensor = False
    columns = None
    time_column = None
    channel_names = []
    samples = []

    with path.open("r", encoding="utf-8") as capture:
        for line_number, raw_line in enumerate(capture, start=1):
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("#SENSOR "):
                current_name = line.split(maxsplit=2)[1]
                in_sensor = current_name == sensor_name
                if in_sensor:
                    if found:
                        raise ValueError(
                            f"{path}:{line_number}: duplicate {sensor_name!r} sensor block"
                        )
                    found = True
                    columns = None
                continue
            if not in_sensor:
                continue
            if line == "#END" or line.startswith("#END "):
                in_sensor = False
                continue
            if line.startswith("#"):
                continue

            if columns is None:
                columns = [column.strip() for column in line.split(",")]
                if "t_us" in columns:
                    time_column = "t_us"
                elif "t_ms" in columns:
                    time_column = "t_ms"
                else:
                    raise ValueError(
                        f"{path}:{line_number}: {sensor_name} needs a t_us or t_ms column"
                    )
                channel_names = [column for column in columns if column != time_column]
                if not channel_names or len(channel_names) != len(set(channel_names)):
                    raise ValueError(
                        f"{path}:{line_number}: missing or duplicate sensor channels"
                    )
                continue

            values = [value.strip() for value in line.split(",")]
            if len(values) != len(columns):
                raise ValueError(f"{path}:{line_number}: malformed sensor row")
            try:
                row = dict(zip(columns, (float(value) for value in values)))
            except ValueError as error:
                raise ValueError(
                    f"{path}:{line_number}: non-numeric sensor row"
                ) from error
            timestamp = row[time_column]
            if any(not math.isfinite(value) for value in row.values()):
                raise ValueError(f"{path}:{line_number}: non-finite sensor value")
            time_ms = timestamp / 1000.0 if time_column == "t_us" else timestamp
            samples.append(
                SensorSample(time_ms, tuple(row[channel] for channel in channel_names))
            )

    if not found or not samples:
        raise ValueError(f"{path}: sensor block {sensor_name!r} not found or empty")
    if any(current.time_ms < previous.time_ms
           for previous, current in zip(samples, samples[1:])):
        raise ValueError(f"{path}: {sensor_name} timestamps go backwards")
    return channel_names, samples


def _overlap_ms(
    index: int, frames: Sequence[GroundTruthFrame], window_start_ms: float,
    window_end_ms: float,
) -> float:
    """GT frame i labels the interval from frame i-1 up to frame i."""
    if index == 0:
        return 0.0
    interval_start = frames[index - 1].time_ms
    interval_end = frames[index].time_ms
    return max(
        0.0,
        min(interval_end, window_end_ms) - max(interval_start, window_start_ms),
    )


def _weighted_decision(
    frames: Sequence[GroundTruthFrame],
    selected_indices: Sequence[int],
    window_start_ms: float,
    window_end_ms: float,
    slip_threshold: float,
    no_slip_threshold: float,
    inside_count: int,
    method: str,
) -> LabelDecision:
    overlap_by_label = {1: 0.0, 0: 0.0, -1: 0.0}
    for index in selected_indices:
        duration = _overlap_ms(index, frames, window_start_ms, window_end_ms)
        overlap_by_label[frames[index].label] += duration

    total_overlap = sum(overlap_by_label.values())
    if total_overlap <= 0:
        return LabelDecision(-1, inside_count, 0.0, None, None, method)

    slip_fraction = overlap_by_label[1] / total_overlap
    no_slip_fraction = overlap_by_label[0] / total_overlap
    slip_passes = slip_fraction > slip_threshold
    no_slip_passes = no_slip_fraction > no_slip_threshold
    if slip_passes == no_slip_passes:
        label = -1
    else:
        label = 1 if slip_passes else 0
    return LabelDecision(
        label,
        inside_count,
        total_overlap,
        slip_fraction,
        no_slip_fraction,
        method,
    )


def _window_intersects_pair(
    window_start_ms: float,
    window_end_ms: float,
    pair_start_ms: float,
    pair_end_ms: float,
) -> bool:
    return max(window_start_ms, pair_start_ms) <= min(window_end_ms, pair_end_ms)


def _unknown_pair_reason(
    previous: GroundTruthFrame,
    current: GroundTruthFrame,
    spike_multiplier: float,
) -> Optional[str]:
    dt_ms = current.time_ms - previous.time_ms
    if dt_ms <= 0:
        return "negative_or_zero_gt_time_delta"
    if previous.dx is not None and current.dx is not None:
        position_change = current.dx - previous.dx
        if position_change < 0:
            return "negative_gt_position_change"
        threshold = current.threshold_dx_per_ms
        if threshold is not None and math.isfinite(threshold):
            speed = position_change / dt_ms
            if speed > threshold * spike_multiplier:
                return "positive_gt_spike"
    return None


def _unknown_transition_in_window(
    frames: Sequence[GroundTruthFrame],
    window_start_ms: float,
    window_end_ms: float,
    spike_multiplier: float,
) -> Optional[str]:
    for previous, current in zip(frames, frames[1:]):
        reason = _unknown_pair_reason(previous, current, spike_multiplier)
        if reason is not None and _window_intersects_pair(
            window_start_ms,
            window_end_ms,
            previous.time_ms,
            current.time_ms,
        ):
            return reason
    return None


def label_window(
    window_start_ms: float,
    window_end_ms: float,
    frames: Sequence[GroundTruthFrame],
    slip_threshold: float = 0.5,
    no_slip_threshold: float = 0.98,
    no_gt_inside_method: str = "latest_previous_gt",
    spike_multiplier: float = 100.0,
) -> LabelDecision:
    """Apply the configured zero/one/two/many-GT-row labeling rules."""
    if window_end_ms < window_start_ms:
        raise ValueError("sensor window end time precedes its start time")
    if spike_multiplier <= 0 or not math.isfinite(spike_multiplier):
        raise ValueError("spike_multiplier must be a finite positive number")
    if no_gt_inside_method not in ("latest_previous_gt", "next_future_gt"):
        raise ValueError(
            "no_gt_inside_method must be one of: "
            "latest_previous_gt, next_future_gt"
        )

    inside = [
        index for index, frame in enumerate(frames)
        if window_start_ms <= frame.time_ms <= window_end_ms
    ]

    initial_time = frames[0].time_ms if frames else None
    initial_frames = []
    if initial_time is not None:
        for frame in frames:
            if frame.time_ms != initial_time:
                break
            initial_frames.append(frame)
    if (
        len(initial_frames) > 1
        and all(frame.label == -1 for frame in initial_frames)
        and window_start_ms <= initial_time <= window_end_ms
    ):
        return LabelDecision(
            -1, len(inside), 0.0, None, None, "initial_aruco_timestamp_unknown"
        )

    unknown_reason = _unknown_transition_in_window(
        frames,
        window_start_ms,
        window_end_ms,
        spike_multiplier,
    )
    if unknown_reason is not None:
        return LabelDecision(
            -1,
            len(inside),
            0.0,
            None,
            None,
            unknown_reason,
        )

    if not inside:
        if no_gt_inside_method == "next_future_gt":
            following = [
                (index, frame)
                for index, frame in enumerate(frames)
                if frame.time_ms > window_end_ms
            ]
            if not following:
                return LabelDecision(-1, 0, None, None, None, "no_future_gt")
            label = min(following, key=lambda item: (item[1].time_ms, item[0]))[1].label
            return LabelDecision(label, 0, None, None, None, "next_future_gt")
        preceding = [
            (index, frame)
            for index, frame in enumerate(frames)
            if frame.time_ms < window_start_ms
        ]
        if not preceding:
            return LabelDecision(-1, 0, None, None, None, "no_previous_gt")
        label = max(preceding, key=lambda item: (item[1].time_ms, item[0]))[1].label
        return LabelDecision(label, 0, None, None, None, "latest_previous_gt")

    if len(inside) == 1:
        index = inside[0]
        neighbors = range(max(0, index - 1), min(len(frames), index + 2))
        decision = _weighted_decision(
            frames,
            list(neighbors),
            window_start_ms,
            window_end_ms,
            slip_threshold,
            no_slip_threshold,
            1,
            "one_gt_weighted_with_neighbors",
        )
        return LabelDecision(
            decision.label,
            decision.inside_count,
            decision.overlap_ms,
            decision.slip_fraction,
            decision.no_slip_fraction,
            decision.method,
            frames[index].label,
            frames[index + 1].label if index + 1 < len(frames) else None,
        )

    if len(inside) == 2:
        return LabelDecision(
            frames[inside[1]].label, 2, None, None, None, "two_gt_use_second"
        )

    contained_labels = [frames[index].label for index in inside]
    label = 1 if any(
        label == 1
        for label in contained_labels[1:3]
    ) else 0
    return LabelDecision(
        label,
        len(inside),
        None,
        None,
        None,
        "three_plus_gt_use_gt2_or_gt3_slip",
    )


def _validate_fraction(name: str, value: float) -> None:
    if not math.isfinite(value) or value < 0 or value > 1:
        raise ValueError(f"{name} must be a finite fraction between 0 and 1")


def generate(
    gt_csv: Path,
    capture_dir: Path,
    sensor_name: str | None,
    window_size: int,
    output_path: Path,
    slip_threshold: float,
    no_slip_threshold: float,
    no_gt_inside_method: str = "latest_previous_gt",
    spike_multiplier: float = 100.0,
) -> int:
    if window_size < 1:
        raise ValueError("window size must be at least one sensor reading")
    if no_gt_inside_method not in ("latest_previous_gt", "next_future_gt"):
        raise ValueError(
            "no_gt_inside_method must be one of: "
            "latest_previous_gt, next_future_gt"
        )
    _validate_fraction("slip threshold", slip_threshold)
    _validate_fraction("no-slip threshold", no_slip_threshold)
    if not gt_csv.is_file():
        raise ValueError(f"GT CSV not found: {gt_csv}")
    if not capture_dir.is_dir():
        raise ValueError(f"capture directory not found: {capture_dir}")
    if sensor_name is not None and not sensor_name:
        raise ValueError("sensor name must be non-empty when provided")
    if output_path.resolve() == gt_csv.resolve():
        raise ValueError("output path must not overwrite the GT CSV")

    gt_trials = read_ground_truth(gt_csv)
    gt_timing_statistics = _ground_truth_timing_statistics(gt_trials)
    condition = gt_csv.stem
    prepared = {}
    resolved_sensor_name = sensor_name
    for trial_number, frames in sorted(gt_trials.items()):
        capture_path = capture_dir / f"Mov{trial_number}_{condition}.txt"
        if not capture_path.is_file():
            raise ValueError(f"raw capture not found for trial {trial_number}: {capture_path}")
        current_sensor_name = sensor_name or _detect_sensor_name(capture_path)
        if resolved_sensor_name is None:
            resolved_sensor_name = current_sensor_name
        elif current_sensor_name != resolved_sensor_name:
            raise ValueError(
                f"sensor block differs between trials: expected "
                f"{resolved_sensor_name!r}, found {current_sensor_name!r} "
                f"in trial {trial_number}"
            )
        channel_names, samples = read_sensor_block(
            capture_path,
            current_sensor_name,
        )
        prepared[trial_number] = (frames, channel_names, samples)

    channel_names = next(iter(prepared.values()))[1]
    for trial_number, (_, channels, _) in prepared.items():
        if channels != channel_names:
            raise ValueError(
                f"sensor channel layout differs between trials (trial {trial_number})"
            )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_fields = [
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
        *gt_timing_statistics.keys(),
        "label",
        "label_method",
    ]
    channel_fields = [
        field
        for sample_index in range(window_size)
        for field in (
            [f"timestamp_ms_sample_{sample_index:04d}"]
            + [
                f"{channel}_sample_{sample_index:04d}"
                for channel in channel_names
            ]
        )
    ]
    row_count = 0
    with output_path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(
            output, fieldnames=metadata_fields + channel_fields
        )
        writer.writeheader()
        for trial_number, (frames, channels, samples) in prepared.items():
            window_index = 0
            for first_index in range(0, len(samples) - window_size + 1, window_size):
                window = samples[first_index:first_index + window_size]
                start_time_ms = window[0].time_ms
                end_time_ms = window[-1].time_ms
                decision = label_window(
                    start_time_ms,
                    end_time_ms,
                    frames,
                    slip_threshold,
                    no_slip_threshold,
                    no_gt_inside_method,
                    spike_multiplier,
                )
                row = {
                    "trial": trial_number,
                    "window_index": window_index,
                    "sensor": resolved_sensor_name,
                    "window_size": window_size,
                    "first_sensor_index": first_index,
                    "last_sensor_index": first_index + window_size - 1,
                    "start_time_ms": start_time_ms,
                    "end_time_ms": end_time_ms,
                    "gt_rows_inside": decision.inside_count,
                    "gt_overlap_ms": decision.overlap_ms,
                    "slip_overlap_fraction": decision.slip_fraction,
                    "no_slip_overlap_fraction": decision.no_slip_fraction,
                    "slip_overlap_threshold": slip_threshold,
                    "no_slip_overlap_threshold": no_slip_threshold,
                    "inside_gt_label": decision.inside_gt_label,
                    "next_future_gt_label": decision.next_future_gt_label,
                    **gt_timing_statistics,
                    "label": decision.label,
                    "label_method": decision.method,
                }
                for sample_index, sample in enumerate(window):
                    row[f"timestamp_ms_sample_{sample_index:04d}"] = sample.time_ms
                    for channel, value in zip(channels, sample.values):
                        row[f"{channel}_sample_{sample_index:04d}"] = value
                writer.writerow(row)
                row_count += 1
                window_index += 1

    print(
        f"Wrote {row_count} windows from {len(prepared)} trials to {output_path}"
    )
    return row_count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gt-csv", required=True, type=Path, help="GT CSV for one condition")
    parser.add_argument(
        "--sensor",
        help="optional sensor block override; otherwise detect it from each capture",
    )
    parser.add_argument("--window-size", required=True, type=int, help="sensor readings per window")
    parser.add_argument(
        "--slip-threshold",
        type=float,
        default=0.5,
        help="required fraction of considered overlap labeled slip (default: >0.5)",
    )
    parser.add_argument(
        "--no-slip-threshold",
        type=float,
        default=0.98,
        help="required fraction of considered overlap labeled no-slip (default: >0.98)",
    )
    parser.add_argument(
        "--no-gt-inside-method",
        choices=("latest_previous_gt", "next_future_gt"),
        default="latest_previous_gt",
        help="label rule when a sensor window has no GT timestamp inside",
    )
    parser.add_argument(
        "--spike-multiplier",
        type=float,
        default=100.0,
        help="positive spike threshold as a multiple of the GT slip threshold (default: 100)",
    )
    parser.add_argument(
        "--captures-dir",
        type=Path,
        default=DEFAULT_CAPTURE_DIR,
        help=f"raw capture directory (default: {DEFAULT_CAPTURE_DIR})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="output CSV (default: tools/slip_detection/data/Labeled dry/<condition>_<sensor>_N<size>.csv)",
    )
    args = parser.parse_args()
    output_path = args.output or (
        DEFAULT_OUTPUT_DIR
        / f"{args.gt_csv.stem}_N{args.window_size}.csv"
    )
    try:
        generate(
            args.gt_csv,
            args.captures_dir,
            args.sensor,
            args.window_size,
            output_path,
            args.slip_threshold,
            args.no_slip_threshold,
            args.no_gt_inside_method,
            args.spike_multiplier,
        )
    except (OSError, ValueError) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    main()
