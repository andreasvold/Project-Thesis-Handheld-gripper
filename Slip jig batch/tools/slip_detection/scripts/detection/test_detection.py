#!/usr/bin/env python3
"""Evaluate trained and threshold slip detectors and plot held-out results.

Example:
    python tools/slip_detection/scripts/detection/test_detection.py \
        --prepared-data "data/Detection results/example_detection_prepared.csv" \
        --manifest "data/Detection results/example_detection_manifest.json" \
        --model "data/Detection results/example_detection_model.joblib" \
        --no-slip-threshold 0.2 --slip-threshold 0.8
"""

import argparse
import csv
import json
import math
import statistics
from pathlib import Path
from typing import Dict, Sequence, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)


HERE = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = HERE.parents[1] / "data" / "Detection results"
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


def threshold_prediction(score: float, no_slip_threshold: float, slip_threshold: float) -> int:
    if score <= no_slip_threshold:
        return 0
    if score >= slip_threshold:
        return 1
    return -1


def _metrics(y_true: Sequence[int], y_pred: Sequence[int]) -> Dict[str, object]:
    confusion = [
        [sum(actual == true_label and predicted == predicted_label
             for actual, predicted in zip(y_true, y_pred))
         for predicted_label in (0, 1, -1)]
        for true_label in (0, 1)
    ]
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision_slip": precision_score(y_true, y_pred, pos_label=1, zero_division=0),
        "recall_slip": recall_score(y_true, y_pred, pos_label=1, zero_division=0),
        "f1_slip": f1_score(y_true, y_pred, pos_label=1, zero_division=0),
        "prediction_coverage": sum(prediction in (0, 1) for prediction in y_pred) / len(y_pred),
        "confusion_matrix_true_rows_0_1_pred_columns_0_1_minus1": confusion,
    }


def _write_detection_plot(
    path: Path,
    summary: Dict[str, object],
) -> None:
    threshold_config = summary["threshold_algorithm"]
    logistic_config = summary["logistic_regression"]
    split = summary["split"]
    threshold_metrics = threshold_config["metrics_on_known_test_windows"]
    logistic_metrics = logistic_config["metrics"]
    metric_names = (
        "accuracy",
        "balanced_accuracy",
        "precision_slip",
        "recall_slip",
        "f1_slip",
        "prediction_coverage",
    )
    metric_labels = (
        "Accuracy",
        "Balanced accuracy",
        "Precision",
        "Recall",
        "F1",
        "Coverage",
    )
    methods = [
        ("Threshold", threshold_metrics),
        ("Logistic regression", logistic_metrics),
    ]
    spectral_config = summary.get("spectral_power_model")
    if spectral_config is not None:
        methods.append(
            ("Logistic regression spectral power", spectral_config["metrics"])
        )
    confusion_key = "confusion_matrix_true_rows_0_1_pred_columns_0_1_minus1"
    predicted_labels = ("No-slip", "Slip", "Ambiguous")
    true_labels = ("No-slip", "Slip")

    figure = plt.figure(figsize=(6 * len(methods) + 2, 8))
    layout = figure.add_gridspec(
        2,
        1,
        height_ratios=(1.2, 2.8),
        top=0.93,
        bottom=0.07,
        left=0.06,
        right=0.97,
        hspace=0.2,
    )
    summary_layout = layout[0].subgridspec(1, 2, width_ratios=(1.8, 1), wspace=0.12)
    labeling_axis = figure.add_subplot(summary_layout[0, 0])
    detection_axis = figure.add_subplot(summary_layout[0, 1])

    def add_summary_panel(axis, heading: str, lines: Sequence[str]) -> None:
        axis.set_facecolor("#f4f6f8")
        for spine in axis.spines.values():
            spine.set_color("#c8ced6")
        axis.set_xticks([])
        axis.set_yticks([])
        axis.text(
            0.02,
            0.95,
            heading,
            transform=axis.transAxes,
            fontsize=11,
            fontweight="bold",
            va="top",
        )
        axis.text(
            0.02,
            0.81,
            "\n".join(lines),
            transform=axis.transAxes,
            fontsize=8,
            va="top",
            linespacing=1.15,
        )

    labeling = summary["labeling_statistics"]
    gt_counts = labeling["gt_rows_inside_counts"]
    timing = summary["ground_truth_timing_statistics"]
    inside_one = summary["inside_one_gt_statistics"]
    label_methods = ", ".join(
        f"{method}={count}"
        for method, count in sorted(labeling["label_method_counts"].items())
    ) or "unavailable"
    pair_codes = {
        "no_slip": "0",
        "slip": "1",
        "unknown": "-1",
        "missing": "none",
    }
    pair_items = []
    for pair, pair_stats in sorted(inside_one["gt_label_pair_statistics"].items()):
        middle, following = pair.split("->", maxsplit=1)
        slip_share = pair_stats["mean_slip_overlap_fraction"]
        no_slip_share = pair_stats["mean_no_slip_overlap_fraction"]
        shares = (
            f"{slip_share:.0%}/{no_slip_share:.0%}"
            if slip_share is not None and no_slip_share is not None
            else "n/a"
        )
        pair_items.append(
            f"{pair_codes[middle]}->{pair_codes[following]} "
            f"n={pair_stats['window_count']} S/N={shares}"
        )
    pair_lines = [
        "; ".join(pair_items[index:index + 3])
        for index in range(0, len(pair_items), 3)
    ] or ["No inside=1 windows"]
    mean_all = timing["mean_interval_ms_all_frames"]
    mean_known = timing["mean_interval_ms_known_frames_only"]
    mean_intervals_text = (
        f"{mean_all:.2f}/{mean_known:.2f} ms"
        if mean_all is not None and mean_known is not None
        else "unavailable"
    )
    slip_share = inside_one["mean_slip_overlap_fraction"]
    no_slip_share = inside_one["mean_no_slip_overlap_fraction"]
    overlap_shares_text = (
        f"{slip_share:.1%}/{no_slip_share:.1%}"
        if slip_share is not None and no_slip_share is not None
        else "unavailable"
    )
    labeling_lines = [
        f"Input: {Path(summary['input_csv']).name}",
        (
            "Windows by in-window GT samples: "
            f"0={gt_counts['0']}, 1={gt_counts['1']}, 2={gt_counts['2']}, "
            f"3+={gt_counts['3_plus']}, unknown={gt_counts['unknown']}"
        ),
        f"Label methods: {label_methods}",
        (
            f"GT unknown frames: {timing['unknown_gt_frame_count']} retained, "
            f"{timing['unknown_gt_frames_discarded_by_labeler']} discarded; "
            f"mean GT gap all/known-only: {mean_intervals_text}*"
        ),
        (
            f"Inside=1: {inside_one['window_count']} windows; middle GT "
            f"slip/no-slip/unknown(-1)="
            f"{inside_one['middle_gt_label_counts']['slip']}/"
            f"{inside_one['middle_gt_label_counts']['no_slip']}/"
            f"{inside_one['middle_gt_label_counts']['unknown']}"
        ),
        (
            f"Next GT slip/no-slip/unknown(-1)/none="
            f"{inside_one['next_future_gt_label_counts']['slip']}/"
            f"{inside_one['next_future_gt_label_counts']['no_slip']}/"
            f"{inside_one['next_future_gt_label_counts']['unknown']}/"
            f"{inside_one['next_future_gt_label_counts']['missing']}"
        ),
        (
            f"Inside=1 final labels slip/no-slip/unknown(-1)="
            f"{inside_one['window_label_counts']['slip']}/"
            f"{inside_one['window_label_counts']['no_slip']}/"
            f"{inside_one['window_label_counts']['unknown']}"
        ),
        (
            f"Mean overlap S/N={overlap_shares_text}; label rules "
            f"slip>{inside_one['slip_overlap_threshold']:.0%}, "
            f"no-slip>{inside_one['no_slip_overlap_threshold']:.0%}"
        ),
        "GT pair counts and mean overlap shares (S/N):",
        *pair_lines,
        "*Known-only GT gap is a comparison; unknown GT rows are retained.",
    ]

    test_trials = ", ".join(str(trial) for trial in split["test_trials"])
    unknown_by_gt_count = timing["unknown_labeled_window_counts_by_gt_rows_inside"]
    unknown_other_inside_counts = sum(
        count
        for gt_count, count in unknown_by_gt_count.items()
        if gt_count not in ("0", "1")
    )
    detection_lines = [
        (
            f"Threshold detector: {threshold_config['feature']} | "
            f"no-slip <= {threshold_config['no_slip_threshold_inclusive']:g} | "
            f"slip >= {threshold_config['slip_threshold_inclusive']:g}"
        ),
        f"Split: {split['strategy']}; test size={split['test_size']:.0%}",
        f"Windows: train={summary['train_test_window_count']['train']}, "
        f"test={summary['train_test_window_count']['test']}, "
        f"total={summary['window_count']}",
        f"Test trials: {test_trials}; random state={split['random_state']}",
        (
            f"Logistic regression: known train/test="
            f"{logistic_config['training_label_count']}/"
            f"{logistic_config['test_label_count']}"
        ),
        *(
            [
                f"Spectral power logistic model: "
                f"{len(spectral_config['feature_names'])} band features; "
                f"{spectral_config['window_function']} window"
            ]
            if spectral_config is not None
            else []
        ),
        (
            f"Excluded unknown (-1): {timing['unknown_labeled_window_count']} "
            f"total; GT inside 0={unknown_by_gt_count['0']}, "
            f"1={unknown_by_gt_count['1']}, other={unknown_other_inside_counts}"
        ),
        "Unknown windows are excluded from fitting and known-label metrics.",
    ]
    add_summary_panel(labeling_axis, "LABELING", labeling_lines)
    add_summary_panel(detection_axis, "DETECTION", detection_lines)

    chart_layout = layout[1].subgridspec(
        1,
        len(methods) + 1,
        width_ratios=tuple([1] * len(methods) + [1.2]),
        wspace=0.45,
    )
    axes = [
        figure.add_subplot(chart_layout[0, index])
        for index in range(len(methods) + 1)
    ]
    for axis, (method_name, metrics) in zip(axes, methods):
        matrix = metrics[confusion_key]
        image = axis.imshow(matrix, cmap="Blues", vmin=0)
        axis.set_title(method_name, fontsize=12)
        axis.set_xlabel("Predicted label")
        axis.set_ylabel("True label")
        axis.set_xticks(range(len(predicted_labels)), predicted_labels)
        axis.set_yticks(range(len(true_labels)), true_labels)
        midpoint = max(max(row) for row in matrix) / 2
        for row_index, row in enumerate(matrix):
            for column_index, count in enumerate(row):
                color = "white" if count > midpoint else "black"
                axis.text(column_index, row_index, str(count), ha="center", va="center", color=color)
        figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)

    metric_axis = axes[-1]
    positions = list(range(len(metric_names)))
    bar_width = 0.8 / len(methods)
    offsets = [
        (index - (len(methods) - 1) / 2) * bar_width
        for index in range(len(methods))
    ]
    for offset, (method_name, metrics) in zip(offsets, methods):
        values = [metrics[name] for name in metric_names]
        bars = metric_axis.bar(
            [position + offset for position in positions],
            values,
            width=bar_width,
            label=method_name,
        )
        if (
            method_name
            in ("Logistic regression", "Logistic regression spectral power")
        ):
            balanced_accuracy_bar = bars[metric_names.index("balanced_accuracy")]
            value = balanced_accuracy_bar.get_height()
            metric_axis.annotate(
                f"{value:.0%}",
                (
                    balanced_accuracy_bar.get_x()
                    + balanced_accuracy_bar.get_width() / 2,
                    max(value - 0.05, 0.01),
                ),
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold",
                bbox={
                    "boxstyle": "round,pad=0.15",
                    "facecolor": "white",
                    "edgecolor": "none",
                    "alpha": 0.85,
                },
            )
    metric_axis.set_title(
        "Held-out test metrics",
        fontsize=11,
    )
    metric_axis.set_ylabel("Score")
    metric_axis.set_ylim(0, 1)
    metric_axis.yaxis.set_major_formatter(PercentFormatter(1.0))
    metric_axis.set_xticks(positions, metric_labels, rotation=25, ha="right")
    metric_axis.legend(loc="lower right", fontsize=8)
    figure.suptitle("Slip detection evaluation", y=0.99)
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def run_test(
    prepared_path: Path,
    manifest_path: Path,
    model_path: Path,
    output_dir: Path,
    no_slip_threshold: float,
    slip_threshold: float,
    threshold_feature: str,
    spectral_model_path: Path | None = None,
) -> Tuple[Path, Path]:
    if not prepared_path.is_file():
        raise ValueError(f"prepared dataset not found: {prepared_path}")
    if not manifest_path.is_file():
        raise ValueError(f"prepared-data manifest not found: {manifest_path}")
    if not model_path.is_file():
        raise ValueError(f"trained model not found: {model_path}")
    if spectral_model_path is not None and not spectral_model_path.is_file():
        raise ValueError(f"trained spectral-power model not found: {spectral_model_path}")
    if threshold_feature not in THRESHOLD_FEATURES:
        raise ValueError(f"threshold feature must be one of {THRESHOLD_FEATURES}")
    if not (math.isfinite(no_slip_threshold) and math.isfinite(slip_threshold)):
        raise ValueError("thresholds must be finite numbers")
    if no_slip_threshold >= slip_threshold:
        raise ValueError("no-slip threshold must be lower than slip threshold")

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid prepared-data manifest {manifest_path}: {error}") from error
    feature_names = manifest.get("feature_names")
    spectral_feature_names = manifest.get("spectral_feature_names", [])
    channels = manifest.get("channel_names")
    split = manifest.get("split")
    if (
        not isinstance(feature_names, list)
        or not feature_names
        or any(not isinstance(name, str) or not name for name in feature_names)
    ):
        raise ValueError(f"{manifest_path}: feature_names must be a non-empty list")
    if (
        not isinstance(channels, list)
        or not isinstance(split, dict)
        or not isinstance(split.get("train_trials"), list)
        or not isinstance(split.get("test_trials"), list)
        or not isinstance(manifest.get("input_csv"), str)
        or not manifest["input_csv"]
    ):
        raise ValueError(f"{manifest_path}: missing channels or split metadata")
    if not isinstance(spectral_feature_names, list) or any(
        not isinstance(name, str) or not name for name in spectral_feature_names
    ):
        raise ValueError(
            f"{manifest_path}: spectral_feature_names must be a list of names"
        )
    if spectral_model_path is not None and not spectral_feature_names:
        raise ValueError(
            f"{manifest_path}: no spectral features available for the requested model"
        )
    spectral_settings = manifest.get("spectral_power")
    if spectral_model_path is not None and (
        not isinstance(spectral_settings, dict)
        or not spectral_settings.get("enabled")
    ):
        raise ValueError(
            f"{manifest_path}: spectral-power settings are missing or disabled"
        )
    input_path = Path(manifest["input_csv"])
    training_summary_path = model_path.with_name(
        f"{input_path.stem}_detection_training.json"
    )
    logistic_feature_names = feature_names
    if training_summary_path.is_file():
        try:
            training_summary = json.loads(
                training_summary_path.read_text(encoding="utf-8")
            )
        except json.JSONDecodeError as error:
            raise ValueError(
                f"invalid training summary {training_summary_path}: {error}"
            ) from error
        selected_features = training_summary.get("feature_names")
        if (
            not isinstance(selected_features, list)
            or not selected_features
            or any(
                not isinstance(name, str) or not name
                for name in selected_features
            )
        ):
            raise ValueError(
                f"{training_summary_path}: feature_names must be a non-empty list"
            )
        if len(selected_features) != len(set(selected_features)) or not set(
            selected_features
        ).issubset(feature_names):
            raise ValueError(
                f"{training_summary_path}: features do not match the prepared manifest"
            )
        logistic_feature_names = selected_features
    train_trials = split["train_trials"]
    test_trials = set(split["test_trials"])
    rows = []
    with prepared_path.open("r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames is None or not {
            "split", "label", "trial", "window_index"
        }.issubset(reader.fieldnames):
            raise ValueError(f"{prepared_path}: invalid prepared dataset header")
        for line_number, source_row in enumerate(reader, start=2):
            try:
                label = int(source_row["label"])
                trial = int(source_row["trial"])
                window_index = int(source_row["window_index"])
                features = {
                    name: float(source_row[name]) for name in feature_names
                }
                spectral_features = {
                    name: float(source_row[name])
                    for name in spectral_feature_names
                }
                threshold_features = {
                    name: float(source_row[f"threshold_{name}"])
                    for name in THRESHOLD_FEATURES
                }
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(
                    f"{prepared_path}:{line_number}: invalid prepared row: {error}"
                ) from error
            if label not in (-1, 0, 1):
                raise ValueError(f"{prepared_path}:{line_number}: invalid label")
            if source_row["split"] not in (
                "train",
                "test",
                "excluded_unknown",
                "excluded_training_sample",
            ):
                raise ValueError(f"{prepared_path}:{line_number}: invalid split")
            if any(not math.isfinite(value) for value in features.values()):
                raise ValueError(f"{prepared_path}:{line_number}: non-finite feature")
            if any(
                not math.isfinite(value) for value in spectral_features.values()
            ):
                raise ValueError(
                    f"{prepared_path}:{line_number}: non-finite spectral feature"
                )
            rows.append(
                {
                    "trial": trial,
                    "window_index": window_index,
                    "label": label,
                    "split": source_row["split"],
                    "metadata": {
                        name: source_row.get(name, "") for name in OUTPUT_METADATA
                    },
                    "features": features,
                    "spectral_features": spectral_features,
                    "threshold_features": threshold_features,
                }
            )
    if not rows:
        raise ValueError(f"{prepared_path}: no prepared windows found")
    train_rows = [
        row
        for row in rows
        if row["split"]
        in ("train", "excluded_unknown", "excluded_training_sample")
    ]
    test_rows = [row for row in rows if row["split"] == "test"]
    known_train_rows = [
        row for row in train_rows if row["split"] == "train" and row["label"] in (0, 1)
    ]
    known_test_rows = [row for row in test_rows if row["label"] in (0, 1)]
    if not known_test_rows or {row["label"] for row in known_test_rows} != {0, 1}:
        raise ValueError("test dataset must contain known labels 0 and 1")

    model = joblib.load(model_path)
    class_index = list(model.classes_).index(1)
    train_features = [
        [row["features"][name] for name in logistic_feature_names]
        for row in known_train_rows
    ]
    logistic_training_accuracy = accuracy_score(
        [row["label"] for row in known_train_rows],
        model.predict(train_features).tolist(),
    )
    test_features = [
        [row["features"][name] for name in logistic_feature_names]
        for row in test_rows
    ]
    all_test_predictions = model.predict(test_features).tolist()
    all_test_probabilities = (
        model.predict_proba(test_features)[:, class_index].tolist()
    )
    spectral_predictions_by_key = {}
    spectral_metrics = None
    spectral_training_accuracy = None
    if spectral_model_path is not None:
        spectral_model = joblib.load(spectral_model_path)
        spectral_train_features = [
            [row["spectral_features"][name] for name in spectral_feature_names]
            for row in known_train_rows
        ]
        spectral_training_accuracy = accuracy_score(
            [row["label"] for row in known_train_rows],
            spectral_model.predict(spectral_train_features).tolist(),
        )
        spectral_test_features = [
            [row["spectral_features"][name] for name in spectral_feature_names]
            for row in test_rows
        ]
        spectral_class_index = list(spectral_model.classes_).index(1)
        spectral_predictions = spectral_model.predict(spectral_test_features).tolist()
        spectral_probabilities = (
            spectral_model.predict_proba(spectral_test_features)[
                :, spectral_class_index
            ].tolist()
        )
        spectral_predictions_by_key = {
            (row["trial"], row["window_index"]): (
                int(prediction),
                float(probability),
            )
            for row, prediction, probability in zip(
                test_rows, spectral_predictions, spectral_probabilities
            )
        }
        spectral_metrics = _metrics(
            [row["label"] for row in known_test_rows],
            [
                spectral_predictions_by_key[
                    (row["trial"], row["window_index"])
                ][0]
                for row in known_test_rows
            ],
        )
    predictions_by_key = {
        (row["trial"], row["window_index"]): (int(prediction), float(probability))
        for row, prediction, probability in zip(
            test_rows, all_test_predictions, all_test_probabilities
        )
    }
    known_test_predictions = [
        predictions_by_key[(row["trial"], row["window_index"])][0]
        for row in known_test_rows
    ]
    y_test = [row["label"] for row in known_test_rows]
    logistic_metrics = _metrics(y_test, known_test_predictions)

    comparison_labels = [row["label"] for row in known_test_rows]
    comparison_threshold_predictions = [
        threshold_prediction(
            row["threshold_features"][threshold_feature],
            no_slip_threshold,
            slip_threshold,
        )
        for row in known_test_rows
    ]
    threshold_metrics = _metrics(
        comparison_labels, comparison_threshold_predictions
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"{input_path.stem}_detection"
    predictions_path = output_dir / f"{prefix}_predictions.csv"
    metrics_path = output_dir / f"{prefix}_metrics.json"
    plot_path = output_dir / f"{prefix}_plot.png"
    metadata_names = [
        name
        for name in OUTPUT_METADATA
        if any(row["metadata"].get(name, "") != "" for row in rows)
    ]
    prediction_fields = (
        metadata_names
        + [
            "true_label",
            "threshold_score",
            "threshold_prediction",
            "logistic_prediction",
            "logistic_probability_slip",
        ]
        + feature_names
        + spectral_feature_names
        + (
            [
                "spectral_power_prediction",
                "spectral_power_probability_slip",
            ]
            if spectral_model_path is not None
            else []
        )
    )
    with predictions_path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=prediction_fields)
        writer.writeheader()
        for row in test_rows:
            logistic_prediction, logistic_probability = predictions_by_key[
                (row["trial"], row["window_index"])
            ]
            result = {
                **{name: row["metadata"].get(name, "") for name in metadata_names},
                "true_label": row["label"],
                "threshold_score": row["threshold_features"][threshold_feature],
                "threshold_prediction": threshold_prediction(
                    row["threshold_features"][threshold_feature],
                    no_slip_threshold,
                    slip_threshold,
                ),
                "logistic_prediction": logistic_prediction,
                "logistic_probability_slip": logistic_probability,
            }
            if spectral_model_path is not None:
                (
                    result["spectral_power_prediction"],
                    result["spectral_power_probability_slip"],
                ) = spectral_predictions_by_key[
                    (row["trial"], row["window_index"])
                ]
            result.update(row["features"])
            result.update(row["spectral_features"])
            writer.writerow(result)

    no_gt_inside_rows = [
        row for row in rows
        if row["metadata"].get("gt_rows_inside", "") == "0"
    ]
    no_gt_inside_method_counts = {}
    for row in no_gt_inside_rows:
        method = row["metadata"].get("label_method", "unknown")
        no_gt_inside_method_counts[method] = (
            no_gt_inside_method_counts.get(method, 0) + 1
        )
    method_counts_text = (
        ", ".join(
            f"{method}={count}"
            for method, count in sorted(no_gt_inside_method_counts.items())
        )
        if no_gt_inside_method_counts
        else "not present in labeled CSV"
    )
    no_gt_inside_labeling = (
        f"{len(no_gt_inside_rows)} windows | {method_counts_text}"
    )
    inside_counts = {
        "0": 0,
        "1": 0,
        "2": 0,
        "3_plus": 0,
        "unknown": 0,
    }
    label_method_counts = {}
    for row in rows:
        inside_text = row["metadata"].get("gt_rows_inside", "")
        try:
            inside_count = int(inside_text)
        except (TypeError, ValueError):
            inside_count = None
        if inside_count is None:
            inside_counts["unknown"] += 1
        elif inside_count == 0:
            inside_counts["0"] += 1
        elif inside_count == 1:
            inside_counts["1"] += 1
        elif inside_count == 2:
            inside_counts["2"] += 1
        else:
            inside_counts["3_plus"] += 1

        method = row["metadata"].get("label_method", "")
        if method:
            label_method_counts[method] = label_method_counts.get(method, 0) + 1

    known_inside_total = sum(
        inside_counts[key] for key in ("0", "1", "2", "3_plus")
    )
    labeling_statistics = {
        "gt_rows_inside_counts": inside_counts,
        "gt_rows_inside_known_total": known_inside_total,
        "label_method_counts": label_method_counts,
        "summary": (
            f"inside 0={inside_counts['0']}, "
            f"1={inside_counts['1']}, "
            f"2={inside_counts['2']}, "
            f"3+={inside_counts['3_plus']}, "
            f"unknown={inside_counts['unknown']}; "
            f"sum={known_inside_total + inside_counts['unknown']} "
            f"(label methods: "
            + ", ".join(
                f"{method}={count}"
                for method, count in sorted(label_method_counts.items())
            )
            + ")"
        ),
    }

    inside_one_rows = [
        row for row in rows
        if row["metadata"].get("gt_rows_inside", "") == "1"
    ]

    def gt_label_name(value: object) -> str:
        try:
            label = int(value)
        except (TypeError, ValueError):
            return "missing"
        return {1: "slip", 0: "no_slip", -1: "unknown"}.get(
            label, "missing"
        )

    def uniform_metadata_fraction(field: str) -> float | None:
        values = set()
        for row in rows:
            try:
                value = float(row["metadata"].get(field, ""))
            except (TypeError, ValueError):
                continue
            if math.isfinite(value):
                values.add(value)
        return next(iter(values)) if len(values) == 1 else None

    slip_label_threshold = uniform_metadata_fraction("slip_overlap_threshold")
    no_slip_label_threshold = uniform_metadata_fraction(
        "no_slip_overlap_threshold"
    )
    gt_frame_count = uniform_metadata_fraction("gt_frame_count")
    gt_unknown_frame_count = uniform_metadata_fraction("gt_unknown_frame_count")
    gt_unknown_frames_discarded = uniform_metadata_fraction(
        "gt_unknown_frames_discarded"
    )
    gt_interval_count_all_frames = uniform_metadata_fraction(
        "gt_interval_count_all_frames"
    )
    gt_interval_count_known_frames_only = uniform_metadata_fraction(
        "gt_interval_count_known_frames_only"
    )
    gt_mean_interval_ms_all_frames = uniform_metadata_fraction(
        "gt_mean_interval_ms_all_frames"
    )
    gt_mean_interval_ms_known_frames_only = uniform_metadata_fraction(
        "gt_mean_interval_ms_known_frames_only"
    )
    def format_stat(value: float | None, suffix: str = "") -> str:
        return f"{value:g}{suffix}" if value is not None else "unavailable"

    unknown_labeled_window_counts_by_gt_rows_inside = {
        "0": 0,
        "1": 0,
        "2": 0,
        "3_plus": 0,
        "unknown": 0,
    }
    for row in rows:
        if row["label"] != -1:
            continue
        inside_text = row["metadata"].get("gt_rows_inside", "")
        try:
            inside_count = int(inside_text)
        except (TypeError, ValueError):
            inside_count = None
        if inside_count == 0:
            key = "0"
        elif inside_count == 1:
            key = "1"
        elif inside_count == 2:
            key = "2"
        elif inside_count is not None:
            key = "3_plus"
        else:
            key = "unknown"
        unknown_labeled_window_counts_by_gt_rows_inside[key] += 1

    ground_truth_timing_statistics = {
        "gt_frame_count": gt_frame_count,
        "unknown_gt_frame_count": gt_unknown_frame_count,
        "unknown_gt_frames_discarded_by_labeler": gt_unknown_frames_discarded,
        "interval_count_all_frames": gt_interval_count_all_frames,
        "interval_count_known_frames_only": gt_interval_count_known_frames_only,
        "mean_interval_ms_all_frames": gt_mean_interval_ms_all_frames,
        "mean_interval_ms_known_frames_only": gt_mean_interval_ms_known_frames_only,
        "unknown_labeled_window_count": sum(row["label"] == -1 for row in rows),
        "unknown_labeled_window_counts_by_gt_rows_inside": (
            unknown_labeled_window_counts_by_gt_rows_inside
        ),
        "summary": (
            f"GT unknowns={format_stat(gt_unknown_frame_count)} kept; "
            f"discarded by labeler="
            f"{format_stat(gt_unknown_frames_discarded)}; "
            f"mean interval all/known-only="
            f"{format_stat(gt_mean_interval_ms_all_frames, ' ms')}/"
            f"{format_stat(gt_mean_interval_ms_known_frames_only, ' ms')} "
            f"(known-only is a what-if); "
            f"unknown windows excluded from detection training/metrics="
            f"{sum(row['label'] == -1 for row in rows)}"
        ),
    }

    label_threshold_text = (
        f"rule slip>{slip_label_threshold:.1%}, "
        f"no-slip>{no_slip_label_threshold:.1%}"
        if slip_label_threshold is not None
        and no_slip_label_threshold is not None
        else "label thresholds unavailable or inconsistent"
    )

    middle_gt_label_counts = {"slip": 0, "no_slip": 0, "unknown": 0, "missing": 0}
    next_future_gt_label_counts = {
        "slip": 0,
        "no_slip": 0,
        "unknown": 0,
        "missing": 0,
    }
    gt_label_pair_statistics = {}
    inside_one_window_label_counts = {"slip": 0, "no_slip": 0, "unknown": 0}
    slip_fractions = []
    no_slip_fractions = []
    for row in inside_one_rows:
        metadata = row["metadata"]
        middle_label = gt_label_name(metadata.get("inside_gt_label", ""))
        next_label = gt_label_name(metadata.get("next_future_gt_label", ""))
        middle_gt_label_counts[middle_label] += 1
        next_future_gt_label_counts[next_label] += 1
        pair = f"{middle_label}->{next_label}"
        pair_stats = gt_label_pair_statistics.setdefault(
            pair,
            {
                "window_count": 0,
                "window_label_counts": {"slip": 0, "no_slip": 0, "unknown": 0},
                "slip_fractions": [],
                "no_slip_fractions": [],
            },
        )
        pair_stats["window_count"] += 1
        window_label_name = {1: "slip", 0: "no_slip", -1: "unknown"}[
            row["label"]
        ]
        pair_stats["window_label_counts"][window_label_name] += 1
        inside_one_window_label_counts[window_label_name] += 1
        for field, fractions in (
            ("slip_overlap_fraction", slip_fractions),
            ("no_slip_overlap_fraction", no_slip_fractions),
        ):
            try:
                fraction = float(metadata.get(field, ""))
            except (TypeError, ValueError):
                continue
            if math.isfinite(fraction):
                fractions.append(fraction)
                pair_field = (
                    "slip_fractions"
                    if field == "slip_overlap_fraction"
                    else "no_slip_fractions"
                )
                pair_stats[pair_field].append(fraction)

    mean_slip_fraction = (
        statistics.mean(slip_fractions) if slip_fractions else None
    )
    mean_no_slip_fraction = (
        statistics.mean(no_slip_fractions) if no_slip_fractions else None
    )
    ratio_value_text = (
        f"{mean_slip_fraction:.1%}/{mean_no_slip_fraction:.1%}"
        if mean_slip_fraction is not None and mean_no_slip_fraction is not None
        else "unavailable"
    )
    for pair_stats in gt_label_pair_statistics.values():
        pair_slip_fractions = pair_stats.pop("slip_fractions")
        pair_no_slip_fractions = pair_stats.pop("no_slip_fractions")
        pair_stats["mean_slip_overlap_fraction"] = (
            statistics.mean(pair_slip_fractions) if pair_slip_fractions else None
        )
        pair_stats["mean_no_slip_overlap_fraction"] = (
            statistics.mean(pair_no_slip_fractions)
            if pair_no_slip_fractions
            else None
        )
    pair_summary = "; ".join(
        (
            f"{pair} n={stats['window_count']}, "
            f"mean S/N="
            f"{stats['mean_slip_overlap_fraction']:.1%}/"
            f"{stats['mean_no_slip_overlap_fraction']:.1%}, "
            f"out={stats['window_label_counts']}"
        )
        if stats["mean_slip_overlap_fraction"] is not None
        and stats["mean_no_slip_overlap_fraction"] is not None
        else f"{pair} n={stats['window_count']}, overlap shares unavailable"
        for pair, stats in sorted(gt_label_pair_statistics.items())
    ) or "no inside=1 windows"
    pair_abbreviations = {
        "no_slip": "0",
        "slip": "1",
        "unknown": "-1",
        "missing": "none",
    }
    compact_pair_summary = "; ".join(
        (
            f"{pair_abbreviations[middle]}>{pair_abbreviations[following]} "
            f"{stats['window_count']}:"
            f"{stats['mean_slip_overlap_fraction']:.0%}/"
            f"{stats['mean_no_slip_overlap_fraction']:.0%}"
        )
        if stats["mean_slip_overlap_fraction"] is not None
        and stats["mean_no_slip_overlap_fraction"] is not None
        else (
            f"{pair_abbreviations[middle]}>{pair_abbreviations[following]} "
            f"{stats['window_count']}:n/a"
        )
        for pair, stats in sorted(gt_label_pair_statistics.items())
        for middle, following in [pair.split("->", maxsplit=1)]
    ) or "none"
    plot_summary = (
        f"Inside=1 {len(inside_one_rows)}; middle GT S/N/U/M="
        f"{middle_gt_label_counts['slip']}/{middle_gt_label_counts['no_slip']}/"
        f"{middle_gt_label_counts['unknown']}/{middle_gt_label_counts['missing']}; "
        f"next GT S/N/U/M={next_future_gt_label_counts['slip']}/"
        f"{next_future_gt_label_counts['no_slip']}/"
        f"{next_future_gt_label_counts['unknown']}/"
        f"{next_future_gt_label_counts['missing']}\n"
        f"Mean overlap shares S/N={ratio_value_text}; {label_threshold_text}; "
        f"final labels S/N/U={inside_one_window_label_counts['slip']}/"
        f"{inside_one_window_label_counts['no_slip']}/"
        f"{inside_one_window_label_counts['unknown']}\n"
        f"Pair means S/N (0=no-slip, 1=slip, -1=unknown, "
        f"none=no next GT): "
        f"{compact_pair_summary}"
    )
    inside_one_gt_statistics = {
        "window_count": len(inside_one_rows),
        "middle_gt_label_counts": middle_gt_label_counts,
        "next_future_gt_label_counts": next_future_gt_label_counts,
        "gt_label_pair_statistics": gt_label_pair_statistics,
        "window_label_counts": inside_one_window_label_counts,
        "mean_slip_overlap_fraction": mean_slip_fraction,
        "mean_no_slip_overlap_fraction": mean_no_slip_fraction,
        "slip_overlap_threshold": slip_label_threshold,
        "no_slip_overlap_threshold": no_slip_label_threshold,
        "overlap_fraction_definition": (
            "class overlap duration / total considered overlap duration; "
            "unknown intervals contribute to the denominator"
        ),
        "plot_summary": plot_summary,
        "summary": (
            f"Inside=1 ({len(inside_one_rows)}): middle GT slip/no-slip/unknown="
            f"{middle_gt_label_counts['slip']}/{middle_gt_label_counts['no_slip']}/"
            f"{middle_gt_label_counts['unknown']}; next GT slip/no-slip/unknown="
            f"{next_future_gt_label_counts['slip']}/"
            f"{next_future_gt_label_counts['no_slip']}/"
            f"{next_future_gt_label_counts['unknown']}; "
            f"\nMean overlap shares slip/no-slip={ratio_value_text}; "
            f"{label_threshold_text}; "
            f"final window labels slip/no-slip/unknown="
            f"{inside_one_window_label_counts['slip']}/"
            f"{inside_one_window_label_counts['no_slip']}/"
            f"{inside_one_window_label_counts['unknown']}; "
            f"\nMiddle->next pairs: {pair_summary}"
        ),
    }

    test_trials_set = set(sorted(test_trials))
    train_trials_set = set(train_trials)
    train_window_count = sum(row["trial"] in train_trials_set for row in rows)
    test_window_count = sum(row["trial"] in test_trials_set for row in rows)
    train_test_window_count = {
        "train": train_window_count,
        "test": test_window_count,
        "sum": train_window_count + test_window_count,
        "window_count": len(rows),
        "summary": (
            f"train={train_window_count}, test={test_window_count}, "
            f"sum={train_window_count + test_window_count} "
            f"(total={len(rows)})"
        ),
    }
    summary = {
        "input_csv": str(input_path),
        "window_count": len(rows),
        "known_label_count": sum(row["label"] in (0, 1) for row in rows),
        "ambiguous_label_count": sum(row["label"] == -1 for row in rows),
        "no_gt_inside_window_count": len(no_gt_inside_rows),
        "no_gt_inside_method_counts": no_gt_inside_method_counts,
        "no_gt_inside_labeling": no_gt_inside_labeling,
        "labeling_statistics": labeling_statistics,
        "inside_one_gt_statistics": inside_one_gt_statistics,
        "ground_truth_timing_statistics": ground_truth_timing_statistics,
        "train_test_window_count": train_test_window_count,
        "channel_names": list(channels),
        "features_per_channel": list(CHANNEL_FEATURES),
        "threshold_algorithm": {
            "feature": threshold_feature,
            "feature_aggregation": "mean across sensor channels",
            "no_slip_threshold_inclusive": no_slip_threshold,
            "slip_threshold_inclusive": slip_threshold,
            "between_thresholds_prediction": -1,
            "metrics_on_known_test_windows": threshold_metrics,
        },
        "logistic_regression": {
            "features": logistic_feature_names,
            "standardized": True,
            "regularization": "L2 (scikit-learn default)",
            "training_label_count": len(known_train_rows),
            "test_label_count": len(known_test_rows),
            "ambiguous_rows_excluded_from_fit_and_metrics": True,
            "training_accuracy": logistic_training_accuracy,
            "metrics": logistic_metrics,
        },
        "split": split,
        "predictions_csv": predictions_path.name,
        "plot_png": plot_path.name,
    }
    if spectral_model_path is not None:
        summary["spectral_power_model"] = {
            "algorithm": "standardized logistic regression on spectral band power",
            "feature_names": spectral_feature_names,
            "window_function": spectral_settings.get("window_function"),
            "sample_rate_hz": spectral_settings.get("sample_rate_hz"),
            "bands": spectral_settings.get("bands"),
            "metrics": spectral_metrics,
            "training_label_count": len(known_train_rows),
            "test_label_count": len(known_test_rows),
            "ambiguous_rows_excluded_from_fit_and_metrics": True,
            "training_accuracy": spectral_training_accuracy,
        }
    _write_detection_plot(plot_path, summary)
    metrics_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Threshold metrics: {threshold_metrics}")
    print(
        f"Logistic regression training accuracy: {logistic_training_accuracy:.3f}; "
        f"held-out test metrics: {logistic_metrics}"
    )
    if spectral_metrics is not None:
        print(
            f"Logistic regression spectral power training accuracy: "
            f"{spectral_training_accuracy:.3f}; "
            f"held-out test metrics: {spectral_metrics}"
        )
    print(f"Wrote {predictions_path}, {metrics_path}, and {plot_path}")
    return predictions_path, metrics_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-data", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--spectral-model", type=Path)
    parser.add_argument(
        "--no-slip-threshold",
        type=float,
        required=True,
        help="threshold feature at or below which windows are no-slip",
    )
    parser.add_argument(
        "--slip-threshold",
        type=float,
        required=True,
        help="threshold feature at or above which windows are slip",
    )
    parser.add_argument(
        "--threshold-feature",
        choices=THRESHOLD_FEATURES,
        default="ac_rms",
        help="aggregate statistic used by the threshold detector (default: ac_rms)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"directory for predictions and metrics (default: {DEFAULT_OUTPUT_DIR})",
    )
    args = parser.parse_args()
    try:
        run_test(
            args.prepared_data,
            args.manifest,
            args.model,
            args.output_dir,
            args.no_slip_threshold,
            args.slip_threshold,
            args.threshold_feature,
            args.spectral_model,
        )
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    main()
