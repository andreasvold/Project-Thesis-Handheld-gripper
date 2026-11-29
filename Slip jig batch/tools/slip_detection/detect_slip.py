#!/usr/bin/env python3
"""Compare an aggregate-feature threshold detector with logistic regression.

Example:
    python tools/slip_detection/detect_slip.py \
        --input "tools/slip_detection/Labeled dry/example.csv" \
        --no-slip-threshold 0.2 --slip-threshold 0.8
"""

import argparse
import csv
import json
import math
import re
import statistics
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


HERE = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = HERE / "Detection results"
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
            features, aggregate_thresholds = _features_for_row(row, channels)
            rows.append(
                {
                    "trial": trial,
                    "window_index": window_index,
                    "label": label,
                    "metadata": {name: row.get(name, "") for name in OUTPUT_METADATA},
                    "features": features,
                    "threshold_features": aggregate_thresholds,
                }
            )
    if not rows:
        raise ValueError(f"{path}: no windows found")
    return rows, channels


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
    metric_names = ("accuracy", "precision_slip", "recall_slip", "f1_slip", "prediction_coverage")
    metric_labels = ("Accuracy", "Precision", "Recall", "F1", "Coverage")
    methods = (
        ("Threshold", threshold_metrics),
        ("Logistic regression", logistic_metrics),
    )
    confusion_key = "confusion_matrix_true_rows_0_1_pred_columns_0_1_minus1"
    predicted_labels = ("No-slip", "Slip", "Ambiguous")
    true_labels = ("No-slip", "Slip")

    figure, axes = plt.subplots(1, 3, figsize=(13, 4.8))
    for axis, (method_name, metrics) in zip(axes[:2], methods):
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
        figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04, label="Windows")

    metric_axis = axes[2]
    positions = list(range(len(metric_names)))
    bar_width = 0.36
    for offset, (method_name, metrics) in zip((-bar_width / 2, bar_width / 2), methods):
        values = [metrics[name] for name in metric_names]
        metric_axis.bar(
            [position + offset for position in positions],
            values,
            width=bar_width,
            label=method_name,
        )
    metric_axis.set_title(
        "Held-out test metrics\n(blue: threshold, orange: logistic regression)",
        fontsize=11,
    )
    metric_axis.set_ylabel("Score")
    metric_axis.set_ylim(0, 1)
    metric_axis.yaxis.set_major_formatter(PercentFormatter(1.0))
    metric_axis.set_xticks(positions, metric_labels, rotation=25, ha="right")

    test_trials = ", ".join(str(trial) for trial in split["test_trials"])
    context = "\n".join(
        (
            f"Input: {Path(summary['input_csv']).name}",
            f"No-GT-inside labeling: {summary['no_gt_inside_labeling']}",
            f"Labeling statistics: {summary['labeling_statistics']['summary']}",
            f"Train/test windows: {summary['train_test_window_count']['summary']}",
            (
                f"Threshold: {threshold_config['feature']} | "
                f"no-slip <= {threshold_config['no_slip_threshold_inclusive']:g} | "
                f"slip >= {threshold_config['slip_threshold_inclusive']:g}"
            ),
            (
                f"Holdout: {split['strategy']} | test_size={split['test_size']:.0%} | "
                f"random_state={split['random_state']} | test trials: {test_trials}"
            ),
            (
                f"Logistic regression: standardized, L2, max_iter=2000 | "
                f"known train/test windows: {logistic_config['training_label_count']}/"
                f"{logistic_config['test_label_count']}"
            ),
        )
    )
    figure.suptitle("Slip detection evaluation", y=0.99)
    figure.text(0.5, 0.91, context, ha="center", va="top", fontsize=8.5, linespacing=1.35)
    figure.tight_layout(rect=(0, 0, 1, 0.75))
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def run_detection(
    input_path: Path,
    output_dir: Path,
    no_slip_threshold: float,
    slip_threshold: float,
    threshold_feature: str,
    test_size: float,
    random_state: int,
) -> Tuple[Path, Path]:
    if not input_path.is_file():
        raise ValueError(f"input CSV not found: {input_path}")
    if threshold_feature not in THRESHOLD_FEATURES:
        raise ValueError(f"threshold feature must be one of {THRESHOLD_FEATURES}")
    if not (math.isfinite(no_slip_threshold) and math.isfinite(slip_threshold)):
        raise ValueError("thresholds must be finite numbers")
    if no_slip_threshold >= slip_threshold:
        raise ValueError("no-slip threshold must be lower than slip threshold")
    if not 0 < test_size < 1:
        raise ValueError("test size must be between 0 and 1")

    rows, channels = _read_windows(input_path)
    feature_names = sorted(rows[0]["features"])
    known_indices = [index for index, row in enumerate(rows) if row["label"] in (0, 1)]
    if len(known_indices) < 4:
        raise ValueError("at least four known (0/1) windows are required")
    known_trials = [rows[index]["trial"] for index in known_indices]
    known_labels = [rows[index]["label"] for index in known_indices]
    known_features = [
        [rows[index]["features"][name] for name in feature_names]
        for index in known_indices
    ]

    unique_trials = sorted(set(known_trials))
    if len(unique_trials) < 2:
        raise ValueError("logistic regression requires at least two distinct trials")
    splitter = GroupShuffleSplit(
        n_splits=1, test_size=test_size, random_state=random_state
    )
    train_positions, test_positions = next(
        splitter.split(known_features, known_labels, groups=known_trials)
    )
    y_train = [known_labels[index] for index in train_positions]
    y_test = [known_labels[index] for index in test_positions]
    if set(y_train) != {0, 1} or set(y_test) != {0, 1}:
        raise ValueError(
            "trial-level split must contain both classes in train and test; "
            "try a different --random-state or --test-size"
        )

    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, random_state=random_state),
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(
            [known_features[index] for index in train_positions],
            y_train,
        )
    if any(issubclass(warning.category, ConvergenceWarning) for warning in caught):
        raise RuntimeError("logistic regression did not converge after 2000 iterations")

    test_features = [known_features[index] for index in test_positions]
    logistic_test_predictions = model.predict(test_features).tolist()
    class_index = list(model.classes_).index(1)
    logistic_test_probabilities = model.predict_proba(test_features)[:, class_index].tolist()
    logistic_metrics = _metrics(y_test, logistic_test_predictions)

    test_trials = {known_trials[index] for index in test_positions}
    test_rows = [row for row in rows if row["trial"] in test_trials]
    known_test_by_key = {}
    for position, prediction, probability in zip(
        test_positions, logistic_test_predictions, logistic_test_probabilities
    ):
        row = rows[known_indices[int(position)]]
        known_test_by_key[(row["trial"], row["window_index"])] = (
            row["label"],
            int(prediction),
            float(probability),
        )

    comparison_labels = []
    comparison_threshold_predictions = []
    for row in test_rows:
        if row["label"] not in (0, 1):
            continue
        comparison_labels.append(row["label"])
        comparison_threshold_predictions.append(
            threshold_prediction(
                row["threshold_features"][threshold_feature],
                no_slip_threshold,
                slip_threshold,
            )
        )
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
    )
    with predictions_path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=prediction_fields)
        writer.writeheader()
        for row in test_rows:
            logistic_result = known_test_by_key.get(
                (row["trial"], row["window_index"])
            )
            # Unknown labels are not used in training or metrics, but still get
            # predictions when their trial is held out.
            if logistic_result is None:
                all_features = [row["features"][name] for name in feature_names]
                logistic_prediction = int(model.predict([all_features])[0])
                logistic_probability = float(
                    model.predict_proba([all_features])[0][class_index]
                )
            else:
                logistic_prediction = logistic_result[1]
                logistic_probability = logistic_result[2]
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
            result.update(row["features"])
            writer.writerow(result)

    train_trials = sorted({known_trials[index] for index in train_positions})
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
            "features": feature_names,
            "standardized": True,
            "regularization": "L2 (scikit-learn default)",
            "training_label_count": len(train_positions),
            "test_label_count": len(test_positions),
            "ambiguous_rows_excluded_from_fit_and_metrics": True,
            "metrics": logistic_metrics,
        },
        "split": {
            "strategy": "GroupShuffleSplit by trial",
            "test_size": test_size,
            "random_state": random_state,
            "train_trials": train_trials,
            "test_trials": sorted(test_trials),
        },
        "predictions_csv": predictions_path.name,
        "plot_png": plot_path.name,
    }
    _write_detection_plot(plot_path, summary)
    metrics_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Threshold metrics: {threshold_metrics}")
    print(f"Logistic regression metrics: {logistic_metrics}")
    print(f"Wrote {predictions_path}, {metrics_path}, and {plot_path}")
    return predictions_path, metrics_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="labeled sensor-window CSV")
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
        "--test-size",
        type=float,
        default=0.2,
        help="fraction of trials held out for evaluation (default: 0.2)",
    )
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"directory for predictions and metrics (default: {DEFAULT_OUTPUT_DIR})",
    )
    args = parser.parse_args()
    try:
        run_detection(
            args.input,
            args.output_dir,
            args.no_slip_threshold,
            args.slip_threshold,
            args.threshold_feature,
            args.test_size,
            args.random_state,
        )
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    main()
