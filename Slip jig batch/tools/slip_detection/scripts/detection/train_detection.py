#!/usr/bin/env python3
"""Fit the configured slip classifier on the cleaned training windows."""

import argparse
import csv
import json
import math
import warnings
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler


HERE = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = HERE.parents[1] / "data" / "Detection results"


def _write_training_loss_plot(
    model: Pipeline,
    features: Sequence[Sequence[float]],
    labels: Sequence[int],
    path: Path,
    title: str,
) -> Dict[str, object]:
    classifier = model.named_steps["logisticregression"]
    scaled_features = np.asarray(
        model.named_steps["standardscaler"].transform(features),
        dtype=float,
    )
    targets = np.asarray(labels, dtype=float)
    sample_weights = np.ones(len(targets), dtype=float)
    if classifier.class_weight == "balanced":
        classes, counts = np.unique(targets, return_counts=True)
        class_weights = {
            class_label: len(targets) / (len(classes) * count)
            for class_label, count in zip(classes, counts)
        }
        sample_weights = np.asarray(
            [class_weights[label] for label in targets],
            dtype=float,
        )

    weight_sum = float(sample_weights.sum())
    regularization_c = float(classifier.C)

    def objective(parameters: np.ndarray) -> Tuple[float, np.ndarray]:
        coefficients = parameters[:-1]
        intercept = parameters[-1]
        logits = scaled_features @ coefficients + intercept
        per_sample_loss = np.logaddexp(0.0, logits) - targets * logits
        loss = (
            float(np.dot(sample_weights, per_sample_loss) / weight_sum)
            + float(np.dot(coefficients, coefficients))
            / (2 * regularization_c * weight_sum)
        )
        residual = sample_weights * (expit(logits) - targets) / weight_sum
        gradient = np.concatenate(
            (
                scaled_features.T @ residual
                + coefficients / (regularization_c * weight_sum),
                [residual.sum()],
            )
        )
        return loss, gradient

    initial_parameters = np.zeros(scaled_features.shape[1] + 1, dtype=float)
    loss_history = [objective(initial_parameters)[0]]

    def record_loss(parameters: np.ndarray) -> None:
        loss_history.append(objective(parameters)[0])

    result = minimize(
        objective,
        initial_parameters,
        method="L-BFGS-B",
        jac=True,
        callback=record_loss,
        options={"maxiter": classifier.max_iter},
    )
    final_loss = objective(result.x)[0]
    if not math.isfinite(final_loss) or any(
        not math.isfinite(loss) for loss in loss_history
    ):
        raise RuntimeError(f"non-finite training loss while plotting {title}")
    if not math.isclose(loss_history[-1], final_loss):
        loss_history.append(final_loss)

    path.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(8, 5))
    axis.plot(range(len(loss_history)), loss_history)
    axis.set_title(title)
    axis.set_xlabel("L-BFGS optimizer iteration")
    axis.set_ylabel("Regularized logistic loss")
    axis.grid(True, alpha=0.3)
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)
    return {
        "loss_optimizer_iterations": int(result.nit),
        "loss_optimizer_converged": bool(result.success),
    }


def train_model(
    prepared_path: Path,
    manifest_path: Path,
    output_dir: Path,
    max_iter: int,
    random_state: int,
    feature_types: Sequence[str] | None = None,
) -> Tuple[Path, Path]:
    if not prepared_path.is_file():
        raise ValueError(f"prepared dataset not found: {prepared_path}")
    if not manifest_path.is_file():
        raise ValueError(f"prepared-data manifest not found: {manifest_path}")
    if max_iter < 1:
        raise ValueError("logistic regression max_iter must be at least one")

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid prepared-data manifest {manifest_path}: {error}") from error
    available_feature_names = manifest.get("feature_names")
    if (
        not isinstance(available_feature_names, list)
        or not available_feature_names
        or any(not isinstance(name, str) or not name for name in available_feature_names)
    ):
        raise ValueError(f"{manifest_path}: feature_names must be a non-empty list")
    if feature_types is None:
        feature_names = available_feature_names
    else:
        if not feature_types or any(
            not isinstance(feature_type, str) or not feature_type
            for feature_type in feature_types
        ):
            raise ValueError("features must be a non-empty sequence of feature names")
        if len(feature_types) != len(set(feature_types)):
            raise ValueError("features cannot contain duplicates")
        available_types = {
            name.rsplit("__", maxsplit=1)[-1]
            for name in available_feature_names
            if "__" in name
        }
        unknown_types = sorted(set(feature_types) - available_types)
        if unknown_types:
            raise ValueError(
                "unknown logistic-regression feature(s): "
                + ", ".join(unknown_types)
            )
        feature_names = [
            name
            for name in available_feature_names
            if name.rsplit("__", maxsplit=1)[-1] in feature_types
        ]
    split = manifest.get("split")
    if not isinstance(split, dict) or not isinstance(split.get("train_trials"), list):
        raise ValueError(f"{manifest_path}: missing training-trial split metadata")
    input_csv = manifest.get("input_csv")
    if not isinstance(input_csv, str) or not input_csv:
        raise ValueError(f"{manifest_path}: input_csv must be a non-empty path")

    features: List[List[float]] = []
    labels: List[int] = []
    trials = set()
    with prepared_path.open("r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames is None or not {"split", "label", "trial"}.issubset(
            reader.fieldnames
        ):
            raise ValueError(f"{prepared_path}: invalid prepared dataset header")
        missing_features = sorted(set(feature_names) - set(reader.fieldnames))
        if missing_features:
            raise ValueError(
                f"{prepared_path}: missing feature column(s): {', '.join(missing_features)}"
            )
        for line_number, row in enumerate(reader, start=2):
            if row["split"] != "train":
                continue
            try:
                label = int(row["label"])
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"{prepared_path}:{line_number}: invalid training label"
                ) from error
            if label == -1:
                raise ValueError(
                    f"{prepared_path}:{line_number}: unknown labels must be excluded "
                    "from the training dataset"
                )
            if label not in (0, 1):
                raise ValueError(
                    f"{prepared_path}:{line_number}: label must be 0 or 1"
                )
            try:
                trial = int(row["trial"])
                values = [float(row[name]) for name in feature_names]
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"{prepared_path}:{line_number}: invalid training feature"
                ) from error
            if any(not math.isfinite(value) for value in values):
                raise ValueError(
                    f"{prepared_path}:{line_number}: training features must be finite"
                )
            features.append(values)
            labels.append(label)
            trials.add(trial)

    if len(features) < 2:
        raise ValueError("at least two known training windows are required")
    if set(labels) != {0, 1}:
        raise ValueError("training dataset must contain both labels 0 and 1")
    if not set(trials).issubset(set(split["train_trials"])):
        raise ValueError("training data trials do not match the prepared-data manifest")

    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=max_iter, random_state=random_state),
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(features, labels)
    if any(issubclass(warning.category, ConvergenceWarning) for warning in caught):
        raise RuntimeError(
            f"logistic regression did not converge after {max_iter} iterations"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    input_stem = Path(input_csv).stem
    model_path = output_dir / f"{input_stem}_detection_model.joblib"
    training_path = output_dir / f"{input_stem}_detection_training.json"
    loss_plot_path = (
        output_dir
        / "training_loss_plots"
        / f"{input_stem}_logistic_regression_training_loss.png"
    )
    loss_plot_info = _write_training_loss_plot(
        model,
        features,
        labels,
        loss_plot_path,
        "Logistic regression training loss",
    )
    joblib.dump(model, model_path)
    training_summary: Dict[str, object] = {
        "prepared_csv": str(prepared_path.resolve()),
        "model_file": model_path.name,
        "algorithm": "standardized logistic regression",
        "max_iter": max_iter,
        "random_state": random_state,
        "feature_names": feature_names,
        "feature_types": (
            sorted({name.rsplit("__", maxsplit=1)[-1] for name in feature_names})
        ),
        "training_window_count": len(features),
        "training_accuracy": model.score(features, labels),
        "training_loss_plot": str(loss_plot_path.relative_to(output_dir)),
        **loss_plot_info,
        "training_label_counts": {
            "no_slip": labels.count(0),
            "slip": labels.count(1),
        },
        "training_trials": sorted(trials),
    }
    training_path.write_text(
        json.dumps(training_summary, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"Trained model {model_path}; training accuracy "
        f"{training_summary['training_accuracy']:.3f}; loss plot "
        f"{loss_plot_path}; summary {training_path}"
    )
    return model_path, training_path


def train_spectral_power_model(
    prepared_path: Path,
    manifest_path: Path,
    output_dir: Path,
    max_iter: int,
    random_state: int,
    regularization_c: float,
    class_weight: str | None = None,
) -> Tuple[Path, Path]:
    if not prepared_path.is_file():
        raise ValueError(f"prepared dataset not found: {prepared_path}")
    if not manifest_path.is_file():
        raise ValueError(f"prepared-data manifest not found: {manifest_path}")
    if max_iter < 1:
        raise ValueError("spectral logistic regression max_iter must be at least one")
    if not math.isfinite(regularization_c) or regularization_c <= 0:
        raise ValueError("spectral logistic regression C must be positive")
    if class_weight not in (None, "balanced"):
        raise ValueError(
            "spectral logistic regression class_weight must be null or 'balanced'"
        )

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(
            f"invalid prepared-data manifest {manifest_path}: {error}"
        ) from error
    feature_names = manifest.get("spectral_feature_names")
    spectral_settings = manifest.get("spectral_power")
    if not isinstance(feature_names, list) or not feature_names:
        raise ValueError(
            f"{manifest_path}: no spectral-power features; prepare data with "
            "spectral_power.enabled set to true"
        )
    if not isinstance(spectral_settings, dict) or not spectral_settings.get("enabled"):
        raise ValueError(f"{manifest_path}: spectral-power extraction is disabled")
    split = manifest.get("split")
    if not isinstance(split, dict) or not isinstance(split.get("train_trials"), list):
        raise ValueError(f"{manifest_path}: missing training-trial split metadata")
    input_csv = manifest.get("input_csv")
    if not isinstance(input_csv, str) or not input_csv:
        raise ValueError(f"{manifest_path}: input_csv must be a non-empty path")

    features: List[List[float]] = []
    labels: List[int] = []
    trials = set()
    with prepared_path.open("r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames is None or not {"split", "label", "trial"}.issubset(
            reader.fieldnames
        ):
            raise ValueError(f"{prepared_path}: invalid prepared dataset header")
        missing_features = sorted(set(feature_names) - set(reader.fieldnames))
        if missing_features:
            raise ValueError(
                f"{prepared_path}: missing spectral feature column(s): "
                f"{', '.join(missing_features)}"
            )
        for line_number, row in enumerate(reader, start=2):
            if row["split"] != "train":
                continue
            try:
                label = int(row["label"])
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"{prepared_path}:{line_number}: invalid training label"
                ) from error
            if label not in (0, 1):
                raise ValueError(
                    f"{prepared_path}:{line_number}: spectral model training "
                    "requires known labels 0 or 1"
                )
            try:
                trial = int(row["trial"])
                values = [float(row[name]) for name in feature_names]
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"{prepared_path}:{line_number}: invalid spectral feature"
                ) from error
            if any(not math.isfinite(value) for value in values):
                raise ValueError(
                    f"{prepared_path}:{line_number}: spectral features must be finite"
                )
            features.append(values)
            labels.append(label)
            trials.add(trial)

    if len(features) < 2:
        raise ValueError("at least two known training windows are required")
    if set(labels) != {0, 1}:
        raise ValueError("spectral training dataset must contain labels 0 and 1")
    if not set(trials).issubset(set(split["train_trials"])):
        raise ValueError("training data trials do not match the prepared-data manifest")

    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=regularization_c,
            max_iter=max_iter,
            random_state=random_state,
            class_weight=class_weight,
        ),
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(features, labels)
    if any(issubclass(warning.category, ConvergenceWarning) for warning in caught):
        raise RuntimeError(
            "spectral-power logistic regression did not converge after "
            f"{max_iter} iterations"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    input_stem = Path(input_csv).stem
    model_path = output_dir / f"{input_stem}_detection_spectral_power_model.joblib"
    training_path = output_dir / f"{input_stem}_detection_spectral_power_training.json"
    loss_plot_path = (
        output_dir
        / "training_loss_plots"
        / f"{input_stem}_spectral_power_logistic_regression_training_loss.png"
    )
    loss_plot_info = _write_training_loss_plot(
        model,
        features,
        labels,
        loss_plot_path,
        "Logistic regression spectral power training loss",
    )
    joblib.dump(model, model_path)
    training_summary: Dict[str, object] = {
        "prepared_csv": str(prepared_path.resolve()),
        "model_file": model_path.name,
        "algorithm": "standardized logistic regression on spectral band power",
        "max_iter": max_iter,
        "regularization_C": regularization_c,
        "class_weight": class_weight,
        "random_state": random_state,
        "feature_names": feature_names,
        "spectral_power_settings": spectral_settings,
        "training_window_count": len(features),
        "training_accuracy": model.score(features, labels),
        "training_loss_plot": str(loss_plot_path.relative_to(output_dir)),
        **loss_plot_info,
        "training_label_counts": {
            "no_slip": labels.count(0),
            "slip": labels.count(1),
        },
        "training_trials": sorted(trials),
    }
    training_path.write_text(
        json.dumps(training_summary, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"Trained spectral-power model {model_path}; training accuracy "
        f"{training_summary['training_accuracy']:.3f}; loss plot "
        f"{loss_plot_path}; summary {training_path}"
    )
    return model_path, training_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-data", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"model output directory (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument("--max-iter", type=int, default=2000)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument(
        "--features",
        nargs="+",
        help="feature types to train on (default: all available feature types)",
    )
    args = parser.parse_args()
    try:
        train_model(
            args.prepared_data,
            args.manifest,
            args.output_dir,
            args.max_iter,
            args.random_state,
            args.features,
        )
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    main()
