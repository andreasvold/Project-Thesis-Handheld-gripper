#!/usr/bin/env python3
"""Fit the configured slip classifier on the cleaned training windows."""

import argparse
import csv
import json
import math
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


HERE = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = HERE.parents[1] / "data" / "Detection results"


def train_model(
    prepared_path: Path,
    manifest_path: Path,
    output_dir: Path,
    max_iter: int,
    random_state: int,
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
    feature_names = manifest.get("feature_names")
    if not isinstance(feature_names, list) or not feature_names:
        raise ValueError(f"{manifest_path}: feature_names must be a non-empty list")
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
    if sorted(trials) != sorted(split["train_trials"]):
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
    joblib.dump(model, model_path)
    training_summary: Dict[str, object] = {
        "prepared_csv": str(prepared_path.resolve()),
        "model_file": model_path.name,
        "algorithm": "standardized logistic regression",
        "max_iter": max_iter,
        "random_state": random_state,
        "feature_names": feature_names,
        "training_window_count": len(features),
        "training_label_counts": {
            "no_slip": labels.count(0),
            "slip": labels.count(1),
        },
        "training_trials": sorted(trials),
    }
    training_path.write_text(
        json.dumps(training_summary, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Trained model {model_path}; summary {training_path}")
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
    args = parser.parse_args()
    try:
        train_model(
            args.prepared_data,
            args.manifest,
            args.output_dir,
            args.max_iter,
            args.random_state,
        )
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    main()
