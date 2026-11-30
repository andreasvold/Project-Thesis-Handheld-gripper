#!/usr/bin/env python3
"""Compatibility command that runs detection preparation, training, and testing."""

import argparse
from pathlib import Path
from typing import Any, Dict, Sequence, Tuple

from clean_detection_data import (
    DEFAULT_OUTPUT_DIR,
    _channel_columns,
    _features_for_row,
    prepare_data,
)
from test_detection import run_test, threshold_prediction
from train_detection import train_model, train_spectral_power_model


def run_detection(
    input_path: Path,
    output_dir: Path,
    no_slip_threshold: float,
    slip_threshold: float,
    threshold_feature: str,
    test_size: float,
    random_state: int,
    feature_types: Sequence[str] | None = None,
    spectral_power_config: Dict[str, Any] | None = None,
    ground_truth_csv: Path | None = None,
    ground_truth_summary: Path | None = None,
    balance_override_noslipmax: bool = False,
    training_slip_count: int | None = None,
    training_no_slip_count: int | None = None,
) -> Tuple[Path, Path]:
    prepared_path, manifest_path = prepare_data(
        input_path,
        output_dir,
        test_size,
        random_state,
        spectral_power_config,
        ground_truth_csv,
        ground_truth_summary,
        balance_override_noslipmax,
        training_slip_count,
        training_no_slip_count,
    )
    model_path, _ = train_model(
        prepared_path,
        manifest_path,
        output_dir,
        max_iter=2000,
        random_state=random_state,
        feature_types=feature_types,
    )
    spectral_model_path = None
    if spectral_power_config is not None and spectral_power_config.get(
        "enabled", True
    ):
        spectral_classifier = spectral_power_config.get("logistic_regression", {})
        if not isinstance(spectral_classifier, dict):
            raise ValueError("spectral logistic_regression settings must be an object")
        spectral_model_path, _ = train_spectral_power_model(
            prepared_path,
            manifest_path,
            output_dir,
            int(spectral_classifier.get("max_iter", 5000)),
            random_state,
            float(spectral_classifier.get("C", 1.0)),
            spectral_classifier.get("class_weight"),
        )
    return run_test(
        prepared_path,
        manifest_path,
        model_path,
        output_dir,
        no_slip_threshold,
        slip_threshold,
        threshold_feature,
        spectral_model_path,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="labeled windows CSV")
    parser.add_argument("--no-slip-threshold", required=True, type=float)
    parser.add_argument("--slip-threshold", required=True, type=float)
    parser.add_argument(
        "--threshold-feature",
        choices=(
            "rms", "ac_rms", "std", "mean_abs_ac", "peak_to_peak", "max_abs_ac"
        ),
        default="ac_rms",
    )
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument(
        "--features",
        nargs="+",
        help="feature types to train on (default: all available feature types)",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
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
            args.features,
        )
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    main()
