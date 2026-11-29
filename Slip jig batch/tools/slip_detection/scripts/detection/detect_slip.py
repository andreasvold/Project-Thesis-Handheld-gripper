#!/usr/bin/env python3
"""Compatibility command that runs detection preparation, training, and testing."""

import argparse
from pathlib import Path
from typing import Tuple

from clean_detection_data import (
    DEFAULT_OUTPUT_DIR,
    _channel_columns,
    _features_for_row,
    prepare_data,
)
from test_detection import run_test, threshold_prediction
from train_detection import train_model


def run_detection(
    input_path: Path,
    output_dir: Path,
    no_slip_threshold: float,
    slip_threshold: float,
    threshold_feature: str,
    test_size: float,
    random_state: int,
) -> Tuple[Path, Path]:
    prepared_path, manifest_path = prepare_data(
        input_path, output_dir, test_size, random_state
    )
    model_path, _ = train_model(
        prepared_path, manifest_path, output_dir, max_iter=2000,
        random_state=random_state,
    )
    return run_test(
        prepared_path,
        manifest_path,
        model_path,
        output_dir,
        no_slip_threshold,
        slip_threshold,
        threshold_feature,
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
        )
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    main()
