#!/usr/bin/env python3
"""Summarize and compare detection metrics across experiment runs."""

import argparse
import json
import statistics
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from openpyxl import Workbook
from openpyxl.chart import BarChart, Reference
from openpyxl.formatting.rule import ColorScaleRule
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.table import Table, TableStyleInfo


HERE = Path(__file__).resolve().parent
DEFAULT_RESULTS_ROOT = HERE / "data" / "Detection results"
ENVIRONMENTS = ("dry", "ice cube", "wet")
MODEL_LABELS = {
    "logistic_regression": "Logistic regression",
    "spectral_power_model": "Spectral-power model",
}
SCORE_NAMES = (
    "accuracy",
    "balanced_accuracy",
    "precision_slip",
    "recall_slip",
    "f1_slip",
    "recall_no_slip",
)
CONFUSION_KEY = "confusion_matrix_true_rows_0_1_pred_columns_0_1"
COUNT_KEYS = (
    "window_count",
    "known_label_count",
    "ambiguous_label_count",
)
SUMMARY_HEADERS = (
    "Run / model",
    "Run",
    "Model",
    "Conditions",
    "Total windows",
    "Known labels",
    "Ambiguous labels",
    "Training labels",
    "Test labels",
    "Pooled accuracy",
    "Pooled balanced accuracy",
    "Pooled slip precision",
    "Pooled slip recall",
    "Pooled slip F1",
    "Pooled no-slip recall",
    "Macro balanced accuracy",
    "Macro balanced accuracy SD",
    "Macro balanced accuracy min",
    "Macro balanced accuracy max",
    "Macro slip F1",
    "Macro slip F1 SD",
    "Macro slip F1 min",
    "Macro slip F1 max",
    "True no-slip",
    "False slip",
    "Missed slip",
    "Detected slip",
)
CONDITION_HEADERS = (
    "Run",
    "Model",
    "Condition",
    "Total windows",
    "Known labels",
    "Ambiguous labels",
    "Training labels",
    "Test labels",
    "Accuracy",
    "Balanced accuracy",
    "Slip precision",
    "Slip recall",
    "Slip F1",
    "No-slip recall",
    "True no-slip",
    "False slip",
    "Missed slip",
    "Detected slip",
)


def _confusion_matrix(value: Any) -> List[List[int]]:
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError("confusion matrix must have two rows")
    matrix: List[List[int]] = []
    for row in value:
        if not isinstance(row, list) or len(row) != 2:
            raise ValueError("confusion matrix rows must have two values")
        if any(type(count) is not int or count < 0 for count in row):
            raise ValueError("confusion matrix counts must be non-negative integers")
        matrix.append(row)
    return matrix


def _scores(matrix: Sequence[Sequence[int]]) -> Dict[str, Optional[float]]:
    true_no_slip, false_slip = matrix[0]
    missed_slip, detected_slip = matrix[1]
    total = true_no_slip + false_slip + missed_slip + detected_slip
    no_slip_support = true_no_slip + false_slip
    slip_support = missed_slip + detected_slip
    precision_denominator = detected_slip + false_slip

    recall_no_slip = (
        true_no_slip / no_slip_support if no_slip_support else None
    )
    recall_slip = detected_slip / slip_support if slip_support else None
    precision_slip = (
        detected_slip / precision_denominator
        if precision_denominator
        else 0.0
    )
    f1_denominator = precision_slip + (recall_slip or 0.0)
    f1_slip = (
        2 * precision_slip * (recall_slip or 0.0) / f1_denominator
        if f1_denominator
        else 0.0
    )
    recalls = [
        recall for recall in (recall_no_slip, recall_slip)
        if recall is not None
    ]
    return {
        "accuracy": (
            (true_no_slip + detected_slip) / total if total else None
        ),
        "balanced_accuracy": sum(recalls) / len(recalls) if recalls else None,
        "precision_slip": precision_slip,
        "recall_slip": recall_slip,
        "f1_slip": f1_slip,
        "recall_no_slip": recall_no_slip,
    }


def _count(value: Any) -> Optional[int]:
    if type(value) is int and value >= 0:
        return value
    return None


def _read_metric_file(
    path: Path,
    run_directory: Path,
    warnings: List[str],
) -> List[Dict[str, Any]]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        warnings.append(f"{path}: could not read JSON ({error})")
        return []
    if not isinstance(data, dict):
        warnings.append(f"{path}: expected a JSON object")
        return []

    relative_path = path.relative_to(run_directory).with_suffix("").as_posix()
    records = []
    for model_key, model_label in MODEL_LABELS.items():
        model = data.get(model_key)
        if model is None:
            continue
        if not isinstance(model, dict) or not isinstance(model.get("metrics"), dict):
            warnings.append(f"{path}: invalid metrics for {model_key}")
            continue
        try:
            matrix = _confusion_matrix(
                model["metrics"].get(CONFUSION_KEY)
            )
        except ValueError as error:
            warnings.append(f"{path}: {model_key}: {error}")
            continue

        record: Dict[str, Any] = {
            "condition": relative_path,
            "model": model_key,
            "model_label": model_label,
            "confusion_matrix": matrix,
            "scores": _scores(matrix),
            "training_label_count": _count(model.get("training_label_count")),
            "test_label_count": _count(model.get("test_label_count")),
        }
        for key in COUNT_KEYS:
            record[key] = _count(data.get(key))
        records.append(record)

    if not records:
        warnings.append(f"{path}: no usable model metrics found")
    return records


def _sum_matrices(records: Sequence[Dict[str, Any]]) -> List[List[int]]:
    return [
        [
            sum(record["confusion_matrix"][row][column] for record in records)
            for column in range(2)
        ]
        for row in range(2)
    ]


def _macro_statistics(
    records: Sequence[Dict[str, Any]],
) -> Dict[str, Dict[str, Optional[float]]]:
    result: Dict[str, Dict[str, Optional[float]]] = {}
    for name in SCORE_NAMES:
        values = [
            record["scores"][name]
            for record in records
            if record["scores"][name] is not None
        ]
        result[name] = {
            "mean": statistics.mean(values) if values else None,
            "standard_deviation": statistics.pstdev(values) if values else None,
            "minimum": min(values) if values else None,
            "maximum": max(values) if values else None,
        }
    return result


def _summarize_model(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    matrix = _sum_matrices(records)
    return {
        "condition_count": len(records),
        "window_count": sum(record["window_count"] or 0 for record in records),
        "known_label_count": sum(
            record["known_label_count"] or 0 for record in records
        ),
        "ambiguous_label_count": sum(
            record["ambiguous_label_count"] or 0 for record in records
        ),
        "training_label_count": sum(
            record["training_label_count"] or 0 for record in records
        ),
        "test_label_count": sum(
            record["test_label_count"] or 0 for record in records
        ),
        "confusion_matrix": matrix,
        "pooled_scores": _scores(matrix),
        "macro_scores": _macro_statistics(records),
        "conditions": [
            {
                "condition": record["condition"],
                "window_count": record["window_count"],
                "known_label_count": record["known_label_count"],
                "ambiguous_label_count": record["ambiguous_label_count"],
                "training_label_count": record["training_label_count"],
                "test_label_count": record["test_label_count"],
                "confusion_matrix": record["confusion_matrix"],
                "scores": record["scores"],
            }
            for record in sorted(records, key=lambda item: item["condition"])
        ],
    }


def build_report(results_root: Path, environment: str) -> Dict[str, Any]:
    """Build per-run pooled and per-condition statistics for one environment."""
    if environment not in ENVIRONMENTS:
        raise ValueError(
            f"environment must be one of: {', '.join(ENVIRONMENTS)}"
        )
    environment_root = results_root / environment
    if not environment_root.is_dir():
        raise ValueError(f"results directory does not exist: {environment_root}")

    run_directories = {
        child.name: child
        for child in environment_root.iterdir()
        if child.is_dir()
        and child.name != "batch_runs"
        and not child.name.startswith(".")
    }
    files_by_run: Dict[str, List[Path]] = {
        name: sorted(directory.rglob("*_detection_metrics.json"))
        for name, directory in run_directories.items()
    }
    root_files = sorted(environment_root.glob("*_detection_metrics.json"))
    if root_files:
        files_by_run["unscoped"] = root_files

    warnings: List[str] = []
    runs: Dict[str, Any] = {}
    for run_name in sorted(files_by_run):
        run_directory = (
            environment_root if run_name == "unscoped" else run_directories[run_name]
        )
        records: List[Dict[str, Any]] = []
        for path in files_by_run[run_name]:
            records.extend(_read_metric_file(path, run_directory, warnings))
        models: Dict[str, Any] = {}
        for model_key in MODEL_LABELS:
            model_records = [
                record for record in records if record["model"] == model_key
            ]
            if model_records:
                models[model_key] = _summarize_model(model_records)
        if models:
            runs[run_name] = {"models": models}

    if not runs:
        raise ValueError(f"no usable detection metrics found under {environment_root}")
    return {
        "environment": environment,
        "results_root": str(environment_root),
        "run_count": len(runs),
        "runs": runs,
        "warnings": warnings,
    }


def _format_score(value: Optional[float]) -> str:
    return "n/a" if value is None else f"{value:.1%}"


def _summary_rows(report: Dict[str, Any]) -> List[List[Any]]:
    entries = []
    for run_name, run in report["runs"].items():
        for model_key, model_label in MODEL_LABELS.items():
            summary = run["models"].get(model_key)
            if summary is not None:
                entries.append((run_name, model_label, summary))
    entries.sort(
        key=lambda entry: (
            entry[1],
            entry[2]["pooled_scores"]["f1_slip"] is None,
            -(entry[2]["pooled_scores"]["f1_slip"] or 0.0),
            entry[0].casefold(),
        )
    )

    rows = []
    for run_name, model_label, summary in entries:
        pooled = summary["pooled_scores"]
        macro = summary["macro_scores"]
        matrix = summary["confusion_matrix"]
        rows.append(
            [
                f"{run_name} / {model_label}",
                run_name,
                model_label,
                summary["condition_count"],
                summary["window_count"],
                summary["known_label_count"],
                summary["ambiguous_label_count"],
                summary["training_label_count"],
                summary["test_label_count"],
                pooled["accuracy"],
                pooled["balanced_accuracy"],
                pooled["precision_slip"],
                pooled["recall_slip"],
                pooled["f1_slip"],
                pooled["recall_no_slip"],
                macro["balanced_accuracy"]["mean"],
                macro["balanced_accuracy"]["standard_deviation"],
                macro["balanced_accuracy"]["minimum"],
                macro["balanced_accuracy"]["maximum"],
                macro["f1_slip"]["mean"],
                macro["f1_slip"]["standard_deviation"],
                macro["f1_slip"]["minimum"],
                macro["f1_slip"]["maximum"],
                matrix[0][0],
                matrix[0][1],
                matrix[1][0],
                matrix[1][1],
            ]
        )
    return rows


def _condition_rows(report: Dict[str, Any]) -> List[List[Any]]:
    rows = []
    for run_name, run in report["runs"].items():
        for model_key, model_label in MODEL_LABELS.items():
            summary = run["models"].get(model_key)
            if summary is None:
                continue
            for condition in summary["conditions"]:
                scores = condition["scores"]
                matrix = condition["confusion_matrix"]
                rows.append(
                    [
                        run_name,
                        model_label,
                        condition["condition"],
                        condition["window_count"],
                        condition["known_label_count"],
                        condition["ambiguous_label_count"],
                        condition["training_label_count"],
                        condition["test_label_count"],
                        scores["accuracy"],
                        scores["balanced_accuracy"],
                        scores["precision_slip"],
                        scores["recall_slip"],
                        scores["f1_slip"],
                        scores["recall_no_slip"],
                        matrix[0][0],
                        matrix[0][1],
                        matrix[1][0],
                        matrix[1][1],
                    ]
                )
    rows.sort(key=lambda row: (row[0].casefold(), row[1], row[2].casefold()))
    return rows


def _write_table(
    worksheet,
    headers: Sequence[str],
    rows: Sequence[Sequence[Any]],
    name: str,
) -> None:
    worksheet.append(list(headers))
    for row in rows:
        worksheet.append(list(row))
    last_row = worksheet.max_row
    last_column = worksheet.max_column
    table = Table(
        displayName=name,
        ref=f"A1:{worksheet.cell(last_row, last_column).coordinate}",
    )
    table.tableStyleInfo = TableStyleInfo(
        name="TableStyleMedium2",
        showFirstColumn=False,
        showLastColumn=False,
        showRowStripes=True,
        showColumnStripes=False,
    )
    worksheet.add_table(table)
    worksheet.freeze_panes = "D2"
    worksheet.sheet_view.showGridLines = False
    worksheet.row_dimensions[1].height = 32
    for cell in worksheet[1]:
        cell.font = Font(color="FFFFFF", bold=True)
        cell.fill = PatternFill("solid", fgColor="17365D")
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)


def _format_metric_columns(worksheet, columns: Sequence[int], first_row: int, last_row: int) -> None:
    for column in columns:
        for row in range(first_row, last_row + 1):
            worksheet.cell(row=row, column=column).number_format = "0.0%"
        worksheet.conditional_formatting.add(
            f"{worksheet.cell(first_row, column).column_letter}{first_row}:"
            f"{worksheet.cell(last_row, column).column_letter}{last_row}",
            ColorScaleRule(
                start_type="num",
                start_value=0,
                start_color="F8696B",
                mid_type="num",
                mid_value=0.5,
                mid_color="FFEB84",
                end_type="num",
                end_value=1,
                end_color="63BE7B",
            ),
        )


def _add_comparison_chart(
    worksheet,
    summary_sheet,
    title: str,
    first_score_column: int,
    second_score_column: int,
    anchor: str,
) -> None:
    last_row = summary_sheet.max_row
    chart = BarChart()
    chart.type = "bar"
    chart.style = 10
    chart.grouping = "clustered"
    chart.overlap = 0
    chart.title = title
    chart.x_axis.title = "Score"
    chart.y_axis.title = "Run / model"
    chart.x_axis.scaling.min = 0
    chart.x_axis.scaling.max = 1
    chart.x_axis.numFmt = "0%"
    chart.height = 9
    chart.width = 24
    for column in (first_score_column, second_score_column):
        data = Reference(
            summary_sheet,
            min_col=column,
            max_col=column,
            min_row=1,
            max_row=last_row,
        )
        chart.add_data(data, titles_from_data=True)
    categories = Reference(summary_sheet, min_col=1, min_row=2, max_row=last_row)
    chart.set_categories(categories)
    worksheet.add_chart(chart, anchor)


def export_excel(report: Dict[str, Any], output_path: Path) -> None:
    """Write a formatted workbook with run-level and condition-level analysis."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    workbook = Workbook()
    summary_sheet = workbook.active
    summary_sheet.title = "Run Summary"
    _write_table(summary_sheet, SUMMARY_HEADERS, _summary_rows(report), "RunSummary")
    summary_sheet.freeze_panes = "D2"
    summary_sheet.sheet_view.zoomScale = 85
    summary_widths = {
        "A": 48,
        "B": 46,
        "C": 24,
    }
    for column in range(4, len(SUMMARY_HEADERS) + 1):
        summary_widths[summary_sheet.cell(1, column).column_letter] = 18
    for column, width in summary_widths.items():
        summary_sheet.column_dimensions[column].width = width
    summary_last_row = summary_sheet.max_row
    _format_metric_columns(summary_sheet, range(10, 24), 2, summary_last_row)
    for row in range(2, summary_last_row + 1):
        for column in range(4, 10):
            summary_sheet.cell(row, column).number_format = "#,##0"
        for column in range(24, 28):
            summary_sheet.cell(row, column).number_format = "#,##0"

    conditions_sheet = workbook.create_sheet("Conditions")
    _write_table(
        conditions_sheet,
        CONDITION_HEADERS,
        _condition_rows(report),
        "ConditionResults",
    )
    conditions_sheet.freeze_panes = "D2"
    conditions_sheet.sheet_view.zoomScale = 85
    condition_widths = {
        "A": 46,
        "B": 24,
        "C": 92,
    }
    for column in range(4, len(CONDITION_HEADERS) + 1):
        condition_widths[conditions_sheet.cell(1, column).column_letter] = 18
    for column, width in condition_widths.items():
        conditions_sheet.column_dimensions[column].width = width
    condition_last_row = conditions_sheet.max_row
    _format_metric_columns(conditions_sheet, range(9, 15), 2, condition_last_row)
    for row in range(2, condition_last_row + 1):
        for column in range(4, 9):
            conditions_sheet.cell(row, column).number_format = "#,##0"
        for column in range(15, 19):
            conditions_sheet.cell(row, column).number_format = "#,##0"

    charts_sheet = workbook.create_sheet("Charts")
    charts_sheet.sheet_view.showGridLines = False
    charts_sheet["A1"] = f"{report['environment'].title()} detection-run comparison"
    charts_sheet["A1"].font = Font(size=18, bold=True, color="17365D")
    charts_sheet["A2"] = (
        "Bars show the pooled score and the unweighted mean across conditions "
        "for each run/model."
    )
    charts_sheet["A2"].alignment = Alignment(wrap_text=True)
    charts_sheet.column_dimensions["A"].width = 28
    _add_comparison_chart(
        charts_sheet,
        summary_sheet,
        "Pooled balanced accuracy vs slip F1",
        11,
        14,
        "A4",
    )
    _add_comparison_chart(
        charts_sheet,
        summary_sheet,
        "Macro balanced accuracy vs macro slip F1",
        16,
        20,
        "A22",
    )

    notes_sheet = workbook.create_sheet("Read Me")
    notes_sheet.sheet_view.showGridLines = False
    notes_sheet.column_dimensions["A"].width = 30
    notes_sheet.column_dimensions["B"].width = 110
    notes = [
        ("Environment", report["environment"]),
        ("Runs found", report["run_count"]),
        ("Results folder", report["results_root"]),
        ("Workbook generated", datetime.now().astimezone().isoformat(timespec="seconds")),
        (
            "Pooled scores",
            "Confusion counts are summed across conditions before calculating the "
            "score. This weights conditions by their number of evaluated test windows.",
        ),
        (
            "Macro scores",
            "Each condition's score is calculated first, then conditions are averaged "
            "equally. SD is population standard deviation; min/max show the condition range.",
        ),
        (
            "Confusion counts",
            "True no-slip = TN; false slip = FP; missed slip = FN; detected slip = TP. "
            "Rows are true labels and columns are predicted labels.",
        ),
        (
            "Label counts",
            "Ambiguous labels are excluded from model training and test metrics. "
            "Training/test counts are sums across the conditions in a run.",
        ),
        (
            "Run / model rows",
            "Run Summary contains one row per available model in each run. "
            "Use the header filters to isolate a model or run.",
        ),
    ]
    for row_index, (label, value) in enumerate(notes, start=1):
        notes_sheet.cell(row_index, 1, label)
        notes_sheet.cell(row_index, 2, value)
        notes_sheet.cell(row_index, 1).font = Font(bold=True, color="17365D")
        notes_sheet.cell(row_index, 2).alignment = Alignment(wrap_text=True, vertical="top")
        notes_sheet.row_dimensions[row_index].height = 32
    if report["warnings"]:
        warning_row = len(notes) + 2
        notes_sheet.cell(warning_row, 1, "Warnings")
        notes_sheet.cell(warning_row, 1).font = Font(bold=True, color="9C0006")
        for offset, warning in enumerate(report["warnings"], start=1):
            notes_sheet.cell(warning_row + offset, 2, warning)
            notes_sheet.cell(warning_row + offset, 2).alignment = Alignment(
                wrap_text=True,
                vertical="top",
            )
            notes_sheet.row_dimensions[warning_row + offset].height = 32

    workbook.active = workbook.sheetnames.index("Run Summary")
    workbook.save(output_path)


def print_report(report: Dict[str, Any], details: bool = False) -> None:
    print(
        f"Detection results: {report['environment']} | "
        f"{report['run_count']} runs | {report['results_root']}"
    )
    runs = report["runs"]
    for model_key, model_label in MODEL_LABELS.items():
        entries = [
            (run_name, run["models"][model_key])
            for run_name, run in runs.items()
            if model_key in run["models"]
        ]
        if not entries:
            continue
        entries.sort(
            key=lambda entry: (
                entry[1]["pooled_scores"]["f1_slip"] is None,
                -(entry[1]["pooled_scores"]["f1_slip"] or 0.0),
                entry[0].casefold(),
            )
        )
        print(f"\n{model_label} (ranked by pooled slip F1)")
        for rank, (run_name, summary) in enumerate(entries, start=1):
            pooled = summary["pooled_scores"]
            macro = summary["macro_scores"]
            macro_balanced = macro["balanced_accuracy"]
            macro_f1 = macro["f1_slip"]
            print(f"  {rank}. {run_name}")
            print(
                f"     conditions={summary['condition_count']}, "
                f"windows={summary['window_count']} "
                f"(known={summary['known_label_count']}, "
                f"ambiguous={summary['ambiguous_label_count']}), "
                f"train/test={summary['training_label_count']}/"
                f"{summary['test_label_count']}"
            )
            print(
                "     pooled: "
                f"accuracy={_format_score(pooled['accuracy'])}, "
                f"balanced accuracy={_format_score(pooled['balanced_accuracy'])}, "
                f"slip precision={_format_score(pooled['precision_slip'])}, "
                f"slip recall={_format_score(pooled['recall_slip'])}, "
                f"slip F1={_format_score(pooled['f1_slip'])}, "
                f"no-slip recall={_format_score(pooled['recall_no_slip'])}"
            )
            print(
                "     per-condition macro: "
                f"balanced accuracy={_format_score(macro_balanced['mean'])} "
                f"+/- {_format_score(macro_balanced['standard_deviation'])} "
                f"(range {_format_score(macro_balanced['minimum'])}-"
                f"{_format_score(macro_balanced['maximum'])}), "
                f"slip F1={_format_score(macro_f1['mean'])} "
                f"+/- {_format_score(macro_f1['standard_deviation'])} "
                f"(range {_format_score(macro_f1['minimum'])}-"
                f"{_format_score(macro_f1['maximum'])})"
            )
            matrix = summary["confusion_matrix"]
            print(
                "     pooled confusion [true no-slip, true slip] x "
                f"[predicted no-slip, predicted slip]: {matrix}"
            )
            if details:
                for condition in summary["conditions"]:
                    scores = condition["scores"]
                    print(
                        f"       {condition['condition']}: "
                        f"n={condition['test_label_count'] or 0}, "
                        f"bal_acc={_format_score(scores['balanced_accuracy'])}, "
                        f"precision={_format_score(scores['precision_slip'])}, "
                        f"recall={_format_score(scores['recall_slip'])}, "
                        f"F1={_format_score(scores['f1_slip'])}"
                    )

    for warning in report["warnings"]:
        print(f"warning: {warning}", file=sys.stderr)


def _choose_environment() -> str:
    print("Select the detection environment:")
    for index, environment in enumerate(ENVIRONMENTS, start=1):
        print(f"  {index}. {environment}")
    choices = {str(index): environment for index, environment in enumerate(
        ENVIRONMENTS, start=1
    )}
    choices.update({environment: environment for environment in ENVIRONMENTS})
    while True:
        selection = input("Environment [1-3]: ").strip().casefold()
        if selection in choices:
            return choices[selection]
        print(f"Choose one of: {', '.join(ENVIRONMENTS)} (or enter 1, 2, or 3).")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--environment",
        choices=ENVIRONMENTS,
        help="environment to summarize (prompts if omitted)",
    )
    parser.add_argument(
        "--results-root",
        type=Path,
        default=DEFAULT_RESULTS_ROOT,
        help=f"detection results directory (default: {DEFAULT_RESULTS_ROOT})",
    )
    parser.add_argument(
        "--details",
        action="store_true",
        help="print per-condition metrics below each run summary",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        help="also save the full report, including per-condition data, as JSON",
    )
    parser.add_argument(
        "--output-xlsx",
        type=Path,
        help="Excel workbook path (default: <results-root>/<environment>_analysis.xlsx)",
    )
    args = parser.parse_args(argv)
    try:
        environment = args.environment or _choose_environment()
        report = build_report(args.results_root, environment)
    except EOFError:
        parser.exit(2, "error: environment selection ended before a choice was made\n")
    except (OSError, ValueError) as error:
        parser.exit(2, f"error: {error}\n")

    output_xlsx = args.output_xlsx or (
        args.results_root
        / environment
        / f"{environment.replace(' ', '_')}_detection_analysis.xlsx"
    )
    try:
        export_excel(report, output_xlsx)
    except OSError as error:
        parser.exit(2, f"error: could not write Excel report: {error}\n")

    print_report(report, args.details)
    print(f"\nExcel analysis workbook written to {output_xlsx}")
    if args.output_json:
        try:
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            args.output_json.write_text(
                json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
        except OSError as error:
            parser.exit(2, f"error: could not write report: {error}\n")
        print(f"\nFull JSON report written to {args.output_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
