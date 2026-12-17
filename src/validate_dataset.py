#!/usr/bin/env python3
"""Validate the PRONOSTIA CSV files using only Python's standard library."""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any


NAME_RE = re.compile(r"^(acc|temp)_(\d{5})\.csv$", re.IGNORECASE)
EXPECTED_COLUMNS = {"acc": 6, "temp": 5}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_rows(path: Path) -> list[tuple[str, ...]]:
    """Return normalized rows so delimiter/number-format changes do not look like data changes."""
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        first_line = stream.readline()
        if not first_line:
            return []
        kind = path.stem.split("_")[0].lower()
        expected = EXPECTED_COLUMNS.get(kind, 0)
        candidates = {candidate: len(first_line.rstrip("\r\n").split(candidate)) for candidate in (",", ";")}
        matching = [candidate for candidate, width in candidates.items() if width == expected]
        delimiter = matching[0] if len(matching) == 1 else max(candidates, key=candidates.get)
        normalized_rows = []
        for row in csv.reader(itertools.chain((first_line,), stream), delimiter=delimiter, strict=True):
            normalized = []
            for value in row:
                try:
                    number = float(value)
                    normalized.append(number.hex() if math.isfinite(number) else value.strip())
                except ValueError:
                    normalized.append(value.strip())
            normalized_rows.append(tuple(normalized))
    return normalized_rows


def timestamp_value(kind: str, row: list[str]) -> float | None:
    try:
        if kind == "acc":
            return float(row[3])
        hour, minute, second, tenth = (int(value) for value in row[:4])
        if not (0 <= hour <= 23 and 0 <= minute <= 59 and 0 <= second <= 59 and 0 <= tenth <= 9):
            return None
        return hour * 36000 + minute * 600 + second * 10 + tenth
    except (ValueError, IndexError):
        return None


def validate_file(path: Path, dataset_root: Path) -> dict[str, Any]:
    relative = path.relative_to(dataset_root).as_posix()
    parts = Path(relative).parts
    match = NAME_RE.fullmatch(path.name)
    errors: list[str] = []
    warnings: list[str] = []
    informational: list[str] = []
    kind = match.group(1).lower() if match else path.stem.split("_")[0].lower()
    expected = EXPECTED_COLUMNS.get(kind)
    rows = 0
    widths: Counter[int] = Counter()
    missing = 0
    nonnumeric = 0
    nonfinite = 0
    timestamp_bad = 0
    timestamp_first: float | None = None
    timestamp_last: float | None = None
    timestamp_previous: float | None = None
    timestamp_offset = 0.0
    timestamp_rollovers = 0
    delimiter: str | None = None

    if not match:
        warnings.append("filename does not match acc_#####.csv or temp_#####.csv")
    wrong_width_rows = 0
    inconsistent_delimiter_rows = 0
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            first_line = stream.readline()
            if first_line:
                candidates = {candidate: len(first_line.rstrip("\r\n").split(candidate)) for candidate in (",", ";")}
                matching = [candidate for candidate, width in candidates.items() if width == expected]
                delimiter = matching[0] if len(matching) == 1 else max(candidates, key=candidates.get)
                if expected is not None and candidates[delimiter] != expected:
                    errors.append(f"cannot detect a delimiter that produces the expected {expected} columns")
                reader = csv.reader(itertools.chain((first_line,), stream), delimiter=delimiter, strict=True)
            else:
                reader = iter(())
            for row in reader:
                rows += 1
                widths[len(row)] += 1
                if expected is not None and len(row) != expected:
                    wrong_width_rows += 1
                if delimiter is not None and len(row) != expected:
                    alternate = ";" if delimiter == "," else ","
                    if alternate in delimiter.join(row):
                        inconsistent_delimiter_rows += 1
                for value in row:
                    if not value.strip():
                        missing += 1
                    else:
                        try:
                            number = float(value)
                            if not math.isfinite(number):
                                nonfinite += 1
                        except ValueError:
                            nonnumeric += 1
                if expected is not None and len(row) == expected:
                    current = timestamp_value(kind, row)
                    if current is None or not math.isfinite(current):
                        timestamp_bad += 1
                    else:
                        if timestamp_first is None:
                            timestamp_first = current
                        adjusted = current + timestamp_offset
                        if timestamp_previous is not None and adjusted <= timestamp_previous:
                            if kind == "acc" and timestamp_previous > 900_000 and current < 100_000:
                                timestamp_offset += 1_000_000
                                timestamp_rollovers += 1
                                adjusted = current + timestamp_offset
                            elif kind == "temp" and timestamp_previous > 800_000 and current < 64_000:
                                timestamp_offset += 864_000
                                timestamp_rollovers += 1
                                adjusted = current + timestamp_offset
                            else:
                                timestamp_bad += 1
                        timestamp_previous = adjusted
                        timestamp_last = timestamp_previous
    except (OSError, UnicodeError, csv.Error) as error:
        errors.append(f"could not parse file: {type(error).__name__}: {error}")

    if rows == 0:
        errors.append("file has no data rows")
    if wrong_width_rows:
        errors.append(f"{wrong_width_rows} row(s) have an unexpected column count")
    if inconsistent_delimiter_rows:
        errors.append(f"{inconsistent_delimiter_rows} row(s) use a delimiter inconsistent with the file")
    typical_rows = 2560 if kind == "acc" else 600 if kind == "temp" else None
    if typical_rows is not None and rows != typical_rows:
        warnings.append(f"unusual row count ({rows}; common sampled count is {typical_rows})")
    if missing:
        errors.append(f"{missing} missing/blank field(s)")
    if nonnumeric:
        errors.append(f"{nonnumeric} nonnumeric field(s)")
    if nonfinite:
        errors.append(f"{nonfinite} non-finite numeric field(s)")
    if timestamp_bad:
        errors.append(f"{timestamp_bad} invalid or non-increasing timestamp row(s)")
    if timestamp_rollovers:
        informational.append(f"{timestamp_rollovers} recognized counter rollover(s)")

    return {
        "path": relative,
        "dataset": parts[0] if parts else "",
        "bearing": parts[1] if len(parts) > 1 else "",
        "type": kind,
        "delimiter": delimiter,
        "sequence": int(match.group(2)) if match else None,
        "bytes": path.stat().st_size,
        "rows": rows,
        "column_counts": {str(width): count for width, count in sorted(widths.items())},
        "expected_columns": expected,
        "missing_fields": missing,
        "nonnumeric_fields": nonnumeric,
        "nonfinite_fields": nonfinite,
        "timestamp_first": timestamp_first,
        "timestamp_last": timestamp_last,
        "timestamp_bad_rows": timestamp_bad,
        "timestamp_rollovers": timestamp_rollovers,
        "wrong_width_rows": wrong_width_rows,
        "inconsistent_delimiter_rows": inconsistent_delimiter_rows,
        "errors": sorted(set(errors)),
        "warnings": sorted(set(warnings)),
        "informational": sorted(set(informational)),
    }


def compare_test_views(dataset_root: Path) -> dict[str, Any]:
    test_root = dataset_root / "Test_set"
    full_root = dataset_root / "Full_Test_Set"
    result: dict[str, Any] = {
        "test_only": [], "full_only": [], "identical_bytes": [], "same_values_different_bytes": [],
        "prefix_matches": [], "different_values": [],
        "hash_errors": [],
    }
    test_paths = {path.relative_to(test_root).as_posix(): path for path in test_root.rglob("*.csv")}
    full_paths = {path.relative_to(full_root).as_posix(): path for path in full_root.rglob("*.csv")}
    test_names, full_names = set(test_paths), set(full_paths)
    result["test_only"] = sorted(test_names - full_names)
    result["full_only"] = sorted(full_names - test_names)
    for name in sorted(test_names & full_names):
        try:
            if sha256(test_paths[name]) == sha256(full_paths[name]):
                result["identical_bytes"].append(name)
            else:
                test_rows = canonical_rows(test_paths[name])
                full_rows = canonical_rows(full_paths[name])
                shared_rows = min(len(test_rows), len(full_rows))
                if test_rows[:shared_rows] == full_rows[:shared_rows]:
                    if len(test_rows) == len(full_rows):
                        result["same_values_different_bytes"].append(name)
                    else:
                        shorter = "Test_set" if len(test_rows) < len(full_rows) else "Full_Test_Set"
                        result["prefix_matches"].append({"path": name, "shorter_dataset": shorter,
                                                          "shorter_rows": min(len(test_rows), len(full_rows)),
                                                          "longer_rows": max(len(test_rows), len(full_rows))})
                else:
                    result["different_values"].append(name)
        except OSError as error:
            result["hash_errors"].append({"path": name, "error": str(error)})
    return result


def choose_report_paths(report_dir: Path) -> tuple[Path, Path]:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = 0
    while True:
        tail = f"_{suffix}" if suffix else ""
        markdown = report_dir / f"validation_report_{stamp}{tail}.md"
        data = report_dir / f"validation_report_{stamp}{tail}.json"
        if not markdown.exists() and not data.exists():
            return markdown, data
        suffix += 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, help="Dataset directory (contains Learning_set, Test_set, Full_Test_Set)")
    parser.add_argument("--report-dir", type=Path, help="Directory for new Markdown and JSON reports")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    dataset_root = (args.dataset_root or project_root / "phm-ieee-2012-data-challenge-dataset-master").resolve()
    report_dir = (args.report_dir or project_root / "dataset_audit").resolve()
    missing_dirs = [name for name in ("Learning_set", "Test_set", "Full_Test_Set") if not (dataset_root / name).is_dir()]
    if missing_dirs:
        parser.error(f"dataset root is missing folders: {', '.join(missing_dirs)}")
    report_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(path for path in dataset_root.rglob("*") if path.is_file() and path.suffix.lower() == ".csv")
    file_results = [validate_file(path, dataset_root) for path in files]
    by_bearing: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for item in file_results:
        by_bearing[(item["dataset"], item["bearing"])].append(item)

    boundary_issues: list[dict[str, Any]] = []
    for (dataset, bearing), items in by_bearing.items():
        # Acceleration sample clocks restart for each numbered recording file.
        for kind in ("temp",):
            ordered = sorted((item for item in items if item["type"] == kind and item["sequence"] is not None), key=lambda item: item["sequence"])
            previous: dict[str, Any] | None = None
            for item in ordered:
                if previous and item["timestamp_first"] is not None and previous["timestamp_last"] is not None and item["timestamp_first"] < previous["timestamp_last"]:
                    message = "temperature timestamp moves backward across numbered files"
                    boundary_issues.append({"dataset": dataset, "bearing": bearing, "type": kind,
                                            "previous_file": previous["path"], "file": item["path"],
                                            "warning": message})
                    item["warnings"].append(message)
                if item["timestamp_last"] is not None:
                    previous = item

    bearing_summary = []
    for (dataset, bearing), items in sorted(by_bearing.items()):
        bearing_summary.append({
            "dataset": dataset, "bearing": bearing, "files": len(items),
            "acceleration_files": sum(item["type"] == "acc" for item in items),
            "temperature_files": sum(item["type"] == "temp" for item in items),
            "rows": sum(item["rows"] for item in items),
        })

    type_summary: dict[str, Any] = {}
    for kind in ("acc", "temp"):
        items = [item for item in file_results if item["type"] == kind]
        type_summary[kind] = {
            "files": len(items), "rows": sum(item["rows"] for item in items),
            "row_count_distribution": dict(sorted(Counter(item["rows"] for item in items).items())),
            "delimiter_distribution": dict(sorted(Counter(item["delimiter"] for item in items).items())),
            "column_count_distribution": dict(sorted(Counter(str(item["column_counts"]) for item in items).items())),
        }

    comparison = compare_test_views(dataset_root)
    error_files = [item for item in file_results if item["errors"]]
    warning_files = [item for item in file_results if item["warnings"]]
    informational_files = [item for item in file_results if item["informational"]]
    validation_totals = {
        "blank_fields": sum(item["missing_fields"] for item in file_results),
        "nonnumeric_fields": sum(item["nonnumeric_fields"] for item in file_results),
        "nonfinite_fields": sum(item["nonfinite_fields"] for item in file_results),
        "files_with_wrong_column_count": sum(item["wrong_width_rows"] > 0 for item in file_results),
        "rows_with_delimiter_mismatch": sum(item["inconsistent_delimiter_rows"] for item in file_results),
        "files_with_invalid_timestamps": sum(item["timestamp_bad_rows"] > 0 for item in file_results),
        "recognized_counter_rollover_files": sum(item["timestamp_rollovers"] > 0 for item in file_results),
        "unusual_row_count_files": sum(any("unusual row count" in warning for warning in item["warnings"]) for item in file_results),
        "filename_pattern_warnings": sum(any("filename does not match" in warning for warning in item["warnings"]) for item in file_results),
    }
    summary = {
        "dataset_root": str(dataset_root), "file_count": len(file_results),
        "bearing_folder_count": len(bearing_summary), "type_summary": type_summary,
        "bearings": bearing_summary,
        "error_file_count": len(error_files), "error_finding_count": sum(len(item["errors"]) for item in error_files),
        "warning_file_count": len(warning_files), "warning_finding_count": sum(len(item["warnings"]) for item in warning_files),
        "informational_file_count": len(informational_files),
        "informational_finding_count": sum(len(item["informational"]) for item in informational_files),
        "timestamp_rollover_file_count": sum(item["timestamp_rollovers"] > 0 for item in file_results),
        "timestamp_boundary_issue_count": len(boundary_issues),
        "validation_totals": validation_totals,
        "test_full_comparison": {key: len(value) for key, value in comparison.items()},
    }
    markdown_path, json_path = choose_report_paths(report_dir)
    full_report = {"summary": summary, "files": file_results, "files_with_errors": error_files,
                   "files_with_warnings": warning_files, "files_with_informational_findings": informational_files,
                   "timestamp_boundary_issues": boundary_issues, "test_full_comparison": comparison}
    json_path.write_text(json.dumps(full_report, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = ["# PRONOSTIA dataset validation report", "", f"- Dataset: `{dataset_root}`",
             f"- Measurement CSV files scanned: **{len(file_results):,}**",
             f"- Bearing folders: **{len(bearing_summary)}**",
             f"- Files with errors: **{summary['error_file_count']}** ({summary['error_finding_count']} findings)",
             f"- Files with warnings: **{summary['warning_file_count']}** ({summary['warning_finding_count']} findings)",
             f"- Files with informational observations: **{summary['informational_file_count']}** (reported separately)", "",
             "## Validation totals", "",
             f"- Blank fields: **{validation_totals['blank_fields']}**; nonnumeric fields: **{validation_totals['nonnumeric_fields']}**; non-finite fields: **{validation_totals['nonfinite_fields']}**.",
             f"- Files with wrong column counts: **{validation_totals['files_with_wrong_column_count']}**; delimiter mismatches: **{validation_totals['rows_with_delimiter_mismatch']}**; files with invalid timestamps: **{validation_totals['files_with_invalid_timestamps']}**.",
             f"- Expected acceleration counter rollover files: **{validation_totals['recognized_counter_rollover_files']}**; unusual row-count files: **{validation_totals['unusual_row_count_files']}**; filename pattern warnings: **{validation_totals['filename_pattern_warnings']}**.", "",
             "## Counts by file type", "", "| Type | Files | Delimiters | Data rows | Row-count distribution |", "|---|---:|---|---:|---|"]
    for kind in ("acc", "temp"):
        data = type_summary[kind]
        distribution = ", ".join(f"{count:,} rows: {number:,} files" for count, number in data["row_count_distribution"].items())
        delimiters = ", ".join(f"{separator or 'unknown'}: {number:,}" for separator, number in data["delimiter_distribution"].items())
        lines.append(f"| `{kind}_` | {data['files']:,} | {delimiters} | {data['rows']:,} | {distribution} |")
    lines += ["", "## Test_set and Full_Test_Set comparison", "",
              f"- Same relative filenames and identical bytes: **{len(comparison['identical_bytes']):,}**",
              f"- Same parsed numeric values, different bytes/format: **{len(comparison['same_values_different_bytes']):,}**",
              f"- Matching numeric prefix, but different row counts: **{len(comparison['prefix_matches']):,}**",
              f"- Same relative filenames but different values: **{len(comparison['different_values']):,}**",
              f"- Present only in Test_set: **{len(comparison['test_only']):,}**",
              f"- Present only in Full_Test_Set: **{len(comparison['full_only']):,}**",
              f"- Hash/read errors: **{len(comparison['hash_errors']):,}**", "",
              "## Errors", ""]
    if error_files:
        lines += ["| File | Rows | Column counts | Missing | Nonnumeric | Non-finite | Invalid timestamp rows | Errors |",
                  "|---|---:|---|---:|---:|---:|---:|---|"]
        for item in error_files:
            lines.append(f"| `{item['path']}` | {item['rows']} | `{item['column_counts']}` | {item['missing_fields']} | {item['nonnumeric_fields']} | {item['nonfinite_fields']} | {item['timestamp_bad_rows']} | {'; '.join(item['errors'])} |")
    else:
        lines.append("No genuinely invalid or corrupted measurement files were found by these checks.")
    lines += ["", "## Warnings", ""]
    if warning_files:
        lines += ["| File | Rows | Warnings |", "|---|---:|---|"]
        for item in warning_files:
            lines.append(f"| `{item['path']}` | {item['rows']} | {'; '.join(item['warnings'])} |")
    else:
        lines.append("No warnings were found.")
    lines += ["", "## Informational observations", "",
              f"Recognized acceleration counter rollovers occur in **{summary['timestamp_rollover_file_count']} files**. This expected observation is informational and is excluded from error and warning counts.",
              f"Cross-file temperature timestamp boundary findings: **{len(boundary_issues)}**."]
    lines += ["", "## Per-bearing counts", "", "| Dataset | Bearing | Acceleration files | Temperature files | Total files | Total rows |",
              "|---|---|---:|---:|---:|---:|"]
    for item in bearing_summary:
        lines.append(f"| {item['dataset']} | {item['bearing']} | {item['acceleration_files']:,} | {item['temperature_files']:,} | {item['files']:,} | {item['rows']:,} |")
    lines += ["", "## Notes", "",
              "- Empty fields, nonnumeric cells, non-finite values, unexpected column counts, inconsistent delimiters within a file, invalid timestamps, and non-increasing timestamps are errors. Non-common row counts and filename-pattern deviations are warnings.",
              "- Acceleration timestamps are read from column 4. Recognized counter wraps from near 1,000,000 back to zero are adjusted and counted. Temperature timestamps are assembled from the first four fields as hour, minute, second, and tenths of a second.",
              "- Timestamps are checked for strict increase within each file. Temperature timestamps are also checked for backward movement across numbered files. Acceleration sample clocks restart per file, so cross-file acceleration ordering is not assumed. Gaps are allowed.",
              "- Informational counter rollovers do not contribute to error or warning counts. The JSON file contains separate per-file `errors`, `warnings`, and `informational` arrays.",
              "- This script uses only the Python standard library and does not change dataset files.", ""]
    markdown_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Markdown report: {markdown_path}")
    print(f"Detailed JSON:   {json_path}")
    print(f"Files scanned: {len(file_results):,}; errors: {summary['error_file_count']} files; warnings: {summary['warning_file_count']} files; informational rollover observations: {summary['informational_file_count']} files; byte-identical: {len(comparison['identical_bytes']):,}; value-equivalent/different-format: {len(comparison['same_values_different_bytes']):,}; prefix matches: {len(comparison['prefix_matches']):,}; value-different: {len(comparison['different_values']):,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
