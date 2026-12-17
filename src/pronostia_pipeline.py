"""Leakage-aware PRONOSTIA loading, labels, causal features and fold helpers.

Only the Python standard library is needed for loading and feature extraction.
The eleven final-test bearings are intentionally not included in development
manifests or LOBO fold construction.
"""
from __future__ import annotations

import csv
import itertools
import math
import re
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

BEARING_RE = re.compile(r"Bearing\d+_\d+", re.IGNORECASE)
FILE_RE = re.compile(r"acc_(\d{5})\.csv", re.IGNORECASE)
LEARNING_BEARINGS = ("Bearing1_1", "Bearing1_2", "Bearing2_1", "Bearing2_2", "Bearing3_1", "Bearing3_2")
TEST_BEARINGS = ("Bearing1_3", "Bearing1_4", "Bearing1_5", "Bearing1_6", "Bearing1_7", "Bearing2_3", "Bearing2_4", "Bearing2_5", "Bearing2_6", "Bearing2_7", "Bearing3_3")
SNAPSHOT_INTERVAL_SECONDS = 10.0
FEATURE_NAMES = ("mean", "std", "rms", "abs_mean", "peak", "peak_to_peak", "crest_factor", "shape_factor", "skewness", "kurtosis", "zero_crossing_rate")


@dataclass(frozen=True)
class Snapshot:
    bearing: str
    index: int
    elapsed_seconds: float
    sample_clock: tuple[float, ...]
    horizontal: tuple[float, ...]
    vertical: tuple[float, ...]


def _detect_delimiter(first_line: str, expected_columns: int) -> str:
    candidates = [(d, len(first_line.rstrip("\r\n").split(d))) for d in (",", ";")]
    matches = [delimiter for delimiter, width in candidates if width == expected_columns]
    if len(matches) != 1:
        raise ValueError(f"cannot uniquely detect comma/semicolon delimiter for {expected_columns} columns")
    return matches[0]


def read_measurement(path: Path, expected_columns: int) -> list[list[float]]:
    """Read a comma or semicolon file; reject malformed/non-finite rows."""
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        first = stream.readline()
        if not first:
            raise ValueError(f"empty measurement file: {path}")
        delimiter = _detect_delimiter(first, expected_columns)
        reader = csv.reader(itertools.chain((first,), stream), delimiter=delimiter, strict=True)
        rows: list[list[float]] = []
        for line_number, row in enumerate(reader, 1):
            if len(row) != expected_columns:
                raise ValueError(f"{path}:{line_number}: expected {expected_columns} columns, got {len(row)}")
            try:
                values = [float(cell) for cell in row]
            except ValueError as exc:
                raise ValueError(f"{path}:{line_number}: non-numeric value") from exc
            if not all(math.isfinite(value) for value in values):
                raise ValueError(f"{path}:{line_number}: non-finite value")
            rows.append(values)
    return rows


def list_bearing_measurements(dataset_root: Path, split: str, bearing: str) -> list[Path]:
    """Return acceleration files ordered by numeric snapshot index."""
    if split not in ("Learning_set", "Test_set", "Full_Test_Set"):
        raise ValueError(f"unknown dataset view: {split}")
    if split == "Learning_set" and bearing not in LEARNING_BEARINGS:
        raise ValueError(f"{bearing} is not one of the six approved learning bearings")
    if split in ("Test_set", "Full_Test_Set") and bearing not in TEST_BEARINGS:
        raise ValueError(f"{bearing} is not one of the eleven final-test bearings")
    folder = dataset_root / split / bearing
    files = []
    for path in folder.glob("acc_*.csv"):
        match = FILE_RE.fullmatch(path.name)
        if match:
            files.append((int(match.group(1)), path))
    files.sort(key=lambda pair: pair[0])
    indices = [index for index, _ in files]
    if not files or len(indices) != len(set(indices)):
        raise ValueError(f"missing files or duplicate acceleration indices for {split}/{bearing}")
    return [path for _, path in files]


def load_bearing(dataset_root: Path, split: str, bearing: str) -> list[Snapshot]:
    """Load acceleration snapshots; fourth field is in-record clock, last two are signals."""
    paths = list_bearing_measurements(dataset_root, split, bearing)
    snapshots = []
    for path in paths:
        index = int(FILE_RE.fullmatch(path.name).group(1))  # type: ignore[union-attr]
        rows = read_measurement(path, 6)
        adjusted_clock: list[float] = []
        offset = 0.0
        previous: float | None = None
        for row_number, row in enumerate(rows, 1):
            raw = row[3]
            adjusted = raw + offset
            if previous is not None and adjusted <= previous:
                if previous > 900_000 and raw < 100_000:
                    offset += 1_000_000.0
                    adjusted = raw + offset
                else:
                    raise ValueError(f"{path}:{row_number}: non-increasing sample clock outside recognized rollover")
            adjusted_clock.append(adjusted)
            previous = adjusted
        snapshots.append(Snapshot(bearing, index, (index - 1) * SNAPSHOT_INTERVAL_SECONDS,
                                  tuple(adjusted_clock), tuple(row[4] for row in rows), tuple(row[5] for row in rows)))
    return snapshots


def load_temperature(path: Path) -> list[list[float]]:
    """Parse temperature data without padding partial recordings or making them predictors."""
    return read_measurement(path, 5)


def life_fraction_labels(length: int) -> list[float]:
    """Offline supervision only: label t=(1..T) as (T-t)/(T-1)."""
    if length < 2:
        raise ValueError("a bearing trajectory needs at least two snapshots for life-fraction labels")
    return [(length - t) / (length - 1) for t in range(1, length + 1)]


def _moments(signal: Sequence[float]) -> dict[str, float]:
    if not signal:
        raise ValueError("cannot extract features from an empty signal")
    n = len(signal)
    mean = sum(signal) / n
    variance = sum((x - mean) ** 2 for x in signal) / n
    std = math.sqrt(variance)
    rms = math.sqrt(sum(x * x for x in signal) / n)
    abs_mean = sum(abs(x) for x in signal) / n
    peak = max(abs(x) for x in signal)
    centered = [x - mean for x in signal]
    skew = (sum(x ** 3 for x in centered) / n) / (std ** 3) if std else 0.0
    kurtosis = (sum(x ** 4 for x in centered) / n) / (std ** 4) - 3.0 if std else 0.0
    crossings = sum((a < 0 <= b) or (b < 0 <= a) for a, b in zip(signal, signal[1:]))
    return {"mean": mean, "std": std, "rms": rms, "abs_mean": abs_mean, "peak": peak,
            "peak_to_peak": max(signal) - min(signal), "crest_factor": peak / rms if rms else 0.0,
            "shape_factor": rms / abs_mean if abs_mean else 0.0, "skewness": skew,
            "kurtosis": kurtosis, "zero_crossing_rate": crossings / max(1, n - 1)}


def vibration_features(snapshot: Snapshot) -> dict[str, float]:
    """Extract transparent per-snapshot time-domain features for both channels."""
    horizontal, vertical = _moments(snapshot.horizontal), _moments(snapshot.vertical)
    return {f"{channel}_{name}": values[name] for channel, values in (("h", horizontal), ("v", vertical)) for name in FEATURE_NAMES}


def extract_development_examples(dataset_root: Path, bearing: str) -> list[dict[str, float | int | str]]:
    """Extract one compact feature row per Learning_set snapshot.

    Completed bearing length is used only for the target. Raw waveform rows are
    discarded after each file, keeping memory use low for the full development set.
    """
    if bearing not in LEARNING_BEARINGS:
        raise ValueError(f"refusing to build training examples for non-development bearing {bearing}")
    paths = list_bearing_measurements(dataset_root, "Learning_set", bearing)
    labels = life_fraction_labels(len(paths))
    examples: list[dict[str, float | int | str]] = []
    previous_index = 0
    for ordinal, path in enumerate(paths, 1):
        match = FILE_RE.fullmatch(path.name)
        assert match is not None
        index = int(match.group(1))
        if index != previous_index + 1:
            raise ValueError(f"non-contiguous snapshot index in {bearing}: expected {previous_index + 1}, got {index}")
        previous_index = index
        rows = read_measurement(path, 6)
        # Correct the within-file counter wrap even though this counter is not
        # used as bearing age or as a predictor.
        offset = 0.0
        previous: float | None = None
        horizontal: list[float] = []
        vertical: list[float] = []
        for line_number, row in enumerate(rows, 1):
            clock = row[3] + offset
            if previous is not None and clock <= previous:
                if previous > 900_000 and row[3] < 100_000:
                    offset += 1_000_000.0
                    clock = row[3] + offset
                else:
                    raise ValueError(f"{path}:{line_number}: non-increasing sample clock outside recognized rollover")
            previous = clock
            horizontal.append(row[4])
            vertical.append(row[5])
        snapshot = Snapshot(bearing, index, (index - 1) * SNAPSHOT_INTERVAL_SECONDS,
                            (), tuple(horizontal), tuple(vertical))
        features: dict[str, float | int | str] = {
            "bearing": bearing, "snapshot_index": index, "elapsed_seconds": snapshot.elapsed_seconds,
            "life_fraction": labels[ordinal - 1],
        }
        features.update(vibration_features(snapshot))
        examples.append(features)
    return examples


def causal_i1_features(rows: Sequence[dict[str, float]], feature_names: Sequence[str], baseline_window: int = 50,
                       rolling_window: int = 10, epsilon: float = 1e-8) -> list[dict[str, float]]:
    """Apply colloquium I1 formulas using current/past values only."""
    if baseline_window < 1 or rolling_window < 1 or epsilon <= 0:
        raise ValueError("window sizes and epsilon must be positive")
    out: list[dict[str, float]] = [{} for _ in rows]
    for name in feature_names:
        if any(name not in row for row in rows):
            raise KeyError(name)
        relatives: list[float] = []
        for i, row in enumerate(rows):
            # The colloquium baseline is the initial prefix, capped at window size.
            baseline = statistics.median(float(item[name]) for item in rows[:min(i + 1, baseline_window)])
            relatives.append(float(row[name]) / (abs(baseline) + epsilon))
        rolling_max = 0.0
        cumulative = 0.0
        for i, relative in enumerate(relatives):
            rolling_median = statistics.median(relatives[max(0, i - rolling_window + 1):i + 1])
            rolling_max = max(rolling_max, rolling_median)
            cumulative += max(0.0, math.log(abs(relative) + epsilon))
            out[i].update({f"{name}_relative": relative, f"{name}_rolling_max": rolling_max,
                           f"{name}_cumulative": math.log(1.0 + cumulative)})
    return out


def lobo_folds() -> list[tuple[tuple[str, ...], str]]:
    """Six leave-one-bearing-out folds over Learning_set only."""
    return [(tuple(b for b in LEARNING_BEARINGS if b != held_out), held_out) for held_out in LEARNING_BEARINGS]


def selected_training_rows(dataset_root: Path, bearing: str) -> bool:
    """Guard helper: only approved development bearings may enter fitting/tuning."""
    return bearing in LEARNING_BEARINGS and (dataset_root / "Learning_set" / bearing).is_dir()
