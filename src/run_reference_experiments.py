"""Run R0/R1/R2 on six development-only leave-one-bearing-out folds."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import math
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from statistics import mean, median
from typing import Any

import numpy as np
from sklearn.metrics import r2_score

from pronostia_pipeline import (FEATURE_NAMES, LEARNING_BEARINGS, SNAPSHOT_INTERVAL_SECONDS,
                                extract_development_examples, lobo_folds)
from reference_models import R0, make_r1, make_r2

R2_FEATURE_COLUMNS = tuple(f"{channel}_{feature}" for channel in ("h", "v") for feature in FEATURE_NAMES)
MODEL_NAMES = ("R0", "R1", "R2")
FORBIDDEN_FEATURE_NAMES = {"life_fraction", "completed_length", "trajectory_length", "remaining_life", "rul"}


def metrics(y_true: list[float], y_pred: list[float]) -> dict[str, float | int]:
    if not y_true or len(y_true) != len(y_pred):
        raise ValueError("metric inputs must have equal, non-zero lengths")
    errors = [prediction - actual for actual, prediction in zip(y_true, y_pred)]
    absolute = [abs(error) for error in errors]
    mse = mean(error * error for error in errors)
    return {
        "n_snapshots": len(y_true),
        "rmse": math.sqrt(mse),
        "mae": mean(absolute),
        "mse": mse,
        "median_absolute_error": median(absolute),
        "max_absolute_error": max(absolute),
        "mean_error_prediction_minus_truth": mean(errors),
        "r2_score": float(r2_score(y_true, y_pred)),
    }


def metric_summary(per_bearing: dict[str, dict[str, dict[str, float | int]]]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for model in MODEL_NAMES:
        bearing_rows = [metrics_by_model[model] for metrics_by_model in per_bearing.values()]
        pooled_truth: list[float] = []
        pooled_prediction: list[float] = []
        # R2 score is not aggregatable from per-bearing summary values, so the
        # pooled version is calculated from stored predictions by caller.
        output[model] = {
            "macro_mean_of_bearing_metrics": {
                key: mean(float(row[key]) for row in bearing_rows)
                for key in ("rmse", "mae", "mse", "median_absolute_error", "max_absolute_error", "mean_error_prediction_minus_truth")
            },
            "n_bearings": len(bearing_rows),
        }
    return output


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def configure_logger(path: Path) -> logging.Logger:
    logger = logging.getLogger("pronostia_lobo")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)sZ %(levelname)s %(message)s", "%Y-%m-%dT%H:%M:%S")
    formatter.converter = time.gmtime
    file_handler = logging.FileHandler(path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)
    return logger


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def choose_run_id(parent: Path) -> str:
    base = datetime.now(timezone.utc).strftime("lobo_reference_%Y%m%dT%H%M%SZ")
    candidate, suffix = base, 1
    while (parent / candidate).exists():
        suffix += 1
        candidate = f"{base}_{suffix:02d}"
    return candidate


def run(dataset_root: Path, results_root: Path, logs_root: Path, alpha: float, selected_features: int) -> Path:
    dataset_root = dataset_root.resolve()
    if not (dataset_root / "Learning_set").is_dir():
        raise FileNotFoundError(f"Learning_set folder not found under {dataset_root}")
    if selected_features < 1 or selected_features > len(R2_FEATURE_COLUMNS):
        raise ValueError(f"selected_features must be 1..{len(R2_FEATURE_COLUMNS)}")
    results_root.mkdir(parents=True, exist_ok=True)
    logs_root.mkdir(parents=True, exist_ok=True)
    run_id = choose_run_id(results_root)
    run_dir = results_root / run_id
    run_dir.mkdir()
    log_path = logs_root / f"{run_id}.log"
    logger = configure_logger(log_path)

    config = {
        "run_id": run_id,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version,
        "dataset_root": str(dataset_root),
        "training_split_only": "Learning_set",
        "training_bearings": list(LEARNING_BEARINGS),
        "final_test_accessed": False,
        "fold_design": "six-fold leave-one-bearing-out over Learning_set",
        "elapsed_time_seconds": f"(snapshot_index - 1) * {SNAPSHOT_INTERVAL_SECONDS:g}",
        "label": "(T - t) / (T - 1), one-based t; T used for offline labels only",
        "predictor_columns": {"R0": [], "R1": ["elapsed_seconds"], "R2": list(R2_FEATURE_COLUMNS)},
        "models": {"R0": {"definition": "training-fold mean label"},
                   "R1": {"definition": "StandardScaler then Ridge", "alpha": alpha},
                   "R2": {"definition": "SelectKBest(f_regression), StandardScaler, Ridge", "alpha": alpha,
                          "selected_features": selected_features}},
        "temperature_used_as_predictor": False,
        "randomness": "none; fixed deterministic Ridge configuration",
        "packages": {},
        "source_sha256": {name: sha256_file(Path(__file__).with_name(name))
                          for name in ("pronostia_pipeline.py", "reference_models.py", "run_reference_experiments.py")},
        "audit_note": "Bearing1_4 challenge-table discrepancy is documented in documentation/PIPELINE.md.",
    }
    for package in ("numpy", "scikit-learn"):
        try:
            config["packages"][package] = version(package)
        except PackageNotFoundError:
            config["packages"][package] = "not installed"
    (run_dir / "configuration.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    logger.info("Starting development-only experiment %s", run_id)
    logger.info("Reading acceleration data only from Learning_set; final test remains untouched")
    # Materialize only compact snapshot feature rows for development bearings.
    by_bearing = {}
    for bearing in LEARNING_BEARINGS:
        examples = extract_development_examples(dataset_root, bearing)
        if not examples:
            raise ValueError(f"No examples found for {bearing}")
        by_bearing[bearing] = examples
        logger.info("Extracted %d snapshots for %s", len(examples), bearing)

    features_by_bearing: dict[str, dict[str, list[float]]] = {}
    labels_by_bearing: dict[str, list[float]] = {}
    for bearing, examples in by_bearing.items():
        labels_by_bearing[bearing] = [float(row["life_fraction"]) for row in examples]
        features_by_bearing[bearing] = {
            "elapsed_seconds": [float(row["elapsed_seconds"]) for row in examples],
            **{name: [float(row[name]) for row in examples] for name in R2_FEATURE_COLUMNS},
        }
    if any(FORBIDDEN_FEATURE_NAMES.intersection(columns) for columns in
           (["elapsed_seconds"], list(R2_FEATURE_COLUMNS))):
        raise RuntimeError("Leakage guard: target or future-derived field in predictor columns")
    folds = lobo_folds()
    if len(folds) != 6 or set(LEARNING_BEARINGS) != set(bearing for train, held in folds for bearing in (*train, held)):
        raise RuntimeError("Leakage guard: LOBO folds do not match the six development bearings")

    predictions: list[dict[str, Any]] = []
    fold_results: list[dict[str, Any]] = []
    per_bearing_metrics: dict[str, dict[str, dict[str, float | int]]] = {}
    pooled_true = {model: [] for model in MODEL_NAMES}
    pooled_pred = {model: [] for model in MODEL_NAMES}
    leakage_audit = []

    for training_bearings, held_out in folds:
        if held_out in training_bearings or not set(training_bearings).issubset(LEARNING_BEARINGS):
            raise RuntimeError(f"Leakage guard failed in fold holding out {held_out}")
        train_y = [value for bearing in training_bearings for value in labels_by_bearing[bearing]]
        test_y = labels_by_bearing[held_out]
        y_models: dict[str, list[float]] = {}

        r0 = R0().fit(None, train_y)
        y_models["R0"] = r0.predict(test_y)

        x1_train = np.asarray([[value] for bearing in training_bearings for value in features_by_bearing[bearing]["elapsed_seconds"]], dtype=float)
        x1_test = np.asarray([[value] for value in features_by_bearing[held_out]["elapsed_seconds"]], dtype=float)
        r1 = make_r1(alpha=alpha)
        if [step for step, _ in r1.steps] != ["standardscaler", "ridge"]:
            raise RuntimeError("Leakage guard: R1 preprocessing is not contained in its fold-local pipeline")
        r1.fit(x1_train, np.asarray(train_y, dtype=float))
        y_models["R1"] = r1.predict(x1_test).astype(float).tolist()

        x2_train = np.asarray([[features_by_bearing[b][name][i] for name in R2_FEATURE_COLUMNS]
                               for b in training_bearings for i in range(len(labels_by_bearing[b]))], dtype=float)
        x2_test = np.asarray([[features_by_bearing[held_out][name][i] for name in R2_FEATURE_COLUMNS]
                              for i in range(len(test_y))], dtype=float)
        r2 = make_r2(alpha=alpha, selected_features=selected_features)
        if [step for step, _ in r2.steps] != ["selectkbest", "standardscaler", "ridge"]:
            raise RuntimeError("Leakage guard: R2 selector/scaler are not contained in its fold-local pipeline")
        r2.fit(x2_train, np.asarray(train_y, dtype=float))
        y_models["R2"] = r2.predict(x2_test).astype(float).tolist()

        fold_model_metrics = {model: metrics(test_y, y_models[model]) for model in MODEL_NAMES}
        per_bearing_metrics[held_out] = fold_model_metrics
        fold_results.append({"fold": len(fold_results) + 1, "held_out_bearing": held_out,
                             "training_bearings": list(training_bearings), "n_training_snapshots": len(train_y),
                             "n_validation_snapshots": len(test_y), "models": fold_model_metrics})
        leakage_audit.append({"held_out_bearing": held_out, "training_bearings": list(training_bearings),
                              "held_out_excluded_from_fit": held_out not in training_bearings,
                              "source_split": "Learning_set", "final_test_read": False,
                              "R1_steps_fitted_in_fold": [step for step, _ in r1.steps],
                              "R2_steps_fitted_in_fold": [step for step, _ in r2.steps],
                              "R2_selected_feature_indices": r2.named_steps["selectkbest"].get_support(indices=True).tolist()})
        logger.info("Fold %d held out %s (%d snapshots): R0 RMSE %.6f, R1 RMSE %.6f, R2 RMSE %.6f",
                    len(fold_results), held_out, len(test_y), fold_model_metrics["R0"]["rmse"],
                    fold_model_metrics["R1"]["rmse"], fold_model_metrics["R2"]["rmse"])

        for i, example in enumerate(by_bearing[held_out]):
            row = {"fold": len(fold_results), "bearing": held_out, "snapshot_index": int(example["snapshot_index"]),
                   "elapsed_seconds": float(example["elapsed_seconds"]), "y_true": test_y[i]}
            for model in MODEL_NAMES:
                row[f"{model}_prediction"] = y_models[model][i]
                pooled_true[model].append(test_y[i])
                pooled_pred[model].append(y_models[model][i])
            predictions.append(row)

    macro = metric_summary(per_bearing_metrics)
    pooled = {model: metrics(pooled_true[model], pooled_pred[model]) for model in MODEL_NAMES}
    results = {"run_id": run_id, "status": "completed", "folds": fold_results,
               "per_bearing": per_bearing_metrics, "macro_mean_of_bearing_metrics": macro,
               "pooled_over_all_validation_snapshots": pooled,
               "interpretation": "Development-only LOBO estimates; not final-test performance."}
    (run_dir / "metrics.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    (run_dir / "leakage_audit.json").write_text(json.dumps({"checks_passed": True, "folds": leakage_audit,
                                                             "final_test_bearings_used": [],
                                                             "forbidden_target_fields_in_predictors": []}, indent=2) + "\n", encoding="utf-8")
    pred_columns = ["fold", "bearing", "snapshot_index", "elapsed_seconds", "y_true",
                    *[f"{model}_prediction" for model in MODEL_NAMES]]
    write_csv(run_dir / "predictions.csv", pred_columns, predictions)
    bearing_rows = [{"bearing": bearing, "model": model, **score}
                    for bearing, models in per_bearing_metrics.items() for model, score in models.items()]
    write_csv(run_dir / "per_bearing_metrics.csv", ["bearing", "model", "n_snapshots", "rmse", "mae", "mse",
              "median_absolute_error", "max_absolute_error", "mean_error_prediction_minus_truth", "r2_score"], bearing_rows)
    fold_rows = [{"fold": fold["fold"], "held_out_bearing": fold["held_out_bearing"], "model": model,
                  "n_validation_snapshots": fold["n_validation_snapshots"],
                  **{key: value for key, value in score.items() if key != "n_snapshots"}}
                 for fold in fold_results for model, score in fold["models"].items()]
    write_csv(run_dir / "per_fold_metrics.csv", ["fold", "held_out_bearing", "model", "n_validation_snapshots",
              "rmse", "mae", "mse", "median_absolute_error", "max_absolute_error",
              "mean_error_prediction_minus_truth", "r2_score"], fold_rows)
    logger.info("All six folds completed; no final-test data was accessed")
    logger.info("Saved predictions and metrics under %s", run_dir)
    return run_dir


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=Path("phm-ieee-2012-data-challenge-dataset-master"))
    parser.add_argument("--results-root", type=Path, default=Path("experiment_results"))
    parser.add_argument("--logs-root", type=Path, default=Path("logs"))
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--selected-features", type=int, default=10)
    args = parser.parse_args()
    if args.alpha <= 0:
        parser.error("--alpha must be positive")
    output = run(args.dataset_root, args.results_root, args.logs_root, args.alpha, args.selected_features)
    print(f"Completed development-only experiment: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
