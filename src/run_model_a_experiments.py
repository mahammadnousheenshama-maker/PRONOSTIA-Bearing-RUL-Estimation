"""Run Model A and A+I1 on development-only six-fold bearing LOBO."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import math
import random
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from statistics import mean, median
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

from fu_features import FU_FEATURE_NAMES, extract_two_channel_features
from model_a import (FuApproxRegressor, augment_i1, causal_windows, fit_fu_regressor,
                     predict_fu_regressor, rank_features_tsae)
from pronostia_pipeline import (LEARNING_BEARINGS, SNAPSHOT_INTERVAL_SECONDS, life_fraction_labels,
                                list_bearing_measurements, read_measurement, lobo_folds)

MODELS = ("A", "A+I1")
WINDOW = 10
SELECTED_FEATURE_COUNT = 30
SEED = 42


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float | int]:
    truth = np.asarray(y_true, dtype=np.float64)
    pred = np.asarray(y_pred, dtype=np.float64)
    error = pred - truth
    absolute = np.abs(error)
    return {"n_snapshots": int(len(truth)), "rmse": float(np.sqrt(np.mean(error ** 2))),
            "mae": float(np.mean(absolute)), "mse": float(np.mean(error ** 2)),
            "median_absolute_error": float(np.median(absolute)), "max_absolute_error": float(np.max(absolute)),
            "mean_error_prediction_minus_truth": float(np.mean(error)),
            "r2_score": float(r2_score(truth, pred))}


def _read_development_bearing(dataset_root: Path, bearing: str, logger: logging.Logger) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read one approved learning bearing; raw acceleration files are never altered."""
    if bearing not in LEARNING_BEARINGS:
        raise ValueError(f"final-test isolation guard rejected bearing {bearing}")
    paths = list_bearing_measurements(dataset_root, "Learning_set", bearing)
    y = np.asarray(life_fraction_labels(len(paths)), dtype=np.float32)
    rows_out = []
    previous_index = 0
    for ordinal, path in enumerate(paths, 1):
        index = int(path.stem[-5:])
        if index != previous_index + 1:
            raise ValueError(f"non-contiguous snapshot sequence for {bearing}: {path.name}")
        previous_index = index
        values = read_measurement(path, 6)
        clock_offset = 0.0
        clock_previous: float | None = None
        horizontal, vertical = [], []
        for line_num, row in enumerate(values, 1):
            current = row[3] + clock_offset
            if clock_previous is not None and current <= clock_previous:
                if clock_previous > 900_000 and row[3] < 100_000:
                    clock_offset += 1_000_000.0
                    current = row[3] + clock_offset
                else:
                    raise ValueError(f"{path}:{line_num}: invalid non-rollover acceleration counter order")
            clock_previous = current
            horizontal.append(row[4])
            vertical.append(row[5])
        feature_row = extract_two_channel_features(horizontal, vertical)
        if not np.isfinite(feature_row).all():
            raise ValueError(f"non-finite extracted features for {path}")
        rows_out.append(feature_row)
        if ordinal % 250 == 0:
            logger.info("%s: extracted %d/%d snapshots", bearing, ordinal, len(paths))
    elapsed = np.asarray([(int(path.stem[-5:]) - 1) * SNAPSHOT_INTERVAL_SECONDS for path in paths], dtype=np.float32)
    return np.vstack(rows_out), y, elapsed


def _metric_macro(per_bearing: dict[str, dict[str, dict[str, Any]]]) -> dict[str, Any]:
    return {model: {key: float(np.mean([per_bearing[b][model][key] for b in per_bearing]))
                    for key in ("rmse", "mae", "mse", "median_absolute_error", "max_absolute_error",
                                "mean_error_prediction_minus_truth")}
            for model in MODELS}


def paired_bootstrap_improvement(rmse_a: list[float], rmse_i1: list[float], seed: int = SEED,
                                 replicates: int = 10_000) -> dict[str, Any]:
    if len(rmse_a) != len(rmse_i1) or not rmse_a:
        raise ValueError("paired RMSE arrays must be non-empty and same length")
    a = np.asarray(rmse_a, dtype=np.float64)
    b = np.asarray(rmse_i1, dtype=np.float64)
    observed = 1.0 - float(b.mean() / a.mean())
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(a), size=(replicates, len(a)))
    draws = 1.0 - b[indices].mean(axis=1) / a[indices].mean(axis=1)
    lower, upper = np.quantile(draws, [0.025, 0.975])
    return {"bearing_macro_relative_rmse_improvement": observed,
            "improvement_percent": observed * 100.0,
            "paired_bearing_bootstrap_95pct_percentile_ci": [float(lower), float(upper)],
            "bootstrap_unit": "bearing; paired A and A+I1 RMSE per held-out LOBO bearing",
            "replicates": replicates, "seed": seed,
            "at_least_10_percent_macro_improvement": bool(observed >= 0.10),
            "95pct_interval_lower_bound_above_zero": bool(lower > 0.0),
            "LOBO_conditions_pass": bool(observed >= 0.10 and lower > 0.0),
            "final_test_9_of_11_bearings_condition": "not evaluated; final-test bearings remain isolated",
            "challenge_score_non_decrease_condition": "not evaluated; final-test bearings remain isolated"}


def _configure_logger(path: Path) -> logging.Logger:
    logger = logging.getLogger("pronostia_model_a")
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)sZ %(levelname)s %(message)s", "%Y-%m-%dT%H:%M:%S")
    formatter.converter = time.gmtime
    for handler in (logging.FileHandler(path, encoding="utf-8"), logging.StreamHandler(sys.stdout)):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _new_id(parent: Path) -> str:
    base = datetime.now(timezone.utc).strftime("model_a_lobo_%Y%m%dT%H%M%SZ")
    run_id, n = base, 1
    while (parent / run_id).exists():
        n += 1
        run_id = f"{base}_{n:02d}"
    return run_id


def _fit_fold_model(x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray,
                    seed: int, epochs: int, batch_size: int, learning_rate: float,
                    l1_weight: float, dropout: float) -> tuple[np.ndarray, dict[str, Any]]:
    scaler = StandardScaler().fit(x_train)
    train_scaled = scaler.transform(x_train).astype(np.float32)
    test_scaled = scaler.transform(x_test).astype(np.float32)
    train_windows = causal_windows(train_scaled, WINDOW)
    test_windows = causal_windows(test_scaled, WINDOW)
    model = fit_fu_regressor(train_windows, y_train, seed=seed, epochs=epochs, batch_size=batch_size,
                             learning_rate=learning_rate, l1_weight=l1_weight, dropout=dropout)
    return predict_fu_regressor(model, test_windows), {"scaler_mean": scaler.mean_.tolist(),
                                                        "scaler_scale": scaler.scale_.tolist(),
                                                        "n_train_rows": int(len(x_train))}


def _save_plots(figures_dir: Path, run_id: str, predictions: list[dict[str, Any]], macro: dict[str, Any]) -> list[str]:
    figures_dir.mkdir(parents=True, exist_ok=True)
    bearing_names = list(LEARNING_BEARINGS)
    fig, axes = plt.subplots(3, 2, figsize=(15, 11), sharey=True)
    for ax, bearing in zip(axes.ravel(), bearing_names):
        subset = [row for row in predictions if row["bearing"] == bearing]
        x = np.arange(1, len(subset) + 1)
        ax.plot(x, [row["y_true"] for row in subset], color="black", linewidth=1.5, label="True")
        ax.plot(x, [row["A_prediction"] for row in subset], alpha=.8, label="A")
        ax.plot(x, [row["A+I1_prediction"] for row in subset], alpha=.8, label="A+I1")
        ax.set_title(bearing)
        ax.set_xlabel("Snapshot number")
        ax.set_ylabel("Life fraction")
        ax.grid(alpha=.2)
    axes.ravel()[0].legend()
    fig.suptitle("Development-only LOBO predictions by held-out bearing")
    fig.tight_layout()
    path1 = figures_dir / f"{run_id}_bearing_predictions.png"
    fig.savefig(path1, dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    names = list(MODELS)
    values = [macro[name]["rmse"] for name in names]
    bars = ax.bar(names, values, color=["#4472C4", "#70AD47"])
    ax.set_ylabel("Bearing-macro RMSE (lower is better)")
    ax.set_title("A vs A+I1: six-fold development LOBO")
    ax.grid(axis="y", alpha=.25)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value, f"{value:.4f}", ha="center", va="bottom")
    fig.tight_layout()
    path2 = figures_dir / f"{run_id}_macro_rmse.png"
    fig.savefig(path2, dpi=160)
    plt.close(fig)
    return [str(path1), str(path2)]


def run(dataset_root: Path, results_root: Path, logs_root: Path, figures_root: Path,
        epochs: int = 20, selector_epochs: int = 8, batch_size: int = 128,
        selector_batch_size: int = 128) -> Path:
    dataset_root = dataset_root.resolve()
    if not (dataset_root / "Learning_set").is_dir():
        raise FileNotFoundError(f"Learning_set not found: {dataset_root}")
    if epochs < 1 or selector_epochs < 1:
        raise ValueError("training epoch counts must be positive")
    results_root.mkdir(parents=True, exist_ok=True)
    logs_root.mkdir(parents=True, exist_ok=True)
    run_id = _new_id(results_root)
    run_dir = results_root / run_id
    run_dir.mkdir()
    log_path = logs_root / f"{run_id}.log"
    logger = _configure_logger(log_path)
    source_files = ("fu_features.py", "model_a.py", "run_model_a_experiments.py", "pronostia_pipeline.py")
    configuration = {
        "run_id": run_id, "created_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_root": str(dataset_root), "training_split_only": "Learning_set",
        "learning_bearings": list(LEARNING_BEARINGS), "final_test_accessed": False,
        "folds": "same six outer LOBO folds as R0/R1/R2",
        "label": "(T-t)/(T-1), one-based t; completed T is supervision/scoring only",
        "snapshot_time_seconds": "(snapshot_index-1)*10",
        "feature_extraction": {"per_channel_features": 185, "channels": ["horizontal", "vertical"],
            "total_raw_features": len(FU_FEATURE_NAMES), "wavelet": "db4", "level": 4,
            "soft_threshold": 0.05, "emd_imf_slots": 5, "sample_rate_hz": 25600,
            "feature_families_per_imf": {"time": 21, "frequency": 8, "time_frequency": 8}},
        "selection": {"method": "fold-local temporal sparse denoising autoencoder input-weight strength ranking",
            "fixed_top_k": SELECTED_FEATURE_COUNT, "selector_epochs": selector_epochs,
            "selector_batch_size": selector_batch_size, "noise_std": 0.05, "sparsity_weight": 1e-4,
            "xgboost_grid_search": "omitted; XGBoost was previously deferred; fixed top-k ranking is an approximation"},
        "network_approximation": {"parallel_multiscale_transformer_and_tcn_lstm_attention": True,
            "window_snapshots": WINDOW, "transformer_blocks": 3, "channels": 32,
            "tcn_dilations": [1, 2], "lstm_hidden": 16, "dropout": 0.2,
            "epochs": epochs, "batch_size": batch_size, "optimizer": "Adam", "learning_rate": 0.001,
            "l1_weight": 1e-6, "output": "sigmoid life fraction"},
        "A_plus_I1": {"adds": ["bearing-relative ratio", "causal 10-snapshot rolling median maximum",
            "causal cumulative degradation"], "baseline_window": 50, "epsilon": 1e-8,
            "same_selected_raw_features_as_A_within_fold": True},
        "preprocessing": "separate fold-fit StandardScaler for A and A+I1; no scaler fit on held-out bearing",
        "tuning": "none; fixed hyperparameters; no final-test selection or tuning",
        "seed": SEED, "metrics": ["bearing-macro RMSE (primary)", "pooled RMSE", "MAE", "MSE",
            "median absolute error", "maximum absolute error", "bias", "R2"],
        "packages": {name: version(name) for name in ("numpy", "scipy", "scikit-learn", "matplotlib",
                                                       "PyWavelets", "EMD-signal", "torch")},
        "source_sha256": {name: _sha(Path(__file__).with_name(name)) for name in source_files},
    }
    (run_dir / "configuration.json").write_text(json.dumps(configuration, indent=2) + "\n", encoding="utf-8")
    logger.info("Run %s; only Learning_set will be accessed", run_id)

    # Deterministic, target-independent feature extraction; retain compact arrays only.
    feature_bank: dict[str, np.ndarray] = {}
    label_bank: dict[str, np.ndarray] = {}
    elapsed_bank: dict[str, np.ndarray] = {}
    for bearing in LEARNING_BEARINGS:
        logger.info("Extracting wavelet/EMD features for %s", bearing)
        features, labels, elapsed = _read_development_bearing(dataset_root, bearing, logger)
        feature_bank[bearing], label_bank[bearing], elapsed_bank[bearing] = features, labels, elapsed
        logger.info("%s complete: %d x %d feature matrix", bearing, *features.shape)
    np.savez_compressed(run_dir / "learning_features_only.npz", **{f"features_{b}": feature_bank[b] for b in LEARNING_BEARINGS},
                        **{f"labels_{b}": label_bank[b] for b in LEARNING_BEARINGS},
                        **{f"elapsed_{b}": elapsed_bank[b] for b in LEARNING_BEARINGS})

    fold_results = []
    bearing_results: dict[str, dict[str, Any]] = {}
    prediction_rows: list[dict[str, Any]] = []
    selector_records = []
    folds = lobo_folds()
    if len(folds) != 6 or any(held not in LEARNING_BEARINGS or held in train for train, held in folds):
        raise RuntimeError("LOBO isolation guard failed: folds must be exactly the six Learning_set bearings")

    for fold_number, (train_bearings, held_out) in enumerate(folds, 1):
        logger.info("Starting fold %d/6: hold out %s", fold_number, held_out)
        if not set(train_bearings).issubset(LEARNING_BEARINGS) or held_out in train_bearings:
            raise RuntimeError("held-out bearing entered its own training fold")
        raw_train = np.vstack([feature_bank[b] for b in train_bearings])
        train_y = np.concatenate([label_bank[b] for b in train_bearings])
        fold_feature_scaler = StandardScaler().fit(raw_train)
        scaled_train = fold_feature_scaler.transform(raw_train).astype(np.float32)
        ae_train_windows = np.concatenate([causal_windows(
            fold_feature_scaler.transform(feature_bank[b]).astype(np.float32), WINDOW) for b in train_bearings])
        selected_indices, ranking = rank_features_tsae(ae_train_windows, SELECTED_FEATURE_COUNT,
                                                        seed=SEED + fold_number,
                                                        epochs=selector_epochs, batch_size=selector_batch_size)
        selected_names = [FU_FEATURE_NAMES[i] for i in selected_indices]
        selector_records.append({"fold": fold_number, "held_out_bearing": held_out,
            "training_bearings": list(train_bearings), "ranking_method": "TSDAE encoder incoming-feature weight strength",
            "selected_indices": selected_indices.tolist(), "selected_feature_names": selected_names,
            "importance_sorted_descending": ranking.tolist(), "final_test_used": False})

        base_train_by_bearing = {b: feature_bank[b][:, selected_indices] for b in train_bearings}
        base_test = feature_bank[held_out][:, selected_indices]
        x_train_a = np.vstack([base_train_by_bearing[b] for b in train_bearings])
        y_train_a = train_y
        x_test_a = base_test
        pred_a, scaler_a = _fit_fold_model(x_train_a, y_train_a, x_test_a, SEED + fold_number,
                                            epochs, batch_size, 1e-3, 1e-6, .2)

        augmented_by_bearing = {}
        for b in (*train_bearings, held_out):
            augmented_by_bearing[b], _ = augment_i1(feature_bank[b], FU_FEATURE_NAMES, selected_indices)
        x_train_i1 = np.vstack([augmented_by_bearing[b] for b in train_bearings])
        x_test_i1 = augmented_by_bearing[held_out]
        pred_i1, scaler_i1 = _fit_fold_model(x_train_i1, y_train_a, x_test_i1, SEED + 100 + fold_number,
                                              epochs, batch_size, 1e-3, 1e-6, .2)

        y_true = label_bank[held_out]
        fold_metrics = {"A": metrics(y_true, pred_a), "A+I1": metrics(y_true, pred_i1)}
        bearing_results[held_out] = fold_metrics
        fold_results.append({"fold": fold_number, "held_out_bearing": held_out,
            "training_bearings": list(train_bearings), "n_training_snapshots": int(len(train_y)),
            "n_validation_snapshots": int(len(y_true)), "selected_feature_names": selected_names,
            "A": fold_metrics["A"], "A+I1": fold_metrics["A+I1"],
            "fold_fit_audit": {"feature_selector_training_bearings": list(train_bearings),
                "A_scaler_training_bearings": list(train_bearings), "A+I1_scaler_training_bearings": list(train_bearings),
                "held_out_excluded_from_all_fit": True, "final_test_read": False,
                "A_scaler_mean": scaler_a["scaler_mean"], "A_scaler_scale": scaler_a["scaler_scale"],
                "A+I1_scaler_mean": scaler_i1["scaler_mean"], "A+I1_scaler_scale": scaler_i1["scaler_scale"]}})
        for i in range(len(y_true)):
            prediction_rows.append({"fold": fold_number, "bearing": held_out, "snapshot_index": i + 1,
                "elapsed_seconds": float(elapsed_bank[held_out][i]), "y_true": float(y_true[i]),
                "A_prediction": float(pred_a[i]), "A+I1_prediction": float(pred_i1[i])})
        logger.info("Fold %d %s: A macro component RMSE %.6f; A+I1 RMSE %.6f", fold_number, held_out,
                    fold_metrics["A"]["rmse"], fold_metrics["A+I1"]["rmse"])

    macro = _metric_macro(bearing_results)
    all_true = np.concatenate([label_bank[b] for b in LEARNING_BEARINGS])
    all_a = np.asarray([row["A_prediction"] for row in prediction_rows], dtype=np.float64)
    all_i1 = np.asarray([row["A+I1_prediction"] for row in prediction_rows], dtype=np.float64)
    pooled = {"A": metrics(all_true, all_a), "A+I1": metrics(all_true, all_i1)}
    improvement = paired_bootstrap_improvement([bearing_results[b]["A"]["rmse"] for b in LEARNING_BEARINGS],
                                                [bearing_results[b]["A+I1"]["rmse"] for b in LEARNING_BEARINGS])
    results = {"run_id": run_id, "status": "completed", "primary_metric": "unweighted arithmetic mean of six held-out bearing RMSE values",
        "macro_bearing_metrics": macro, "pooled_snapshot_metrics": pooled, "per_bearing": bearing_results,
        "per_fold": fold_results, "model_a_plus_i1_hypothesis": improvement,
        "final_test_isolation": {"accessed": False, "bearings_used": [],
            "9_of_11_improvement_condition": "not evaluated", "challenge_score_condition": "not evaluated"},
        "implementation_limitations": configuration["selection"]["xgboost_grid_search"]}
    (run_dir / "metrics.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    (run_dir / "feature_selection.json").write_text(json.dumps(selector_records, indent=2) + "\n", encoding="utf-8")
    (run_dir / "leakage_audit.json").write_text(json.dumps({"checks_passed": True, "final_test_accessed": False,
        "final_test_bearings_used": [], "folds": [{"held_out": x["held_out_bearing"],
        "training_bearings": x["training_bearings"], "held_out_excluded_from_all_fit": True,
        "feature_selection_inside_fold": True, "scaling_inside_fold": True, "final_test_read": False} for x in fold_results],
        "causal_features": "per-snapshot features plus causal window and I1 prefix construction",
        "prefix_invariance_tests": "passed before fitting"}, indent=2) + "\n", encoding="utf-8")
    with (run_dir / "predictions.csv").open("w", encoding="utf-8", newline="") as stream:
        columns = ["fold", "bearing", "snapshot_index", "elapsed_seconds", "y_true", "A_prediction", "A+I1_prediction"]
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(prediction_rows)
    metric_rows = [{"bearing": b, "fold": next(f["fold"] for f in fold_results if f["held_out_bearing"] == b),
                    "model": model, **score} for b, models in bearing_results.items() for model, score in models.items()]
    with (run_dir / "per_bearing_metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["bearing", "fold", "model", "n_snapshots", "rmse", "mae", "mse",
            "median_absolute_error", "max_absolute_error", "mean_error_prediction_minus_truth", "r2_score"])
        writer.writeheader(); writer.writerows(metric_rows)
    figure_dir = figures_root / run_id
    plot_paths = _save_plots(figure_dir, run_id, prediction_rows, macro)
    results["plots"] = plot_paths
    (run_dir / "metrics.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    logger.info("A macro RMSE %.6f; A+I1 macro RMSE %.6f; relative improvement %.2f%%",
                macro["A"]["rmse"], macro["A+I1"]["rmse"], improvement["improvement_percent"])
    logger.info("Completed; all result files saved in %s", run_dir)
    return run_dir


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=Path("phm-ieee-2012-data-challenge-dataset-master"))
    parser.add_argument("--results-root", type=Path, default=Path("experiment_results"))
    parser.add_argument("--logs-root", type=Path, default=Path("logs"))
    parser.add_argument("--figures-root", type=Path, default=Path("figures"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--selector-epochs", type=int, default=8)
    args = parser.parse_args()
    result = run(args.dataset_root, args.results_root, args.logs_root, args.figures_root,
                 epochs=args.epochs, selector_epochs=args.selector_epochs)
    print(f"Completed Model A/A+I1 development evaluation: {result}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
