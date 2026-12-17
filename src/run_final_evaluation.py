"""Fit frozen final models on Learning_set, then evaluate after explicit approval.

This program has two separate commands. ``fit-frozen`` reads Learning_set only
and writes model artifacts. ``evaluate`` opens final-test data; it is deliberately
not run during protocol preparation.
"""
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
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

from fu_features import FU_FEATURE_NAMES
from model_a import (FuApproxRegressor, augment_i1, causal_windows, fit_fu_regressor,
                     predict_fu_regressor, rank_features_tsae)
from models_bc import (ModelCSALCNN, SequenceWindowDataset, apply_channel_normalizer,
                       fit_channel_normalizer, fit_model, predict_model, stft_map)
from pronostia_pipeline import (LEARNING_BEARINGS, SNAPSHOT_INTERVAL_SECONDS, TEST_BEARINGS,
                                life_fraction_labels, list_bearing_measurements, read_measurement)
from run_model_a_experiments import _read_development_bearing
from run_models_bc_experiments import _extract_development_inputs

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = PROJECT_ROOT / "phm-ieee-2012-data-challenge-dataset-master"
DEFAULT_FREEZE = PROJECT_ROOT / "experiment_results" / "final_evaluation_freeze_20261215"
SEED_SELECTOR = 42
SEED_FINAL_MODELS = 142


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _new_id(prefix: str, parent: Path) -> str:
    stamp = datetime.now(timezone.utc).strftime(f"{prefix}_%Y%m%dT%H%M%SZ")
    name, suffix = stamp, 1
    while (parent / name).exists():
        suffix += 1
        name = f"{stamp}_{suffix:02d}"
    return name


def _logger(path: Path) -> logging.Logger:
    logger = logging.getLogger("pronostia_final_evaluation")
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)sZ %(levelname)s %(message)s", "%Y-%m-%dT%H:%M:%S")
    formatter.converter = time.gmtime
    handler = logging.FileHandler(path, encoding="utf-8")
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(formatter)
    logger.addHandler(console)
    return logger


def _verify_frozen_configuration(configuration: dict[str, Any]) -> None:
    if configuration.get("status") != "frozen_for_review_only_final_test_not_accessed":
        raise RuntimeError("frozen configuration status is missing or unexpected")
    if (configuration.get("primary_model") != "A+I1" or configuration.get("paired_h1_baseline") != "A"
        or configuration.get("secondary_model") != "C"):
        raise RuntimeError("frozen primary, H1 baseline or secondary model choices do not match the approved plan")
    if configuration.get("final_test_accessed_during_preparation") is not False:
        raise RuntimeError("configuration does not preserve final-test isolation")
    a = configuration["A+I1"]
    c = configuration["C"]
    a_baseline = configuration["A"]
    if (a_baseline["training"]["epochs"], a_baseline["training"]["batch_size"],
        a_baseline["training"]["seed"], a_baseline["shared_selector"]) != (
        20, 128, 142, "one TSDAE ranker fit on all six Learning_set bearings, seed 42, 8 epochs, batch 128; same selected 30 indices for A and A+I1"):
        raise RuntimeError("Model A H1-baseline settings in the frozen file do not match the evaluator")
    if a_baseline["training"]["seed"] != a["training"]["seed"]:
        raise RuntimeError("paired A and A+I1 predictor fits must use the same fixed seed")
    if (a["selector"]["top_k"], a["selector"]["epochs"], a["selector"]["batch_size"],
        a["selector"]["seed"], a["i1_features"]["baseline_window"],
        a["i1_features"]["rolling_window"], a["architecture"]["causal_window_snapshots"],
        a["training"]["epochs"], a["training"]["batch_size"], a["training"]["seed"]) != (
        30, 8, 128, 42, 50, 10, 10, 20, 128, 142):
        raise RuntimeError("A+I1 settings in the frozen file do not match the evaluator")
    if (a["feature_extraction"]["features_per_channel"], a["feature_extraction"]["wavelet"],
        a["feature_extraction"]["wavelet_level"], a["feature_extraction"]["soft_threshold"],
        a["feature_extraction"]["emd_imf_slots"], a["selector"]["learning_rate"],
        a["selector"]["noise_std"], a["selector"]["sparsity_weight"],
        a["i1_features"]["epsilon"], a["architecture"]["transformer_blocks"],
        a["architecture"]["width"], a["architecture"]["tcn_dilations"],
        a["architecture"]["lstm_hidden"], a["architecture"]["dropout"],
        a["training"]["learning_rate"], a["training"]["l1_weight"], a["training"]["loss"]) != (
        185, "db4", 4, 0.05, 5, 0.001, 0.05, 1e-4, 1e-8, 3, 32, [1, 2], 16, 0.2, 0.001, 1e-6,
        "MSE plus L1 regularization"):
        raise RuntimeError("A+I1 feature or network details in the frozen file do not match the evaluator")
    if (c["stft"]["nperseg"], c["stft"]["noverlap"], c["stft"]["nfft"],
        c["architecture"]["convolution_channels"], c["architecture"]["causal_window_snapshots"],
        c["training"]["epochs"], c["training"]["batch_size"], c["training"]["seed"]) != (
        256, 0, 256, [4, 4, 6, 6, 8, 8], 10, 3, 64, 142):
        raise RuntimeError("Model C settings in the frozen file do not match the evaluator")
    if (c["stft"]["sample_rate_hz"], c["stft"]["window"], c["stft"]["boundary"],
        c["stft"]["padded"], c["stft"]["map_shape_per_channel"], c["architecture"]["lstm_layers"],
        c["architecture"]["lstm_hidden"], c["architecture"]["attention"],
        c["training"]["learning_rate"], c["training"]["loss"]) != (
        25600, "Hamming", "zeros", True, [11, 129], 1, 32,
        "channel and spatial CBAM", 0.001, "MAE"):
        raise RuntimeError("Model C STFT or network details in the frozen file do not match the evaluator")
    for name, expected in configuration["source_sha256"].items():
        if _hash(PROJECT_ROOT / "src" / name) != expected:
            raise RuntimeError(f"frozen source checksum differs from current code: {name}")


def fit_frozen_models(dataset_root: Path, freeze_dir: Path, logs_root: Path) -> Path:
    """Fit final A, A+I1 and C on Learning_set only; never enumerates test folders."""
    dataset_root, freeze_dir = dataset_root.resolve(), freeze_dir.resolve()
    configuration = _read_json(freeze_dir / "frozen_configuration.json")
    _verify_frozen_configuration(configuration)
    if not (dataset_root / "Learning_set").is_dir():
        raise FileNotFoundError(f"Learning_set missing below {dataset_root}")
    logs_root.mkdir(parents=True, exist_ok=True)
    run_id = _new_id("final_model_fit", freeze_dir)
    artifact_dir = freeze_dir / run_id
    artifact_dir.mkdir()
    logger = _logger(logs_root / f"{run_id}.log")
    logger.info("Fitting final A, A+I1 and C using Learning_set only")

    # A+I1: exact deterministic feature extraction used in development.
    raw: dict[str, np.ndarray] = {}
    labels: dict[str, np.ndarray] = {}
    for bearing in LEARNING_BEARINGS:
        x, y, _ = _read_development_bearing(dataset_root, bearing, logger)
        raw[bearing], labels[bearing] = x, y
    selector_scaler = StandardScaler().fit(np.vstack([raw[b] for b in LEARNING_BEARINGS]))
    selector_windows = np.concatenate([
        causal_windows(selector_scaler.transform(raw[b]).astype(np.float32), window=10)
        for b in LEARNING_BEARINGS
    ])
    selected, ranking, selector_state = rank_features_tsae(selector_windows, top_k=30, seed=SEED_SELECTOR,
        epochs=8, batch_size=128, noise_std=0.05, sparsity_weight=1e-4, return_state=True)
    torch.save(selector_state, artifact_dir / "feature_selector.pt")

    # A and A+I1 share exactly the same selector output for the paired H1 test.
    base_features = {b: raw[b][:, selected] for b in LEARNING_BEARINGS}
    base_scaler = StandardScaler().fit(np.vstack([base_features[b] for b in LEARNING_BEARINGS]))
    base_scaled = {b: base_scaler.transform(base_features[b]).astype(np.float32)
                   for b in LEARNING_BEARINGS}
    base_windows = np.concatenate([causal_windows(base_scaled[b], window=10) for b in LEARNING_BEARINGS])
    train_labels = np.concatenate([labels[b] for b in LEARNING_BEARINGS])
    model_a_baseline = fit_fu_regressor(base_windows, train_labels, seed=SEED_FINAL_MODELS,
        epochs=20, batch_size=128, learning_rate=0.001, l1_weight=1e-6, dropout=0.2)
    torch.save(model_a_baseline.state_dict(), artifact_dir / "model_a.pt")
    logger.info("Fitted paired Model A baseline on %d development snapshots", len(train_labels))

    augmented = {b: augment_i1(raw[b], FU_FEATURE_NAMES, selected)[0] for b in LEARNING_BEARINGS}
    final_scaler = StandardScaler().fit(np.vstack([augmented[b] for b in LEARNING_BEARINGS]))
    scaled_by_bearing = {b: final_scaler.transform(augmented[b]).astype(np.float32)
                         for b in LEARNING_BEARINGS}
    train_windows = np.concatenate([causal_windows(scaled_by_bearing[b], window=10)
                                    for b in LEARNING_BEARINGS])
    model_a = fit_fu_regressor(train_windows, train_labels, seed=SEED_FINAL_MODELS,
        epochs=20, batch_size=128, learning_rate=0.001, l1_weight=1e-6, dropout=0.2)
    torch.save(model_a.state_dict(), artifact_dir / "model_a_plus_i1.pt")
    logger.info("Fitted A+I1 on %d development snapshots", len(train_labels))

    # C: representation and normalizer are fit only from the six development bearings.
    _, spectrograms, c_labels, _ = _extract_development_inputs(dataset_root, logger)
    c_mean, c_scale = fit_channel_normalizer({b: spectrograms[b] for b in LEARNING_BEARINGS})
    c_normalized = {b: apply_channel_normalizer(spectrograms[b], c_mean, c_scale)
                    for b in LEARNING_BEARINGS}
    c_train_set = SequenceWindowDataset(c_normalized, c_labels, list(LEARNING_BEARINGS), window=10)
    model_c = fit_model(ModelCSALCNN(window=10, lstm_hidden=32), c_train_set,
        epochs=3, batch_size=64, learning_rate=0.001, loss_name="mae", seed=SEED_FINAL_MODELS)
    torch.save(model_c.state_dict(), artifact_dir / "model_c.pt")
    np.savez_compressed(artifact_dir / "preprocessing.npz",
        selector_mean=selector_scaler.mean_, selector_scale=selector_scaler.scale_,
        a_mean=base_scaler.mean_, a_scale=base_scaler.scale_,
        a_i1_mean=final_scaler.mean_, a_i1_scale=final_scaler.scale_,
        selected_indices=selected, selector_ranking=ranking,
        c_channel_mean=c_mean, c_channel_scale=c_scale)
    metadata = {"artifact_id": run_id, "training_split_only": "Learning_set",
        "training_bearings": list(LEARNING_BEARINGS), "final_test_accessed": False,
        "final_test_bearings_used": [], "configuration": configuration,
        "artifact_sha256": {name: _hash(artifact_dir / name) for name in
            ("model_a.pt", "model_a_plus_i1.pt", "model_c.pt", "feature_selector.pt", "preprocessing.npz")},
        "source_sha256": {name: _hash(PROJECT_ROOT / "src" / name) for name in
            ("fu_features.py", "model_a.py", "models_bc.py", "pronostia_pipeline.py",
             "run_model_a_experiments.py", "run_models_bc_experiments.py", "run_final_evaluation.py")}}
    (artifact_dir / "artifact_manifest.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    logger.info("Saved final model artifacts to %s", artifact_dir)
    return artifact_dir


def _read_acceleration_features(dataset_root: Path, split: str, bearing: str,
                                logger: logging.Logger) -> tuple[np.ndarray, np.ndarray]:
    """Read one bearing's acceleration features. Called for final data only by evaluate()."""
    paths = list_bearing_measurements(dataset_root, split, bearing)
    a_features, c_features = [], []
    previous_index = 0
    for path in paths:
        logger.info("FINAL_TEST_ACCESS read %s", path.relative_to(dataset_root))
        index = int(path.stem[-5:])
        if index != previous_index + 1:
            raise ValueError(f"non-contiguous snapshot indices in {split}/{bearing}: {path.name}")
        previous_index = index
        rows = read_measurement(path, 6)
        offset, previous_clock = 0.0, None
        horizontal, vertical = [], []
        for row_number, row in enumerate(rows, 1):
            clock = row[3] + offset
            if previous_clock is not None and clock <= previous_clock:
                if previous_clock > 900_000 and row[3] < 100_000:
                    offset += 1_000_000.0
                    clock = row[3] + offset
                else:
                    raise ValueError(f"{path}:{row_number}: invalid non-rollover acceleration counter")
            previous_clock = clock
            horizontal.append(row[4])
            vertical.append(row[5])
        from fu_features import extract_two_channel_features
        a_features.append(extract_two_channel_features(horizontal, vertical))
        c_features.append(np.stack((stft_map(np.asarray(horizontal)), stft_map(np.asarray(vertical)))))
    a_array, c_array = np.vstack(a_features), np.stack(c_features).astype(np.float32)
    if not np.isfinite(a_array).all() or not np.isfinite(c_array).all():
        raise ValueError(f"non-finite model features in {split}/{bearing}")
    return a_array, c_array


def _life_metrics(truth: np.ndarray, prediction: np.ndarray) -> dict[str, float | int]:
    actual, predicted = np.asarray(truth, dtype=np.float64), np.asarray(prediction, dtype=np.float64)
    finite = np.isfinite(actual) & np.isfinite(predicted)
    actual, predicted = actual[finite], predicted[finite]
    if not len(actual):
        return {"n_snapshots": int(len(truth)), "n_finite_predictions_scored": 0,
            "n_nonfinite_predictions_excluded": int(len(truth)), "rmse": None, "mae": None,
            "mse": None, "median_absolute_error": None, "max_absolute_error": None,
            "mean_error_prediction_minus_truth": None, "r2_score": None}
    error, absolute = predicted - actual, np.abs(predicted - actual)
    mse = float(np.mean(error ** 2))
    return {"n_snapshots": int(len(truth)), "n_finite_predictions_scored": int(len(actual)),
        "n_nonfinite_predictions_excluded": int(len(truth) - len(actual)),
        "rmse": math.sqrt(mse), "mae": float(np.mean(absolute)),
        "mse": mse, "median_absolute_error": float(np.median(absolute)),
        "max_absolute_error": float(np.max(absolute)),
        "mean_error_prediction_minus_truth": float(np.mean(error)),
        "r2_score": float(r2_score(actual, predicted))}


def _challenge_score(actual: float, predicted: float) -> float | None:
    if actual <= 0:
        return None
    relative_error_percent = 100.0 * (actual - predicted) / actual
    if relative_error_percent <= 0:
        return math.exp(-math.log(0.5) * relative_error_percent / 5.0)
    return math.exp(math.log(0.5) * relative_error_percent / 20.0)


def _life_fraction_to_rul_seconds(predicted_life_fraction: float, snapshot_index: int) -> float | None:
    """Invert the approved label without using actual completed trajectory length."""
    if snapshot_index < 1:
        raise ValueError("snapshot index must be one-based and positive")
    if not math.isfinite(predicted_life_fraction) or not 0.0 <= predicted_life_fraction <= 1.0:
        return None
    if predicted_life_fraction == 1.0:
        return None
    remaining_intervals = predicted_life_fraction * (snapshot_index - 1) / (1.0 - predicted_life_fraction)
    return SNAPSHOT_INTERVAL_SECONDS * remaining_intervals


def _prediction_validity(predictions: dict[str, dict[str, Any]], models: tuple[str, ...]) -> dict[str, Any]:
    audit: dict[str, Any] = {}
    for model in models:
        per_bearing = {}
        total = np.asarray([value for bearing in predictions.values() for value in bearing[model]], dtype=np.float64)
        finite = np.isfinite(total)
        out_of_range = finite & ((total < 0.0) | (total > 1.0))
        saturated = finite & (total == 1.0)
        for bearing, values in predictions.items():
            array = np.asarray(values[model], dtype=np.float64)
            finite_b = np.isfinite(array)
            out_b = finite_b & ((array < 0.0) | (array > 1.0))
            sat_b = finite_b & (array == 1.0)
            per_bearing[bearing] = {"prediction_count": int(len(array)),
                "invalid_out_of_range_count": int(np.sum(out_b)),
                "nonfinite_count": int(np.sum(~finite_b)),
                "invalid_total_count": int(np.sum(out_b) + np.sum(~finite_b)),
                "saturated_equal_one_count": int(np.sum(sat_b))}
        audit[model] = {"prediction_count": int(len(total)),
            "invalid_out_of_range_count": int(np.sum(out_of_range)),
            "nonfinite_count": int(np.sum(~finite)),
            "invalid_total_count": int(np.sum(out_of_range) + np.sum(~finite)),
            "saturated_equal_one_count": int(np.sum(saturated)),
            "predictions_clipped": False, "per_bearing": per_bearing}
    return audit


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, (float, np.floating)) and not math.isfinite(float(value)):
        return "NaN" if math.isnan(float(value)) else ("Infinity" if value > 0 else "-Infinity")
    if isinstance(value, np.generic):
        return value.item()
    return value


def _paired_bootstrap_relative_reduction(rmse_a: list[float], rmse_i1: list[float],
                                         score_a: list[float | None],
                                         score_i1: list[float | None], seed: int = 42,
                                         replicates: int = 10_000) -> dict[str, Any]:
    """Paired bearing bootstrap for H1; it does not resample training seeds."""
    base, augmented = np.asarray(rmse_a, dtype=np.float64), np.asarray(rmse_i1, dtype=np.float64)
    if len(base) != 11 or len(augmented) != 11 or len(score_a) != 11 or len(score_i1) != 11:
        raise ValueError("H1 comparison requires eleven paired final-test bearings")
    observed = 1.0 - float(augmented.mean() / base.mean())
    rng = np.random.default_rng(seed)
    draws = np.empty(replicates, dtype=np.float64)
    for draw in range(replicates):
        indices = rng.integers(0, len(base), size=len(base))
        draws[draw] = 1.0 - float(augmented[indices].mean() / base[indices].mean())
    lower, upper = np.quantile(draws, [0.025, 0.975])
    paired_scores = [(a, b) for a, b in zip(score_a, score_i1) if a is not None and b is not None]
    score_differences = [float(b) - float(a) for a, b in paired_scores]
    score_a_mean = float(np.mean([a for a, _ in paired_scores])) if paired_scores else None
    score_i1_mean = float(np.mean([b for _, b in paired_scores])) if paired_scores else None
    return {"relative_bearing_macro_rmse_reduction": observed,
        "relative_bearing_macro_rmse_reduction_percent": 100.0 * observed,
        "paired_bearing_bootstrap_95pct_percentile_interval": [float(lower), float(upper)],
        "bootstrap_resamples": replicates, "bootstrap_seed": seed,
        "bearings_improved_rmse": int(np.sum(augmented < base)),
        "bearings_total": len(base),
        "official_phm_mean_score_A": score_a_mean,
        "official_phm_mean_score_AplusI1": score_i1_mean,
        "official_phm_mean_score_difference_AplusI1_minus_A":
            (score_i1_mean - score_a_mean) if paired_scores else None,
        "bearings_improved_phm_score": int(sum(delta > 0 for delta in score_differences)),
        "bearings_with_non_decreased_phm_score": int(sum(delta >= 0 for delta in score_differences)),
        "phm_score_paired_bearings": len(paired_scores),
        "phm_score_non_decrease_condition_passed": bool(len(paired_scores) == 11 and score_i1_mean >= score_a_mean),
        "bootstrap_lower_bound_above_zero": bool(lower > 0.0),
        "at_least_10_percent_macro_rmse_reduction": bool(observed >= 0.10),
        "at_least_9_of_11_bearings_improved": bool(np.sum(augmented < base) >= 9),
        "specified_hypothesis_conditions_passed": bool(
            observed >= 0.10 and lower > 0.0 and np.sum(augmented < base) >= 9 and
            len(paired_scores) == 11 and score_i1_mean >= score_a_mean),
        "bootstrap_unit": "eleven paired bearing-level A and A+I1 RMSE values; seed variability is not represented"}


def _aggregate_endpoint(rows: list[dict[str, Any]], actual_key: str, prediction_key: str,
                        score_key: str) -> dict[str, Any]:
    finite_rows = [row for row in rows if row[prediction_key] is not None]
    actual = np.asarray([float(row[actual_key]) for row in finite_rows], dtype=np.float64)
    predicted = np.asarray([float(row[prediction_key]) for row in finite_rows], dtype=np.float64)
    if not len(actual):
        error = np.asarray([], dtype=np.float64)
    else:
        error = predicted - actual
    score_rows = [row[score_key] for row in finite_rows if row[score_key] is not None]
    return {"n_bearings": len(rows), "n_finite_rul_estimates": len(finite_rows),
        "rmse_seconds": float(np.sqrt(np.mean(error ** 2))) if len(error) else None,
        "mae_seconds": float(np.mean(np.abs(error))) if len(error) else None,
        "mean_phm_score": float(np.mean(score_rows)) if score_rows else None,
        "n_scored_phm_bearings": len(score_rows)}


def evaluate_frozen_models(dataset_root: Path, freeze_dir: Path, artifact_dir: Path,
                           results_root: Path, figures_root: Path, logs_root: Path) -> Path:
    """Run only after protocol approval; opens Full_Test_Set and Test_set metadata."""
    dataset_root, freeze_dir, artifact_dir = dataset_root.resolve(), freeze_dir.resolve(), artifact_dir.resolve()
    configuration = _read_json(freeze_dir / "frozen_configuration.json")
    _verify_frozen_configuration(configuration)
    manifest_path = artifact_dir / "artifact_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError("frozen model artifact manifest missing; run fit-frozen first")
    manifest = _read_json(manifest_path)
    if manifest.get("final_test_accessed") is not False or manifest.get("training_split_only") != "Learning_set":
        raise RuntimeError("model artifacts were not created with the approved training-only scope")
    if manifest.get("configuration") != configuration:
        raise RuntimeError("model artifact configuration differs from the frozen review configuration")
    required_artifacts = {"model_a.pt", "model_a_plus_i1.pt", "model_c.pt",
                          "feature_selector.pt", "preprocessing.npz"}
    if set(manifest.get("artifact_sha256", {})) != required_artifacts:
        raise RuntimeError("frozen model artifact manifest is incomplete")
    for name, expected in manifest["artifact_sha256"].items():
        if not (artifact_dir / name).is_file() or _hash(artifact_dir / name) != expected:
            raise RuntimeError(f"frozen model artifact is missing or changed: {name}")
    for name, expected in manifest["source_sha256"].items():
        if _hash(PROJECT_ROOT / "src" / name) != expected:
            raise RuntimeError(f"source code changed after model fitting: {name}")

    # Inference: load only Full_Test_Set inputs, predict and persist all predictions first.
    model_a = FuApproxRegressor(feature_count=30, width=32, dropout=0.2)
    model_a.load_state_dict(torch.load(artifact_dir / "model_a.pt", map_location="cpu", weights_only=True))
    model_a.eval()
    model_i1 = FuApproxRegressor(feature_count=120, width=32, dropout=0.2)
    model_i1.load_state_dict(torch.load(artifact_dir / "model_a_plus_i1.pt", map_location="cpu", weights_only=True))
    model_i1.eval()
    model_c = ModelCSALCNN(window=10, lstm_hidden=32)
    model_c.load_state_dict(torch.load(artifact_dir / "model_c.pt", map_location="cpu", weights_only=True))
    model_c.eval()
    preprocessing = np.load(artifact_dir / "preprocessing.npz")
    selected = preprocessing["selected_indices"].astype(int)
    results_root.mkdir(parents=True, exist_ok=True)
    figures_root.mkdir(parents=True, exist_ok=True)
    logs_root.mkdir(parents=True, exist_ok=True)
    run_id = _new_id("final_eval", results_root)
    run_dir, fig_dir = results_root / run_id, figures_root / run_id
    run_dir.mkdir(); fig_dir.mkdir()
    logger = _logger(logs_root / f"{run_id}.log")
    logger.info("Starting final evaluation run %s; fitted artifacts are immutable", run_id)
    all_predictions: dict[str, dict[str, Any]] = {}
    for bearing in TEST_BEARINGS:
        logger.info("FINAL_TEST_ACCESS enumerate Full_Test_Set/%s", bearing)
        a_raw, c_raw = _read_acceleration_features(dataset_root, "Full_Test_Set", bearing, logger)
        a_base = a_raw[:, selected]
        a_base_scaled = ((a_base - preprocessing["a_mean"]) / preprocessing["a_scale"]).astype(np.float32)
        a_pred = predict_fu_regressor(model_a, causal_windows(a_base_scaled, window=10))
        a_input, _ = augment_i1(a_raw, FU_FEATURE_NAMES, selected)
        a_scaled = ((a_input - preprocessing["a_i1_mean"]) / preprocessing["a_i1_scale"]).astype(np.float32)
        i1_pred = predict_fu_regressor(model_i1, causal_windows(a_scaled, window=10))
        c_scaled = apply_channel_normalizer(c_raw, preprocessing["c_channel_mean"], preprocessing["c_channel_scale"])
        dummy_labels = {bearing: np.zeros(len(c_scaled), dtype=np.float32)}
        c_dataset = SequenceWindowDataset({bearing: c_scaled}, dummy_labels, [bearing], window=10)
        c_pred = predict_model(model_c, c_dataset)
        if len(a_pred) != len(a_raw) or len(c_pred) != len(c_raw):
            raise RuntimeError(f"prediction length mismatch for {bearing}")
        all_predictions[bearing] = {"A": a_pred.tolist(), "A+I1": i1_pred.tolist(), "C": c_pred.tolist(),
            "snapshot_indices": list(range(1, len(a_pred) + 1))}

    prediction_path = run_dir / "full_test_predictions.json"
    validity = _prediction_validity(all_predictions, ("A", "A+I1", "C"))
    prediction_path.write_text(json.dumps(_json_safe(all_predictions), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    validity_path = run_dir / "prediction_validity.json"
    validity_path.write_text(json.dumps(validity, indent=2) + "\n", encoding="utf-8")
    with (run_dir / "full_test_predictions.csv").open("w", encoding="utf-8", newline="") as stream:
        fields = ["bearing", "snapshot_index", "A_prediction", "A+I1_prediction", "C_prediction"]
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader()
        for bearing in TEST_BEARINGS:
            for index in range(len(all_predictions[bearing]["snapshot_indices"])):
                writer.writerow({"bearing": bearing, "snapshot_index": index + 1,
                    "A_prediction": all_predictions[bearing]["A"][index],
                    "A+I1_prediction": all_predictions[bearing]["A+I1"][index],
                    "C_prediction": all_predictions[bearing]["C"][index]})
    logger.info("Saved full-test predictions before opening scoring truth or deriving completed-life labels")
    logger.info("Prediction validity counts: %s", json.dumps({m: {k: v for k, v in data.items() if k != "per_bearing"}
        for m, data in validity.items()}))

    # Only after predictions are persisted, open scoring truth and derive labels.
    logger.info("SCORING_METADATA_ACCESS challenge_rul_truth.json")
    challenge_truth = _read_json(freeze_dir / "challenge_rul_truth.json")["actual_rul_seconds"]
    if set(challenge_truth) != set(TEST_BEARINGS):
        raise RuntimeError("challenge RUL scoring table does not cover exactly the eleven test bearings")
    per_bearing: dict[str, dict[str, Any]] = {}
    model_names = ("A", "A+I1", "C")
    pooled_truth: dict[str, list[float]] = {model: [] for model in model_names}
    pooled_predictions: dict[str, list[float]] = {model: [] for model in model_names}
    full_lengths: dict[str, int] = {}
    for bearing in TEST_BEARINGS:
        length = len(all_predictions[bearing]["snapshot_indices"])
        full_lengths[bearing] = length
        logger.info("SCORING_METADATA_ACCESS derive completed-life labels for %s; T=%d", bearing, length)
        truth = np.asarray(life_fraction_labels(length), dtype=np.float64)
        per_bearing[bearing] = {model: _life_metrics(truth, np.asarray(all_predictions[bearing][model]))
                                for model in model_names}
        for model in model_names:
            pooled_truth[model].extend(truth.tolist())
            pooled_predictions[model].extend(all_predictions[bearing][model])

    # Test_set is opened only for its last snapshot index and overlap verification,
    # after model fitting and saved predictions. It is never a fit/tuning source.
    challenge_rows: dict[str, dict[str, Any]] = {}
    for bearing in TEST_BEARINGS:
        logger.info("FINAL_TEST_ACCESS enumerate Test_set/%s for challenge cutoff", bearing)
        cutoff_paths = list_bearing_measurements(dataset_root, "Test_set", bearing)
        cutoff_index = int(cutoff_paths[-1].stem[-5:])
        if not 1 <= cutoff_index <= full_lengths[bearing]:
            raise ValueError(f"challenge cutoff {cutoff_index} outside Full_Test_Set for {bearing}")
        logger.info("FINAL_TEST_ACCESS enumerate Full_Test_Set/%s for overlap check", bearing)
        full_path_map = {int(p.stem[-5:]): p for p in list_bearing_measurements(dataset_root, "Full_Test_Set", bearing)}
        for test_path in cutoff_paths:
            idx = int(test_path.stem[-5:])
            full_path = full_path_map.get(idx)
            logger.info("FINAL_TEST_ACCESS compare Test_set/%s/%s", bearing, test_path.name)
            logger.info("FINAL_TEST_ACCESS compare Full_Test_Set/%s/%s", bearing, full_path.name if full_path else "MISSING")
            if full_path is None or read_measurement(test_path, 6) != read_measurement(full_path, 6):
                raise ValueError(f"Test_set/Full_Test_Set overlapping measurements differ for {bearing} index {idx}")
        predictions_at_cutoff = {}
        for model in model_names:
            y_hat = float(all_predictions[bearing][model][cutoff_index - 1])
            predicted_rul = _life_fraction_to_rul_seconds(y_hat, cutoff_index)
            predictions_at_cutoff[model] = {"predicted_life_fraction": y_hat,
                "predicted_rul_seconds": predicted_rul,
                "prediction_out_of_range": (not math.isfinite(y_hat) or y_hat < 0.0 or y_hat > 1.0),
                "prediction_saturated_equal_one": y_hat == 1.0}
        file_actual = (full_lengths[bearing] - cutoff_index) * SNAPSHOT_INTERVAL_SECONDS
        official_actual = float(challenge_truth[bearing])
        row = {"bearing": bearing, "cutoff_snapshot_index": cutoff_index,
            "official_challenge_actual_rul_seconds": official_actual,
            "full_file_derived_actual_rul_seconds": file_actual, "models": {}}
        for model in model_names:
            estimate = predictions_at_cutoff[model]["predicted_rul_seconds"]
            row["models"][model] = {**predictions_at_cutoff[model],
                "official_absolute_error_seconds": abs(estimate - official_actual) if estimate is not None else None,
                "official_signed_error_seconds": estimate - official_actual if estimate is not None else None,
                "official_percent_error": 100.0 * (official_actual - estimate) / official_actual if estimate is not None else None,
                "official_phm_score": _challenge_score(official_actual, estimate) if estimate is not None else None,
                "file_derived_absolute_error_seconds": abs(estimate - file_actual) if estimate is not None else None,
                "file_derived_signed_error_seconds": estimate - file_actual if estimate is not None else None,
                "file_derived_percent_error": (100.0 * (file_actual - estimate) / file_actual) if file_actual > 0 and estimate is not None else None,
                "file_derived_phm_score": _challenge_score(file_actual, estimate) if estimate is not None else None}
        challenge_rows[bearing] = row

    macro = {model: {key: float(np.mean([per_bearing[b][model][key] for b in TEST_BEARINGS]))
        for key in ("rmse", "mae", "mse", "median_absolute_error", "max_absolute_error",
                    "mean_error_prediction_minus_truth")} for model in model_names}
    pooled = {model: _life_metrics(np.asarray(pooled_truth[model]), np.asarray(pooled_predictions[model]))
              for model in model_names}
    endpoint = {}
    for model in model_names:
        rows = [challenge_rows[b] for b in TEST_BEARINGS]
        # Flatten only for the common aggregate helper; score zero-file-RUL cases as unscored.
        for row in rows:
            values = row["models"][model]
            row[f"__{model}"] = values["predicted_rul_seconds"]
            row[f"__{model}_score"] = values["official_phm_score"]
        endpoint[model] = {"official_challenge_table": _aggregate_endpoint(rows,
            "official_challenge_actual_rul_seconds", f"__{model}", f"__{model}_score")}
        for row in rows:
            row[f"__{model}_score"] = row["models"][model]["file_derived_phm_score"]
        endpoint[model]["file_derived_full_trajectory"] = _aggregate_endpoint(rows,
            "full_file_derived_actual_rul_seconds", f"__{model}", f"__{model}_score")
        for row in rows:
            row.pop(f"__{model}", None); row.pop(f"__{model}_score", None)

    h1 = _paired_bootstrap_relative_reduction(
        [per_bearing[b]["A"]["rmse"] for b in TEST_BEARINGS],
        [per_bearing[b]["A+I1"]["rmse"] for b in TEST_BEARINGS],
        [challenge_rows[b]["models"]["A"]["official_phm_score"] for b in TEST_BEARINGS],
        [challenge_rows[b]["models"]["A+I1"]["official_phm_score"] for b in TEST_BEARINGS])
    h1["per_bearing"] = {b: {
        "A_rmse": per_bearing[b]["A"]["rmse"],
        "AplusI1_rmse": per_bearing[b]["A+I1"]["rmse"],
        "AplusI1_rmse_improved": per_bearing[b]["A+I1"]["rmse"] < per_bearing[b]["A"]["rmse"],
        "A_official_phm_score": challenge_rows[b]["models"]["A"]["official_phm_score"],
        "AplusI1_official_phm_score": challenge_rows[b]["models"]["A+I1"]["official_phm_score"],
        "AplusI1_phm_score_difference": (
            challenge_rows[b]["models"]["A+I1"]["official_phm_score"] -
            challenge_rows[b]["models"]["A"]["official_phm_score"])
            if challenge_rows[b]["models"]["A+I1"]["official_phm_score"] is not None and
               challenge_rows[b]["models"]["A"]["official_phm_score"] is not None else None
    } for b in TEST_BEARINGS}
    result = {"run_id": run_id, "status": "completed", "primary_model": "A+I1",
        "paired_h1_baseline": "A", "secondary_model": "C", "final_test_bearings": list(TEST_BEARINGS),
        "final_test_accessed": True, "prediction_file_saved_before_ground_truth": True,
        "full_test_snapshots": full_lengths, "full_trajectory_life_fraction": {
            "per_bearing": per_bearing, "bearing_macro": macro, "pooled_snapshots": pooled},
        "prediction_validity": validity,
        "h1_AplusI1_vs_A": h1,
        "challenge_cutoff": {"per_bearing": challenge_rows, "aggregate": endpoint},
        "bearing1_4_discrepancy": {"official_challenge_rul_seconds": 339,
            "file_derived_rul_seconds": challenge_rows["Bearing1_4"]["full_file_derived_actual_rul_seconds"]},
        "configuration": configuration, "artifact_manifest": manifest,
        "challenge_truth_source": _read_json(freeze_dir / "challenge_rul_truth.json").get("source"),
        "leakage_audit": {"trained_on_learning_set_only": True, "test_used_for_fit_or_selection": False,
            "predictions_saved_before_truth_labels": True, "full_test_features_causal": True,
            "test_full_overlap_values_verified": True}}
    (run_dir / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    (run_dir / "leakage_audit.json").write_text(json.dumps(result["leakage_audit"], indent=2) + "\n", encoding="utf-8")
    (run_dir / "configuration.json").write_text(json.dumps(configuration, indent=2) + "\n", encoding="utf-8")
    with (run_dir / "per_bearing_metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        fields = ["bearing", "model", "n_snapshots", "n_finite_predictions_scored",
            "n_nonfinite_predictions_excluded", "rmse", "mae", "mse", "median_absolute_error",
            "max_absolute_error", "mean_error_prediction_minus_truth", "r2_score"]
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader()
        for bearing in TEST_BEARINGS:
            for model in model_names:
                writer.writerow({"bearing": bearing, "model": model, **per_bearing[bearing][model]})
    with (run_dir / "challenge_cutoff_metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        fields = ["bearing", "cutoff_snapshot_index", "official_challenge_actual_rul_seconds",
            "full_file_derived_actual_rul_seconds", "model", "predicted_life_fraction",
            "predicted_rul_seconds", "prediction_out_of_range", "prediction_saturated_equal_one",
            "official_absolute_error_seconds", "official_signed_error_seconds", "official_percent_error",
            "official_phm_score", "file_derived_absolute_error_seconds", "file_derived_signed_error_seconds",
            "file_derived_percent_error", "file_derived_phm_score"]
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader()
        for bearing in TEST_BEARINGS:
            row = challenge_rows[bearing]
            for model in model_names:
                writer.writerow({"bearing": bearing, "cutoff_snapshot_index": row["cutoff_snapshot_index"],
                    "official_challenge_actual_rul_seconds": row["official_challenge_actual_rul_seconds"],
                    "full_file_derived_actual_rul_seconds": row["full_file_derived_actual_rul_seconds"],
                    "model": model, **row["models"][model]})

    fig, axes = plt.subplots(11, 1, figsize=(12, 24), sharex=False)
    for ax, bearing in zip(axes, TEST_BEARINGS):
        length = full_lengths[bearing]
        truth = life_fraction_labels(length)
        ax.plot(np.arange(1, length + 1), truth, color="black", linewidth=1.2, label="Truth")
        for model in model_names:
            ax.plot(np.arange(1, length + 1), all_predictions[bearing][model], linewidth=.8, label=model)
        ax.set_title(bearing); ax.set_ylabel("Life fraction"); ax.grid(alpha=.2)
    axes[0].legend()
    axes[-1].set_xlabel("Snapshot index")
    fig.tight_layout(); fig.savefig(fig_dir / f"{run_id}_full_test_trajectories.png", dpi=140); plt.close(fig)
    logger.info("Completed final evaluation; results saved in %s", run_dir)
    return run_dir


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    fit_parser = subparsers.add_parser("fit-frozen", help="fit final models from Learning_set only")
    fit_parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET)
    fit_parser.add_argument("--freeze-dir", type=Path, default=DEFAULT_FREEZE)
    fit_parser.add_argument("--logs-root", type=Path, default=PROJECT_ROOT / "logs")
    eval_parser = subparsers.add_parser("evaluate", help="open final-test data and score frozen models")
    eval_parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET)
    eval_parser.add_argument("--freeze-dir", type=Path, default=DEFAULT_FREEZE)
    eval_parser.add_argument("--artifact-dir", type=Path, required=True)
    eval_parser.add_argument("--results-root", type=Path, default=PROJECT_ROOT / "experiment_results")
    eval_parser.add_argument("--figures-root", type=Path, default=PROJECT_ROOT / "figures")
    eval_parser.add_argument("--logs-root", type=Path, default=PROJECT_ROOT / "logs")
    args = parser.parse_args()
    if args.command == "fit-frozen":
        print(f"Frozen development-fit artifacts saved to {fit_frozen_models(args.dataset_root, args.freeze_dir, args.logs_root)}")
    else:
        print(f"Final evaluation completed: {evaluate_frozen_models(args.dataset_root, args.freeze_dir,
            args.artifact_dir, args.results_root, args.figures_root, args.logs_root)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
