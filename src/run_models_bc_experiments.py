"""Run development-only B/C approximations and join the existing model comparison."""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import logging
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, median
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import r2_score

from models_bc import (ModelBConvLSTM, ModelCSALCNN, SequenceWindowDataset,
                       apply_channel_normalizer, block_average_downsample,
                       fit_channel_normalizer, fit_model, predict_model, stft_map)
from pronostia_pipeline import (LEARNING_BEARINGS, SNAPSHOT_INTERVAL_SECONDS, life_fraction_labels,
                                list_bearing_measurements, read_measurement, lobo_folds)

MODEL_NAMES = ("R0", "R1", "R2", "A", "A+I1", "B", "C")
BASELINE_RUN = Path("experiment_results/lobo_reference_20261214T213717Z")
MODEL_A_RUN = Path("experiment_results/model_a_lobo_20261214T215422Z")
WINDOW = 10
SEED = 42


def _metric(truth: np.ndarray, prediction: np.ndarray) -> dict[str, float | int]:
    actual = np.asarray(truth, dtype=np.float64)
    predicted = np.asarray(prediction, dtype=np.float64)
    error = predicted - actual
    absolute = np.abs(error)
    mse = float(np.mean(error ** 2))
    return {"n_snapshots": int(len(actual)), "rmse": math.sqrt(mse), "mae": float(np.mean(absolute)),
            "mse": mse, "median_absolute_error": float(np.median(absolute)),
            "max_absolute_error": float(np.max(absolute)),
            "mean_error_prediction_minus_truth": float(np.mean(error)),
            "r2_score": float(r2_score(actual, predicted))}


def _extract_development_inputs(dataset_root: Path, logger: logging.Logger):
    """Construct fixed raw-waveform and STFT inputs from Learning_set only."""
    waveform: dict[str, np.ndarray] = {}
    spectrogram: dict[str, np.ndarray] = {}
    labels: dict[str, np.ndarray] = {}
    elapsed: dict[str, np.ndarray] = {}
    for bearing in LEARNING_BEARINGS:
        paths = list_bearing_measurements(dataset_root, "Learning_set", bearing)
        labels[bearing] = np.asarray(life_fraction_labels(len(paths)), dtype=np.float32)
        b_rows, c_rows = [], []
        previous_index = 0
        for ordinal, path in enumerate(paths, 1):
            index = int(path.stem[-5:])
            if index != previous_index + 1:
                raise ValueError(f"non-contiguous snapshot index in {bearing}: {path.name}")
            previous_index = index
            data = read_measurement(path, 6)
            if len(data) != 2560:
                raise ValueError(f"unexpected acceleration row count in {path}: {len(data)}")
            counter_offset = 0.0
            clock_previous: float | None = None
            horizontal, vertical = [], []
            for line_number, row in enumerate(data, 1):
                current = row[3] + counter_offset
                if clock_previous is not None and current <= clock_previous:
                    if clock_previous > 900_000 and row[3] < 100_000:
                        counter_offset += 1_000_000.0
                        current = row[3] + counter_offset
                    else:
                        raise ValueError(f"{path}:{line_number}: non-increasing counter outside expected rollover")
                clock_previous = current
                horizontal.append(row[4])
                vertical.append(row[5])
            b_rows.append(np.stack((block_average_downsample(np.asarray(horizontal)),
                                    block_average_downsample(np.asarray(vertical)))))
            c_rows.append(np.stack((stft_map(np.asarray(horizontal)), stft_map(np.asarray(vertical)))))
            if ordinal % 500 == 0:
                logger.info("%s: built B/C inputs for %d/%d snapshots", bearing, ordinal, len(paths))
        waveform[bearing] = np.stack(b_rows).astype(np.float32)
        spectrogram[bearing] = np.stack(c_rows).astype(np.float32)
        elapsed[bearing] = np.asarray([(int(p.stem[-5:]) - 1) * SNAPSHOT_INTERVAL_SECONDS for p in paths], dtype=np.float32)
        if waveform[bearing].shape[1:] != (2, 256) or spectrogram[bearing].shape[1:] != (2, 11, 129):
            raise RuntimeError(f"unexpected B/C representation shape for {bearing}")
        logger.info("%s: inputs complete; B=%s, C=%s", bearing, waveform[bearing].shape, spectrogram[bearing].shape)
    return waveform, spectrogram, labels, elapsed


def _load_prior_predictions(root: Path):
    for run_dir in (BASELINE_RUN, MODEL_A_RUN):
        if not (root / run_dir / "metrics.json").is_file() or not (root / run_dir / "predictions.csv").is_file():
            raise FileNotFoundError(f"completed prior development run is missing: {root / run_dir}")
    baseline_metrics = json.loads((root / BASELINE_RUN / "metrics.json").read_text(encoding="utf-8"))
    a_metrics = json.loads((root / MODEL_A_RUN / "metrics.json").read_text(encoding="utf-8"))
    with (root / BASELINE_RUN / "predictions.csv").open(encoding="utf-8", newline="") as stream:
        baseline_rows = list(csv.DictReader(stream))
    with (root / MODEL_A_RUN / "predictions.csv").open(encoding="utf-8", newline="") as stream:
        a_rows = list(csv.DictReader(stream))
    return baseline_metrics, a_metrics, baseline_rows, a_rows


def _log(path: Path) -> logging.Logger:
    logger = logging.getLogger("pronostia_models_bc")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)sZ %(levelname)s %(message)s", "%Y-%m-%dT%H:%M:%S")
    formatter.converter = time.gmtime
    for handler in (logging.FileHandler(path, encoding="utf-8"), logging.StreamHandler(sys.stdout)):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def _run_id(parent: Path) -> str:
    base = datetime.now(timezone.utc).strftime("models_bc_lobo_%Y%m%dT%H%M%SZ")
    name, suffix = base, 1
    while (parent / name).exists():
        suffix += 1
        name = f"{base}_{suffix:02d}"
    return name


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _comparison_plots(fig_dir: Path, run_id: str, all_predictions: list[dict[str, Any]], macro: dict[str, Any]):
    fig_dir.mkdir(parents=True, exist_ok=True)
    models = list(MODEL_NAMES)
    fig, ax = plt.subplots(figsize=(10, 5.5))
    vals = [macro[m]["rmse"] for m in models]
    bars = ax.bar(models, vals, color=["#8C8C8C", "#A5A5A5", "#BFBFBF", "#4472C4", "#70AD47", "#ED7D31", "#A64D79"])
    ax.set_ylabel("Bearing-macro RMSE (lower is better)")
    ax.set_title("Complete development-only six-fold LOBO comparison")
    ax.grid(axis="y", alpha=.25)
    for bar, value in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, value, f"{value:.3f}", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    macro_path = fig_dir / f"{run_id}_macro_rmse_all_models.png"
    fig.savefig(macro_path, dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(3, 2, figsize=(16, 12), sharey=True)
    for ax, bearing in zip(axes.ravel(), LEARNING_BEARINGS):
        rows = [r for r in all_predictions if r["bearing"] == bearing]
        x = np.arange(1, len(rows) + 1)
        ax.plot(x, [r["y_true"] for r in rows], color="black", linewidth=1.8, label="Truth")
        for model in MODEL_NAMES:
            ax.plot(x, [r[f"{model}_prediction"] for r in rows], linewidth=.8, alpha=.8, label=model)
        ax.set_title(bearing)
        ax.set_xlabel("Snapshot number")
        ax.set_ylabel("Life fraction")
        ax.grid(alpha=.2)
    axes.ravel()[0].legend(ncol=4, fontsize=8)
    fig.suptitle("Held-out predictions: R0/R1/R2/A/A+I1/B/C")
    fig.tight_layout()
    pred_path = fig_dir / f"{run_id}_all_model_predictions.png"
    fig.savefig(pred_path, dpi=160)
    plt.close(fig)
    return [str(macro_path), str(pred_path)]


def _write_summary(path: Path, comparison: dict[str, Any], config: dict[str, Any]) -> None:
    """Write a readable report from the saved, computed comparison values."""
    models = list(MODEL_NAMES)
    lines = [f"# Development comparison: {comparison['run_id']}", "",
        "Six-fold leave-one-bearing-out validation on the six `Learning_set` bearings.",
        f"Validation snapshots: {comparison['validation_snapshots']}. Final-test access: **no**.",
        "Primary metric: unweighted bearing-macro RMSE (lower is better).", "",
        "## Complete model comparison", "",
        "| Model | Bearing-macro RMSE | Bearing-macro MAE | Pooled RMSE | Pooled MAE | Pooled MSE | Pooled median abs. error | Pooled max abs. error | Pooled signed error | Pooled R2 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for model in models:
        macro = comparison["macro_bearing_metrics"][model]
        pooled = comparison["pooled_snapshot_metrics"][model]
        lines.append("| " + " | ".join([model, f"{macro['rmse']:.6f}", f"{macro['mae']:.6f}",
            f"{pooled['rmse']:.6f}", f"{pooled['mae']:.6f}", f"{pooled['mse']:.6f}",
            f"{pooled['median_absolute_error']:.6f}", f"{pooled['max_absolute_error']:.6f}",
            f"{pooled['mean_error_prediction_minus_truth']:.6f}", f"{pooled['r2_score']:.6f}"]) + " |")
    lines += ["", "## Per-bearing held-out metrics", "",
        "Each bearing is the validation fold in which it was held out.", "",
        "| Bearing | " + " | ".join(f"{m} RMSE" for m in models) + " |",
        "|---|" + "---:|" * len(models)]
    for bearing in comparison["development_bearings"]:
        per_model = comparison["per_bearing"][bearing]
        lines.append("| " + bearing + " | " + " | ".join(f"{per_model[m]['rmse']:.6f}" for m in models) + " |")
    lines += ["", "## Per-fold RMSE", "", "| Fold | Held-out bearing | " + " | ".join(models) + " |",
              "|---:|---|" + "---:|" * len(models)]
    for fold in comparison["per_fold"]:
        if fold["model"] == models[0]:
            fold_rows = {row["model"]: row for row in comparison["per_fold"]
                         if row["fold"] == fold["fold"]}
            lines.append("| " + str(fold["fold"]) + " | " + fold["held_out_bearing"] + " | " +
                         " | ".join(f"{fold_rows[m]['rmse']:.6f}" for m in models) + " |")
    lines += ["", "## Approximation and leakage notes", "",
        "- B is a Zhou/ECLSTM-inspired approximation; compact Conv1D/ConvLSTM widths, fixed 3 epochs, and no paper-style hyperparameter search.",
        "- C is a Liu/SAL-CNN-inspired approximation; chosen STFT parameters, compact six-layer CNN/CBAM/LSTM, fixed 3 epochs, and reduced widths.",
        "- See `documentation/MODELS_BC.md` for paper-by-paper deviations and `approximation_notes.json` for run settings.",
        "- Each fold's normalization was fitted on its five training bearings. Feature selection and hyperparameter tuning were not used.",
        "- R0/R1/R2 and A/A+I1 values are joined from the recorded prior runs after checking fold order, snapshot keys, and labels.",
        "- This is development-only evidence. It is not a final-test evaluation.", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def run(dataset_root: Path, results_root: Path, logs_root: Path, figures_root: Path,
        epochs: int = 3, batch_size: int = 64) -> Path:
    dataset_root = dataset_root.resolve()
    project_root = Path.cwd().resolve()
    if not (dataset_root / "Learning_set").is_dir():
        raise FileNotFoundError(f"Learning_set missing below {dataset_root}")
    if epochs < 1:
        raise ValueError("epochs must be positive")
    prior_base, prior_a, base_rows, a_rows = _load_prior_predictions(project_root)
    folds = lobo_folds()
    if len(folds) != 6 or {held for _, held in folds} != set(LEARNING_BEARINGS):
        raise RuntimeError("LOBO guard failed; expected the exact six Learning_set bearings")
    expected_keys = {(b, int(i)) for b in LEARNING_BEARINGS
                     for i in range(1, len([r for r in a_rows if r["bearing"] == b]) + 1)}
    base_map = {(r["bearing"], int(r["snapshot_index"])): r for r in base_rows}
    a_map = {(r["bearing"], int(r["snapshot_index"])): r for r in a_rows}
    if set(base_map) != expected_keys or set(a_map) != expected_keys:
        raise RuntimeError("prior runs do not contain the same complete six-bearing LOBO prediction rows")
    if [f["held_out_bearing"] for f in prior_base["folds"]] != [held for _, held in folds]:
        raise RuntimeError("R0/R1/R2 fold assignment does not match this run")
    if [f["held_out_bearing"] for f in prior_a["per_fold"]] != [held for _, held in folds]:
        raise RuntimeError("A/A+I1 fold assignment does not match this run")
    for key in expected_keys:
        # A was serialized from float32 labels while R0-R2 saved float64; accept
        # only that tiny representation-level difference, then check against
        # the current life-fraction labels below.
        if not math.isclose(float(base_map[key]["y_true"]), float(a_map[key]["y_true"]), abs_tol=1e-7):
            raise RuntimeError(f"prior model labels differ at {key}")

    results_root.mkdir(parents=True, exist_ok=True)
    logs_root.mkdir(parents=True, exist_ok=True)
    run_id = _run_id(results_root)
    run_dir = results_root / run_id
    run_dir.mkdir()
    logger = _log(logs_root / f"{run_id}.log")
    config = {"run_id": run_id, "created_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_root": str(dataset_root), "development_split_only": "Learning_set",
        "learning_bearings": list(LEARNING_BEARINGS), "final_test_accessed": False,
        "folds": "same six LOBO held-out bearings, same order, as saved R0-R2 and A/A+I1 runs",
        "prior_run_ids": {"R0-R2": prior_base["run_id"], "A-A+I1": prior_a["run_id"]},
        "label": "(T-t)/(T-1), one-based t; completed T is target/scoring only",
        "input_window_snapshots": WINDOW,
        "B": {"paper": "Zhou et al. (2020), ECLSTM/automatic RUL framework approximation",
            "input": "two-channel acceleration; fixed block mean 10:1 from 2,560 to 256 samples per snapshot",
            "architecture": "two stride-2 Conv1D preprocessing layers followed by two stacked ConvLSTM1D cells and dense sigmoid head",
            "hidden_channels": 8, "epochs": epochs, "batch_size": batch_size,
            "optimizer": "Adam", "learning_rate": 0.001, "loss": "MSE", "tuning": "none; fixed settings"},
        "C": {"paper": "Liu et al. (2022), SAL-CNN approximation",
            "input": "two-channel log-magnitude Hamming STFT; 11 x 129 per snapshot",
            "stft": {"sample_rate_hz": 25600, "window": "Hamming", "nperseg": 256, "noverlap": 0,
                     "nfft": 256, "boundary": "zero", "padded": True},
            "architecture": "six compact Conv2D layers, channel/spatial CBAM, spatial compression, one-layer LSTM and sigmoid head",
            "convolution_channels": [4, 4, 6, 6, 8, 8], "lstm_hidden": 32,
            "epochs": epochs, "batch_size": batch_size,
            "optimizer": "Adam", "learning_rate": 0.001, "loss": "MAE", "tuning": "none; fixed settings"},
        "fold_preprocessing": "channel-wise mean/std fitted on each outer fold's five training bearings only",
        "feature_selection": "not used by B or C; the CNN/ConvLSTM learns representations",
        "metrics": ["bearing-macro RMSE primary", "pooled RMSE", "MAE", "MSE",
                    "median/max absolute error", "mean signed error", "R2"],
        "packages": {name: __import__(name if name != "scikit-learn" else "sklearn").__version__
                     for name in ("numpy", "scipy", "torch", "matplotlib", "scikit-learn")},
        "source_sha256": {name: _hash(Path("src") / name) for name in
            ("models_bc.py", "run_models_bc_experiments.py", "pronostia_pipeline.py")}}
    (run_dir / "configuration.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    logger.info("Starting %s. Only Learning_set is read; final test remains untouched.", run_id)
    waveform, spectrogram, label_bank, elapsed_bank = _extract_development_inputs(dataset_root, logger)
    np.savez_compressed(run_dir / "development_inputs_only.npz",
        **{f"B_{b}": waveform[b] for b in LEARNING_BEARINGS},
        **{f"C_{b}": spectrogram[b] for b in LEARNING_BEARINGS},
        **{f"y_{b}": label_bank[b] for b in LEARNING_BEARINGS})

    b_predictions: dict[str, np.ndarray] = {}
    c_predictions: dict[str, np.ndarray] = {}
    fold_audits = []
    fold_metric_rows: list[dict[str, Any]] = []
    for fold_number, (train_bearings, held_out) in enumerate(folds, 1):
        if held_out in train_bearings or not set(train_bearings).issubset(LEARNING_BEARINGS):
            raise RuntimeError("held-out bearing entered its own training fold")
        logger.info("Fold %d/6: holding out %s", fold_number, held_out)

        b_train_raw = {b: waveform[b] for b in train_bearings}
        b_mean, b_scale = fit_channel_normalizer(b_train_raw)
        b_fold = {b: apply_channel_normalizer(waveform[b], b_mean, b_scale)
                  for b in (*train_bearings, held_out)}
        b_train_set = SequenceWindowDataset(b_fold, label_bank, train_bearings, WINDOW)
        b_eval_set = SequenceWindowDataset(b_fold, label_bank, [held_out], WINDOW)
        model_b = fit_model(ModelBConvLSTM(WINDOW), b_train_set, epochs=epochs, batch_size=batch_size,
                            loss_name="mse", seed=SEED + fold_number)
        b_predictions[held_out] = predict_model(model_b, b_eval_set)
        b_score = _metric(label_bank[held_out], b_predictions[held_out])
        logger.info("Fold %d %s B RMSE %.6f", fold_number, held_out, b_score["rmse"])
        del model_b, b_train_set, b_eval_set, b_fold, b_train_raw
        gc.collect()

        c_train_raw = {b: spectrogram[b] for b in train_bearings}
        c_mean, c_scale = fit_channel_normalizer(c_train_raw)
        c_fold = {b: apply_channel_normalizer(spectrogram[b], c_mean, c_scale)
                  for b in (*train_bearings, held_out)}
        c_train_set = SequenceWindowDataset(c_fold, label_bank, train_bearings, WINDOW)
        c_eval_set = SequenceWindowDataset(c_fold, label_bank, [held_out], WINDOW)
        model_c = fit_model(ModelCSALCNN(WINDOW), c_train_set, epochs=epochs, batch_size=batch_size,
                            loss_name="mae", seed=SEED + 100 + fold_number)
        c_predictions[held_out] = predict_model(model_c, c_eval_set)
        c_score = _metric(label_bank[held_out], c_predictions[held_out])
        logger.info("Fold %d %s C RMSE %.6f", fold_number, held_out, c_score["rmse"])
        fold_metric_rows.extend([{"fold": fold_number, "bearing": held_out, "model": "B", **b_score},
                                 {"fold": fold_number, "bearing": held_out, "model": "C", **c_score}])
        fold_audits.append({"fold": fold_number, "held_out_bearing": held_out,
            "training_bearings": list(train_bearings), "held_out_excluded_from_fit": True,
            "B_normalizer_training_bearings": list(train_bearings), "C_normalizer_training_bearings": list(train_bearings),
            "feature_selection": "none", "tuning": "none", "final_test_read": False,
            "B_normalizer_mean": b_mean.tolist(), "B_normalizer_scale": b_scale.tolist(),
            "C_normalizer_mean": c_mean.tolist(), "C_normalizer_scale": c_scale.tolist()})
        del model_c, c_train_set, c_eval_set, c_fold, c_train_raw
        gc.collect()

    # Join immutable prior LOBO predictions by bearing/snapshot; refuse mismatched truth or folds.
    joined: list[dict[str, Any]] = []
    for fold_number, (_, bearing) in enumerate(folds, 1):
        for index, y_true in enumerate(label_bank[bearing], 1):
            key = (bearing, index)
            prior_b = base_map[key]
            prior_model_a = a_map[key]
            if not math.isclose(float(prior_b["y_true"]), float(y_true), abs_tol=1e-7):
                raise RuntimeError(f"current life-fraction label differs from saved R0-R2 label at {key}")
            if not math.isclose(float(prior_model_a["y_true"]), float(y_true), abs_tol=1e-7):
                raise RuntimeError(f"current life-fraction label differs from saved A/A+I1 label at {key}")
            joined.append({"fold": fold_number, "bearing": bearing, "snapshot_index": index,
                "elapsed_seconds": float(elapsed_bank[bearing][index - 1]), "y_true": float(y_true),
                "R0_prediction": float(prior_b["R0_prediction"]), "R1_prediction": float(prior_b["R1_prediction"]),
                "R2_prediction": float(prior_b["R2_prediction"]), "A_prediction": float(prior_model_a["A_prediction"]),
                "A+I1_prediction": float(prior_model_a["A+I1_prediction"]),
                "B_prediction": float(b_predictions[bearing][index - 1]),
                "C_prediction": float(c_predictions[bearing][index - 1])})
    if len(joined) != len(expected_keys) or len({(r["bearing"], r["snapshot_index"]) for r in joined}) != len(joined):
        raise RuntimeError("joined prediction table is incomplete or contains duplicate samples")

    per_bearing = {}
    for bearing in LEARNING_BEARINGS:
        rows = [r for r in joined if r["bearing"] == bearing]
        per_bearing[bearing] = {model: _metric(np.asarray([r["y_true"] for r in rows]),
            np.asarray([r[f"{model}_prediction"] for r in rows])) for model in MODEL_NAMES}
    macro = {model: {key: float(np.mean([per_bearing[b][model][key] for b in LEARNING_BEARINGS]))
        for key in ("rmse", "mae", "mse", "median_absolute_error", "max_absolute_error",
                    "mean_error_prediction_minus_truth")} for model in MODEL_NAMES}
    truth_all = np.asarray([r["y_true"] for r in joined])
    pooled = {model: _metric(truth_all, np.asarray([r[f"{model}_prediction"] for r in joined]))
              for model in MODEL_NAMES}
    all_fold_metrics = []
    for fold_number, (_, bearing) in enumerate(folds, 1):
        rows = [r for r in joined if r["bearing"] == bearing]
        all_fold_metrics.extend({"fold": fold_number, "held_out_bearing": bearing, "model": model,
            **_metric(np.asarray([r["y_true"] for r in rows]),
                      np.asarray([r[f"{model}_prediction"] for r in rows]))} for model in MODEL_NAMES)
    comparison = {"run_id": run_id, "status": "completed", "primary_metric": "unweighted bearing-macro RMSE",
        "validation_snapshots": len(joined), "development_bearings": list(LEARNING_BEARINGS),
        "macro_bearing_metrics": macro, "pooled_snapshot_metrics": pooled,
        "per_bearing": per_bearing, "per_fold": all_fold_metrics,
        "final_test_accessed": False,
        "comparison_source_runs": {"R0-R2": prior_base["run_id"], "A-A+I1": prior_a["run_id"], "B-C": run_id}}
    (run_dir / "metrics.json").write_text(json.dumps(comparison, indent=2) + "\n", encoding="utf-8")
    (run_dir / "leakage_audit.json").write_text(json.dumps({"checks_passed": True, "final_test_accessed": False,
        "final_test_bearings_used": [], "all_models_use_same_six_outer_folds": True,
        "folds": fold_audits, "preprocessing_fit_scope": "five training bearings of each outer fold",
        "no_hyperparameter_tuning": True, "prior_prediction_key_and_label_checks": "passed"}, indent=2) + "\n", encoding="utf-8")
    (run_dir / "approximation_notes.json").write_text(json.dumps({"B": config["B"], "C": config["C"]}, indent=2) + "\n", encoding="utf-8")

    joined_fields = ["fold", "bearing", "snapshot_index", "elapsed_seconds", "y_true",
                     *[f"{m}_prediction" for m in MODEL_NAMES]]
    with (run_dir / "complete_development_predictions.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=joined_fields); writer.writeheader(); writer.writerows(joined)
    with (run_dir / "predictions_bc.csv").open("w", encoding="utf-8", newline="") as stream:
        fields = ["fold", "bearing", "snapshot_index", "elapsed_seconds", "y_true", "B_prediction", "C_prediction"]
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader()
        writer.writerows([{field: row[field] for field in fields} for row in joined])
    with (run_dir / "development_comparison.csv").open("w", encoding="utf-8", newline="") as stream:
        fields = ["model", "bearing_macro_rmse", "bearing_macro_mae", "pooled_rmse", "pooled_mae",
                  "pooled_mse", "pooled_median_absolute_error", "pooled_max_absolute_error",
                  "pooled_mean_error_prediction_minus_truth", "pooled_r2_score"]
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader()
        for model in MODEL_NAMES:
            writer.writerow({"model": model, "bearing_macro_rmse": macro[model]["rmse"],
                "bearing_macro_mae": macro[model]["mae"], "pooled_rmse": pooled[model]["rmse"],
                "pooled_mae": pooled[model]["mae"], "pooled_mse": pooled[model]["mse"],
                "pooled_median_absolute_error": pooled[model]["median_absolute_error"],
                "pooled_max_absolute_error": pooled[model]["max_absolute_error"],
                "pooled_mean_error_prediction_minus_truth": pooled[model]["mean_error_prediction_minus_truth"],
                "pooled_r2_score": pooled[model]["r2_score"]})
    with (run_dir / "per_fold_metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        fields = ["fold", "held_out_bearing", "model", "n_snapshots", "rmse", "mae", "mse",
                  "median_absolute_error", "max_absolute_error", "mean_error_prediction_minus_truth", "r2_score"]
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader(); writer.writerows(all_fold_metrics)
    with (run_dir / "per_bearing_metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        fields = ["bearing", "model", "n_snapshots", "rmse", "mae", "mse", "median_absolute_error",
                  "max_absolute_error", "mean_error_prediction_minus_truth", "r2_score"]
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader()
        writer.writerows({"bearing": bearing, "model": model, **score}
                         for bearing in LEARNING_BEARINGS for model, score in per_bearing[bearing].items())
    figure_dir = figures_root / run_id
    comparison["plots"] = _comparison_plots(figure_dir, run_id, joined, macro)
    (run_dir / "metrics.json").write_text(json.dumps(comparison, indent=2) + "\n", encoding="utf-8")
    _write_summary(run_dir / "summary.md", comparison, config)
    logger.info("Complete comparison: %s", " | ".join(f"{m} macro-RMSE={macro[m]['rmse']:.6f}" for m in MODEL_NAMES))
    logger.info("Saved complete seven-model comparison in %s", run_dir)
    return run_dir


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=Path("phm-ieee-2012-data-challenge-dataset-master"))
    parser.add_argument("--results-root", type=Path, default=Path("experiment_results"))
    parser.add_argument("--logs-root", type=Path, default=Path("logs"))
    parser.add_argument("--figures-root", type=Path, default=Path("figures"))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    output = run(args.dataset_root, args.results_root, args.logs_root, args.figures_root,
                 epochs=args.epochs, batch_size=args.batch_size)
    print(f"Completed B/C development evaluation and seven-model comparison: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
