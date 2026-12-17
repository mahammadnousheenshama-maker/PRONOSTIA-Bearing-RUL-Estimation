# PRONOSTIA bearing RUL project

A beginner-friendly Python project for estimating bearing remaining useful life (RUL) from FEMTO-ST PRONOSTIA. The data pipeline and development-only R0/R1/R2, Model A/A+I1, and Model B/C approximations are implemented.

## Project folders

- `src/` — Python source code for validation, data loading, manifest generation, features and reference models.
- `tests/` — small synthetic tests for the data pipeline; these do not train models.
- `dataset_audit/` — initial audit and generated Markdown/JSON validation reports.
- `experiment_results/` – stores model evaluation metrics, predictions and experiment summaries.
- `figures/` – stores plots and figures generated during experiments.
- `logs/` – stores experiment and execution logs.
- `documentation/` — data-format notes and project documentation.
- `phm-ieee-2012-data-challenge-dataset-master/` — supplied dataset. Keep this folder read-only; do not rename or reorganize its files.

## Dataset validation

The validator uses only Python's standard library. It scans every `.csv` file under the dataset root, checks its filename, delimiter, row and column counts, empty/non-numeric/non-finite values, and timestamp ordering. It also compares matching files between `Test_set` and `Full_Test_Set` using SHA-256, then checks normalized numeric rows when their bytes differ. It writes a Markdown summary and a detailed JSON report into `dataset_audit/`, choosing new filenames so it does not replace earlier reports.

Use the existing project environment from the project root:

```powershell
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe src\validate_dataset.py
```

If the dataset is stored elsewhere, pass its folder explicitly:

```powershell
.\.venv\Scripts\python.exe src\validate_dataset.py --dataset-root "D:\path\to\phm-ieee-2012-data-challenge-dataset-master"
```

The validator, loader and time-domain feature extraction use the Python standard library. Ridge model constructors need scikit-learn. The optional wavelet, EMD and neural model stages use PyWavelets, EMD-signal and torch. Install only in `.venv`; do not install packages globally. The package installation was approved separately by the project owner.

## Data pipeline

Create a deterministic manifest of the six development bearings and eleven final evaluation bearings:

```powershell
.\.venv\Scripts\python.exe src\build_manifest.py
```

It writes `dataset_audit/measurement_manifest.json` and refuses to overwrite an existing manifest. The manifest includes `Learning_set` and `Full_Test_Set`; it excludes the truncated `Test_set` view. Do not mix the eleven final-test bearings into development folds.

Run the synthetic pipeline checks:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The loader detects comma or semicolon delimiters by the expected column count. Acceleration snapshot age comes from the numbered file index (10 seconds between snapshots); the in-file sample clock is not bearing age. The last two acceleration columns are treated as horizontal and vertical signals. Temperature files, including partial recordings, can be parsed at their actual length; they are not padded and are not model predictors because `Learning_set` has no temperature recordings.

Offline labels follow the approved life-fraction formula `y_t = (T - t) / (T - 1)`, with one-based `t`. Completed trajectory length is used to create development labels and final ground-truth labels for scoring only. It is not included in feature matrices. At final-test scoring time, prediction generation must be completed before labels are read.

The causal I1 transforms use current and earlier feature values only. LOBO uses six folds, holding one `Learning_set` bearing out each time. Any preprocessing, feature selection or hyperparameter fitting must happen inside the fold using its five training bearings. R0, R1 and R2 definitions are in `src/reference_models.py`; defining them does not execute fitting.

See [`documentation/PIPELINE.md`](documentation/PIPELINE.md) for the leakage safeguards and scope.

Run the development-only R0/R1/R2 six-fold experiment after reviewing the data pipeline:

```powershell
.\.venv\Scripts\python.exe src\run_reference_experiments.py
```

The script reads only `Learning_set`, uses fixed defaults of Ridge alpha 1.0 and 10 selected R2 features, and writes a uniquely named run folder under `experiment_results/` plus a matching log under `logs/`. It records the fold assignments, per-fold/per-bearing and pooled metrics, all validation predictions, and leakage checks. It does not evaluate `Full_Test_Set`.

Run the Fu-style Model A and causal A+I1 approximation after checking `documentation/MODEL_A.md`:

```powershell
.\.venv\Scripts\python.exe src\run_model_a_experiments.py
```

This command extracts wavelet/EMD features from `Learning_set` only and evaluates the same six LOBO folds. Results, predictions and configuration are saved under a unique `experiment_results/` run folder, logs under `logs/`, and plots under `figures/`. The implementation is an approximation; details and limitations are documented in [`documentation/MODEL_A.md`](documentation/MODEL_A.md). It does not access final-test bearings.

Run the development-only Zhou-inspired Model B and Liu-inspired Model C approximations:

```powershell
.\.venv\Scripts\python.exe src\run_models_bc_experiments.py
```

The runner uses only the six `Learning_set` bearings and the same six LOBO folds. It saves B/C predictions, fold-local preprocessing details, leakage audit, logs, metrics, and plots, and combines these with the saved R0/R1/R2 and A/A+I1 predictions for a complete seven-model development comparison. The implementations are approximations, not exact reproductions; see [`documentation/MODELS_BC.md`](documentation/MODELS_BC.md). Do not use this command for final-test evaluation.

## Data handling notes

Acceleration files (`acc_#####.csv`) have six fields per row, but their delimiter can be a comma or semicolon, depending on the file. Temperature files (`temp_#####.csv`) have five fields per row, and their delimiter can also vary between comma and semicolon. The files have no header row, and temperature files can contain partial recordings with fewer rows than usual. See [`documentation/DATA_FORMAT.md`](documentation/DATA_FORMAT.md) and the original challenge documentation before assigning exact meanings to columns.

`Test_set` and `Full_Test_Set` contain overlapping bearing IDs. Keep them separate when preparing evaluation data unless the assignment instructions specify how they should be combined.

## Final evaluation results

Final evaluation was conducted on 11 held-out PRONOSTIA bearings, with 17,355 prediction snapshots for each model.

### Bearing-macro metrics

| Model | RMSE | MAE |
|---|---:|---:|
| Model A | 0.292674 | 0.232529 |
| Model A+I1 | 0.293691 | 0.241284 |
| Model C | 0.250525 | 0.204485 |

Model C achieved the lowest bearing-macro RMSE and MAE among the three evaluated models.

The proposed initial-condition improvement (A+I1) did not improve the primary bearing-macro RMSE compared with Model A on the final test set. Therefore, the predefined improvement hypothesis was not supported.

### Reproducibility

- Dataset: FEMTO-ST PRONOSTIA bearing run-to-failure dataset.
- Development evaluation: six leave-one-bearing-out folds.
- Final evaluation: eleven held-out bearings.
- Random seed: 42.
- Preprocessing and feature selection were fitted using development data.
- Final evaluation used one fitted model per solution.

The reported methods are practical approximations of the cited research architectures, not exact reproductions.

