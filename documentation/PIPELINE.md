# Data pipeline and experiment safeguards

## Data sources and separation

- Development data: the six bearings in `Learning_set` only.
- Validation: six leave-one-bearing-out (LOBO) folds; each fold trains on five development bearings and validates on the sixth.
- Final evaluation: the eleven complete trajectories in `Full_Test_Set`. They are excluded from fitting, feature selection and hyperparameter tuning. `Test_set` is a truncated view and is not included in the manifest.
- Temperature files are read with their actual row count. The 20 unusual partial recordings are not padded or repeated. Temperature is excluded from predictor features because no temperature measurements exist in `Learning_set`.
- Original dataset files are read only and must not be changed.

## Measurements and time

Both comma and semicolon CSV delimiters are detected from the first row and required width (six columns for acceleration, five for temperature). Acceleration's last two columns are the two vibration signals. The first four fields, including the in-record clock, are not used as vibration features. Snapshot index comes from `acc_#####.csv`; elapsed time is `(index - 1) * 10` seconds. This avoids treating the sampled clock counter and its rollovers as bearing age.

Time-domain features are computed independently for each snapshot and channel: mean, standard deviation, RMS, mean absolute value, absolute peak, peak-to-peak range, crest factor, shape factor, skewness, excess kurtosis and zero-crossing rate.

## Labels and causal features

For a completed trajectory with `T >= 2` snapshots, the offline label at one-based snapshot `t` is `y_t = (T - t) / (T - 1)`. It ranges from 1 at the first snapshot to 0 at failure. `T` is supervision metadata only: do not append it, remaining life, or any value derived from future rows to model inputs. For final-test scoring, first freeze and save predictions; only then use completed trajectory lengths to derive ground truth. Keep the Bearing1_4 challenge-table RUL (339 seconds) visible alongside the file-derived value (2,890 seconds); do not silently substitute one for the other.

The I1 transforms follow the colloquium definition for each selected feature `f`: `b_t = median(f_1...f_min(t,50))`; `r_t = f_t/(|b_t|+1e-8)`; `m_t = max_{s<=t} median(r_max(1,s-9)...r_s)`; `c_t = (1/t) sum_{s<=t} max(0, log(|r_s|+1e-8))`; emit `r_t`, `m_t`, and `log(1+t*c_t)`. The implementation only reads a prefix ending at the current snapshot, so changing later values cannot change earlier outputs.

## Reference models

- R0: mean label of the current training fold.
- R1: ridge regression on elapsed time, with standardization fit within the fold.
- R2: univariate F-score feature selection (10 features by default), standardization and ridge regression (alpha 1.0 by default), all fit within the fold. These are fixed reference settings, not tuned settings.

Constructors in `src/reference_models.py` do not train anything by themselves. `src/run_reference_experiments.py` runs the R0/R1/R2 development-only LOBO evaluation. Model A and A+I1 are implemented as explicit approximations in `src/fu_features.py`, `src/model_a.py` and `src/run_model_a_experiments.py`; see [`MODEL_A.md`](MODEL_A.md) for deviations from Fu et al. B and C have not been implemented. No literature-inspired model is claimed as an exact reproduction.

## Reproducibility

`src/build_manifest.py` creates a sorted JSON manifest and refuses to overwrite it. Keep generated manifests, reports, figures, results and logs outside the source dataset folder. Record the Python version, dependency versions, configuration, seed, fold assignment and output paths with each future experiment.
