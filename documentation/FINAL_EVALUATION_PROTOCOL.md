# Final evaluation protocol for review

**Status: protocol prepared; final-test files have not been opened and final
evaluation has not started.** A+I1 is the primary model, Model A is its paired
baseline for H1, and Model C is a secondary comparison. This protocol freezes
configurations before any access to `Test_set` or `Full_Test_Set`.

## Frozen model and preprocessing settings

The exact development-run settings and software versions are preserved in
`experiment_results/model_a_lobo_20261214T215422Z/configuration.json` and
`experiment_results/models_bc_lobo_20261214T224605Z/configuration.json`. The
final-fit settings below use those same model definitions and fixed
hyperparameters. The final fitting stage will use all six `Learning_set`
bearings; no final-test data will participate in training or preprocessing.

### Paired baseline: A

Model A uses the same feature extraction and one shared top-30 feature ranking
as A+I1. It receives only those 30 selected raw features, while A+I1 receives
the same 30 features plus their 90 causal I1 transforms. Each model gets its
own StandardScaler. Both use the same network architecture and fixed training
schedule as A+I1; both predictor fits use seed 142 so H1 compares a paired,
fixed-seed implementation. The one full-development selector uses seed 42.

### Primary: A+I1

- Input: horizontal and vertical acceleration only; each snapshot produces the
  existing 370 deterministic wavelet/EMD features (185 per channel), using
  db4, level 4, soft threshold 0.05, five EMD IMF slots, and 25.6 kHz.
- Selection: temporal sparse denoising autoencoder fit on causal windows from
  the six development bearings; fixed top 30 ranking; 8 epochs, batch 128,
  Adam at 0.001, noise standard deviation 0.05, sparsity weight 0.0001.
- I1: append the selected raw features' causal bearing-relative ratio, causal
  10-snapshot rolling median maximum, and cumulative degradation transforms;
  initial baseline window 50 and epsilon 1e-8. Each bearing's transform uses
  its own prefix through the current snapshot.
- Preprocessing: fit the selector's raw-feature StandardScaler and the final
  A+I1 input StandardScaler using all development bearings only. Save both
  scalers and the selected indices/names.
- Network: existing documented Fu-style approximation: 3 causal multiscale
  Transformer blocks, width 32, TCN dilation rates 1 and 2, LSTM hidden size
  16, dropout 0.2, 10-snapshot causal window, sigmoid life-fraction output.
- Final fit for both A and A+I1: 20 epochs, batch 128, Adam learning rate
  0.001, MSE plus L1 weight 1e-6. Fixed predictor seed 142 and selector seed
  42. No search, early stopping, or test-based changes.

### Secondary: C

- Input: two acceleration channels transformed to log-magnitude Hamming STFT
  maps of shape 11 x 129; 25.6 kHz sample rate, `nperseg=256`, no overlap,
  `nfft=256`, zero boundary and padding. Use the existing implementation.
- Network: existing documented Liu/SAL-CNN approximation: six Conv2D layers
  with widths 4, 4, 6, 6, 8, 8, channel/spatial CBAM, spatial compression,
  one-layer LSTM with hidden size 32, and sigmoid life-fraction output.
- Preprocessing: fit channel means and scales over all six development bearings
  only. Apply the fixed 10-snapshot causal window, left-padding the beginning of
  each bearing by repeating its first snapshot.
- Final fit: 3 epochs, batch 64, Adam learning rate 0.001, MAE loss, fixed seed
  142. No feature selection, search, early stopping, or test-based changes.

## Five-seed plan and fixed-seed compromise

The colloquium design calls for final retraining with five seeds. The current
project protocol instead specifies one fixed final fit for each of A, A+I1 and
C. Under the same per-fit schedule, this means one fifth as many repeated
predictor fits (an 80% reduction in repeated-fit count), at the cost of losing
the ability to estimate seed-to-seed variation or form a multi-seed ensemble.
The current schedules remain A/A+I1: 20 epochs and C: 3 epochs. The shorter C
schedule was fixed to make its compact approximation feasible on the available
CPU; it is not selected using final-test performance. One selector fit (8
epochs, seed 42) is shared by A and A+I1. Predictor seed 142 is used once for
each model; C also uses seed 142. This is a declared deviation from the
colloquium's five-seed plan, not an exact reproduction. No colloquium report or
five-seed list/aggregation rule was found in the project folder, so the precise
original seed values and whether its five fits were averaged or reported
separately cannot be verified from local project materials.

All three configurations, feature definitions, preprocessing, seeds, training
schedules, and source hashes are frozen before final-test access. The fitted
weights and scalers will be written to a new, uniquely named final-evaluation
run folder. Existing development results and logs will remain intact.

## Evaluation sequence and leakage safeguards

1. First fit the frozen A, A+I1 and C models using only `Learning_set`, then
   save their weights, scalers, shared selected features, configuration and
   source hashes.
2. Only after those artifacts are saved, load each complete trajectory from
   `Full_Test_Set`. No model fitting, feature selection, preprocessing fitting,
   hyperparameter tuning, checkpoint choice or model selection may use these
   trajectories.
3. Generate and save predictions before deriving any ground-truth labels. For
   full-trajectory metrics, use the approved life-fraction label
   `y_t = (T - t) / (T - 1)` with one-based snapshot `t`; completed length `T`
   is scoring metadata only and never a model input.
   Official challenge RUL labels are stored separately from model settings and
   are loaded only after the prediction file has been saved.
4. For the official PHM 2012 endpoint score, use the last snapshot represented
   in the truncated challenge `Test_set` as the prediction cutoff. Obtain that
   cutoff by snapshot index, and feed the model only the matching prefix of the
   complete trajectory. The challenge RUL table is scoring metadata only.
5. Before endpoint scoring, verify overlapping `Test_set` and `Full_Test_Set`
   snapshots align by bearing and snapshot index. Refuse to score if required
   files or alignment checks fail.
6. Do not select or alter models after viewing any final-test metric. Report
   A+I1 as primary, A as its H1 baseline, and C as secondary regardless of
   which scores better.

## Metrics to report

- For every full test bearing and each of A, A+I1 and C: life-fraction RMSE, MAE, MSE, median
  and maximum absolute error, signed bias, and R2.
- Across all snapshots: pooled versions of those metrics, plus the unweighted
  mean of the eleven per-bearing RMSE and MAE values. Also report each bearing
  separately so long trajectories cannot conceal poor performance on short ones.
- At the challenge cutoff, derive seconds without using the completed test
  length. Let `k` be the one-based cutoff snapshot index, `r = T-k` be the
  unknown remaining number of snapshot intervals, and `y_hat` be the predicted
  life fraction. Since the approved label is `y = r/(T-1)` and
  `T-1 = (k-1)+r`, solving gives
  `r_hat = y_hat*(k-1)/(1-y_hat)` and
  `RUL_hat_seconds = 10*r_hat`. This uses only the model prediction, known
  cutoff index, and fixed 10-second snapshot interval; it does not read or use
  actual completed `Full_Test_Set` length. If `y_hat` is exactly 1, the
  inverse has no finite value: report the estimate as undefined/saturated and
  do not clip it or invent a finite RUL. Do not use the true `T` in this
  conversion. This inverse is valid for this label definition; it is not a
  general conversion for arbitrary health scores.
- Report per-bearing challenge RUL estimate, absolute error, signed error,
  percent error and PHM challenge score for A, A+I1 and C. Aggregate
  challenge-endpoint RMSE, MAE and mean challenge score over all eleven
  bearings. The challenge score is
  `Er = 100 * (actual - predicted) / actual`; when `Er <= 0`,
  `A = exp(-ln(0.5) * Er / 5)`; when `Er > 0`,
  `A = exp(ln(0.5) * Er / 20)`. The aggregate is the mean of the eleven `A`
  values.
- As a separate sensitivity result, report endpoint errors and score using
  file-derived remaining duration from the complete trajectory. Do not label
  this alternative as the official challenge score. The complete trajectory is
  used only to establish alternate ground truth after predictions; never to
  convert `y_hat` to seconds.

## H1: A+I1 versus A

- Compute the relative bearing-macro RMSE reduction as
  `1 - mean(RMSE_AplusI1_bearing) / mean(RMSE_A_bearing)` over the same eleven
  bearings. Positive means A+I1 has lower macro RMSE.
- Count how many of the eleven bearings have strictly lower RMSE for A+I1 than
  A.
- Compute a paired percentile bootstrap 95% interval by resampling the eleven
  bearing-level `(RMSE_A, RMSE_AplusI1)` pairs 10,000 times with seed 42. The
  interval describes bearing resampling uncertainty for these fixed-seed
  models; it does not measure seed-to-seed training variation.
- Compare the official PHM challenge mean score for A+I1 against A, including
  the score difference, per-bearing paired score differences, and number of
  bearings on which A+I1 scores higher. The predefined non-decrease condition
  is A+I1's mean challenge score at least as high as A's.
- Report the complete specified success check: at least 10% bearing-macro RMSE
  reduction, paired-bootstrap lower bound above zero, lower RMSE on at least 9
  of 11 bearings, and no decrease in mean official PHM challenge score. A
  missing/non-finite challenge prediction does not satisfy the PHM condition.
- Report H1 results regardless of outcome; do not use them to change settings.

The published challenge table lists actual endpoint RULs (seconds) as follows:

| Bearing | Challenge RUL (s) | Bearing | Challenge RUL (s) |
|---|---:|---|---:|
| Bearing1_3 | 5730 | Bearing2_3 | 7530 |
| Bearing1_4 | 339 | Bearing2_4 | 1390 |
| Bearing1_5 | 1610 | Bearing2_5 | 3090 |
| Bearing1_6 | 1460 | Bearing2_6 | 1290 |
| Bearing1_7 | 7570 | Bearing2_7 | 580 |
| Bearing3_3 | 820 |  |  |

The existing project documentation records a discrepancy for Bearing1_4:
official challenge-table RUL **339 s**, versus a prior file-derived estimate of
**2,890 s**. The 2,890-second value has not been rechecked against the files in
this preparation phase. After protocol approval, calculate the file-derived
value from the full trajectory and the challenge cutoff, show both values, and
compute the official and file-derived score summaries separately.

## Pre-evaluation checks already run

- The saved A+I1 and B/C development configuration and leakage-audit files mark
  final-test access as false and list no final-test bearings used.
- The updated evaluator freezes A, A+I1 and C; Model A and A+I1 share the same
  full-development feature ranking and use matched predictor seeds.
- Prior development prediction rows were checked against the six held-out fold
  assignments; zero row/fold mismatches were found.
- The project test suite passed: 24 tests. No final-test data was opened to
  perform these checks.

Reference for the published endpoint RUL table and asymmetric PHM score:
[IEEE PHM 2012 Prognostic Challenge overview, §5.2–5.3](https://raw.githubusercontent.com/Lucky-Loek/ieee-phm-2012-data-challenge-dataset/master/IEEEPHM2012-Challenge-Details.pdf#page=8).
