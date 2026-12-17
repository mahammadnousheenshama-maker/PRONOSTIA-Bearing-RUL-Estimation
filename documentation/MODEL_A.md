# Model A and A+I1: implementation notes

## Research basis

Model A follows the colloquium's approximation of Fu et al. (2025): wavelet threshold denoising, EMD-based time/frequency/time-frequency features, a temporal sparse denoising autoencoder (TSDAE) feature ranker, and a parallel multiscale-transformer plus TCN-LSTM-attention regressor. The published paper describes TSDAE feature ranking followed by XGBoost/grid search for subsets, and Pathformer-TCLSTM prediction. This project does not claim exact reproduction.

## Signal processing and features

For each snapshot and each vibration channel, the implementation applies db4 wavelet decomposition at level 4, soft threshold 0.05, then EMD. It retains up to five IMF slots (zero-padded if EMD returns fewer, extra modes ignored). Each IMF contributes 21 time-domain, 8 frequency-domain, and 8 wavelet time-frequency features: 185 values per channel, 370 values across the two PRONOSTIA acceleration channels. Temperature is not used.

Several feature names in the paper do not define a unique mathematical formula. The implementation uses explicit conventional formulas (for example, Pearson/excess kurtosis, spectral centroid, max-to-RMS, and max-to-absolute-mean ratios); these choices are encoded in `src/fu_features.py`. Frequency features use the one-sided FFT magnitude spectrum with DC omitted. Time-frequency statistics use concatenated db4 level-4 wavelet coefficients.

## Fold-local selection and regression

Each outer fold uses the same five training bearings and one held-out bearing as R0/R1/R2. A StandardScaler is fitted only to the five training bearings. A temporal denoising autoencoder with causal attention is trained on windows from those bearings, and input-feature strength is ranked by summed absolute encoder weights. The fixed top 30 ranked raw features are shared between A and A+I1 within that fold.

The paper's XGBoost/grid-search subset scoring is omitted because XGBoost was previously deferred and no XGBoost installation is needed for this approximation. A fixed top-30 rank is used; there is no feature-count tuning. This is a material methodological limitation.

The predictor consumes 10-snapshot windows. Its global branch approximates Pathformer's multi-scale transformer blocks with three causal multiscale-convolution/Transformer blocks. The parallel local/long-range branch uses two causal TCN blocks, an LSTM and temporal attention. The branches are fused into a life-fraction output. Fixed project settings are width 32, LSTM hidden width 16, dropout 0.2, Adam at 0.001, L1 weight 1e-6 and 20 epochs. The published paper uses its own larger architecture and settings (including 50 epochs); these project settings are not copied exactly, and there is no nested hyperparameter search.

The paper's PHM2012 experiments describe horizontal-direction results. This implementation uses both recorded vibration channels to match the project's established two-channel pipeline. This is another explicit adaptation.

## A+I1 causal augmentation

For the same 30 selected base features, each bearing gets three current/past-only signals per feature:

- `r_t = f_t / (|b_t| + 1e-8)`, with `b_t` the median of the bearing's first `min(t, 50)` observed values.
- `m_t = max_{s<=t} median(r_max(1,s-9)...r_s)`, a running maximum of trailing 10-point medians.
- `log(1 + t*c_t)`, where `c_t = (1/t) sum_{s<=t} max(0, log(|r_s| + 1e-8))`.

These are appended to the selected raw features. Tests alter future rows and confirm earlier I1 values, windows, and model outputs remain unchanged. I1 transforms are computed separately within each trajectory; no completed length enters them.

## Evaluation protocol and hypothesis

The primary comparison is the unweighted bearing-macro RMSE over the six LOBO held-out bearings. Pooled snapshot RMSE, MAE, MSE, median/max absolute error, mean signed error, and R2 are also recorded. The paired bootstrap resamples the six bearing-level A and A+I1 RMSE pairs 10,000 times (seed 42) and reports a 95% percentile interval for relative macro-RMSE improvement.

The LOBO portion of the hypothesis passes only if A+I1 improves macro RMSE by at least 10% and the paired interval's lower bound is above zero. The colloquium's final-test conditions (improvement on at least 9 of 11 final bearings and no reduction in challenge score) are explicitly not evaluated in this development-only phase. The final 11 test bearings are not read, selected, tuned or scored.

## Reproducibility

`src/run_model_a_experiments.py` writes one unique result folder and matching log/figure folder. It records fixed settings, fold assignments, feature selection, predictions, metrics, and an isolation audit. No models B or C are implemented here.

Reference: [Fu et al. (2025), *Bearing Remaining Useful Life Prediction based on TSDAE and Pathformer-TCLSTM*](https://doi.org/10.36001/ijphm.2025.v16i2.4297).
