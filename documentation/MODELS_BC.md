# Models B and C: development approximations

This document records the implementations used for the six-fold, development-only
experiments. Neither implementation is an exact reproduction of its cited paper.

## Shared evaluation safeguards

- The scripts enumerate acceleration snapshots only from the six `Learning_set`
  bearings and use the same six leave-one-bearing-out (LOBO) folds as R0/R1/R2
  and A/A+I1. No path below `Test_set` or `Full_Test_Set` is opened.
- Labels are the approved offline life fractions `y_t = (T - t) / (T - 1)`.
  The completed length `T` is used only for labels and scoring, never as an input.
- Each input window contains the current snapshot and up to nine earlier
  snapshots from the same bearing. At the beginning of a trajectory, padding
  repeats its first observed snapshot. No later snapshot enters an earlier row.
- Each outer fold fits channel means and scales using its five training bearings
  only. There is no feature-selection step or hyperparameter search for B/C.
- Training settings are fixed before evaluation. Final-test bearings are not used
  for training, preprocessing, selection, tuning, or development metrics.

## Model B — Zhou et al. (2020) inspired ConvLSTM

The colloquium design points to Zhou et al.'s embedded-convolution LSTM (ECLSTM)
remaining-life framework. The implementation uses the same broad idea of
combining one-dimensional convolutional processing with recurrent degradation
history. It block-averages each 2,560-value acceleration channel to 256 values,
applies two stride-2 Conv1D layers (4 and 8 channels), then processes the
ten-snapshot sequence with two stacked 8-channel ConvLSTM1D cells and a sigmoid
regression head. The training loss is MSE with Adam, fixed learning rate 0.001,
and three epochs.

This is an approximation: the paper's specific convolution placement and gate
design are simplified to a compact custom ConvLSTM; block averaging is a fixed
implementation choice; and the paper's hyperparameter optimization procedure is
not reproduced. No search is run, and the compact channel widths, 10-snapshot
window, three-epoch schedule, and batch size are fixed in the run configuration.

Reference: [Zhou et al. (2020), “Automatic Remaining Useful Life Estimation
Framework with Embedded Convolutional LSTM as the Backbone”](https://arxiv.org/abs/2008.03961).

## Model C — Liu et al. (2022) SAL-CNN inspired network

The implementation follows the colloquium's SAL-CNN-style design at a broad
level: each acceleration channel is transformed to a log-magnitude Hamming STFT
map; compact convolutional layers and a CBAM-style channel/spatial attention
module extract a representation; an LSTM combines the ten causal snapshot
representations; and a sigmoid head predicts life fraction. The six convolution
widths are 4, 4, 6, 6, 8 and 8, followed by a compact 32-unit LSTM. The fixed
training loss is MAE with Adam, learning rate 0.001 and three epochs.

The map uses a 256-point window, no overlap, 256-point FFT and zero boundary
padding, producing an 11-by-129 map per channel. This choice is documented
because the paper's reported STFT settings and stated map dimensions are not
fully consistent. The six convolution layers, widths, pooling/compression,
single-layer LSTM and compact hidden sizes are simplified choices. The
three-epoch schedule and batch size also differ from the paper's training
schedule. Network widths were reduced to keep CPU-only development runs
manageable. This does not claim exact SAL-CNN reproduction.

Reference: [Liu et al. (2022), “A Novel Method for Remaining Useful Life
Prediction of Rolling Bearings Based on SAL-CNN”](https://www.mdpi.com/1424-8220/22/19/7402).

## Output interpretation

The primary comparison metric is the unweighted mean of the six held-out
bearing RMSE values (bearing-macro RMSE). Pooled snapshot RMSE and MAE, plus
MSE, median and maximum absolute error, signed error, and R2, are also saved.
Because model outputs use a sigmoid, predictions lie in `[0, 1]`.

The saved comparison combines the newly computed B/C predictions with the
previous completed R0/R1/R2 and A/A+I1 LOBO predictions, after checking bearing,
snapshot-index, fold and label alignment. It is a development comparison only;
it is not a final-test score.
