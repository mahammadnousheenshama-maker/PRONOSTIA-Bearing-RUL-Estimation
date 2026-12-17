import unittest

import numpy as np
import torch

from src.models_bc import (ModelBConvLSTM, ModelCSALCNN, SequenceWindowDataset,
                           apply_channel_normalizer, block_average_downsample,
                           fit_channel_normalizer, stft_map)
from src.pronostia_pipeline import LEARNING_BEARINGS, lobo_folds


class ModelsBCTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Avoid large OpenMP startup/oversubscription costs on tiny test batches.
        torch.set_num_threads(1)

    def test_fixed_representations_have_expected_shapes(self):
        signal = np.sin(np.arange(2560, dtype=np.float32) * 0.1)
        self.assertEqual(block_average_downsample(signal).shape, (256,))
        self.assertEqual(stft_map(signal).shape, (11, 129))

    def test_fold_normalizer_uses_only_supplied_bearings(self):
        train = {"a": np.ones((3, 2, 4), dtype=np.float32),
                 "b": np.full((2, 2, 4), 3.0, dtype=np.float32)}
        mean, scale = fit_channel_normalizer(train)
        # Snapshot-weighted fold mean: (3 snapshots * 1 + 2 * 3) / 5.
        np.testing.assert_allclose(mean, [1.8, 1.8])
        self.assertTrue(np.all(scale > 0))
        held = np.full((2, 2, 4), 100.0, dtype=np.float32)
        normalized = apply_channel_normalizer(held, mean, scale)
        self.assertTrue(np.all(normalized > 0))

    def test_sequence_windows_are_prefix_invariant(self):
        values = np.arange(20, dtype=np.float32).reshape(10, 2, 1)
        altered = values.copy()
        altered[7:] = -999
        labels = {"Bearing1_1": np.linspace(1, 0, len(values), dtype=np.float32)}
        a = SequenceWindowDataset({"Bearing1_1": values}, labels, ["Bearing1_1"], window=4)
        b = SequenceWindowDataset({"Bearing1_1": altered}, labels, ["Bearing1_1"], window=4)
        for index in range(7):
            np.testing.assert_array_equal(a[index][0].numpy(), b[index][0].numpy())

    def test_models_accept_expected_batch_shapes_and_return_finite_predictions(self):
        torch.manual_seed(9)
        model_b = ModelBConvLSTM(window=3).eval()
        pred_b = model_b(torch.zeros(2, 3, 2, 256))
        self.assertEqual(tuple(pred_b.shape), (2,))
        self.assertTrue(torch.isfinite(pred_b).all())
        model_c = ModelCSALCNN(window=3).eval()
        pred_c = model_c(torch.zeros(1, 3, 2, 11, 129))
        self.assertEqual(tuple(pred_c.shape), (1,))
        self.assertTrue(torch.isfinite(pred_c).all())

    def test_same_six_learning_bearing_lobo_folds(self):
        folds = lobo_folds()
        self.assertEqual(len(folds), 6)
        self.assertEqual(tuple(held for _, held in folds), LEARNING_BEARINGS)
        for train, held in folds:
            self.assertEqual(len(train), 5)
            self.assertNotIn(held, train)
            self.assertEqual(set(train) | {held}, set(LEARNING_BEARINGS))


if __name__ == "__main__":
    unittest.main()
