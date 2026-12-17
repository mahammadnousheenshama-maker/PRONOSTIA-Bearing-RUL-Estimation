import unittest

import numpy as np
import torch

from src.fu_features import FEATURE_COUNT_PER_CHANNEL, extract_channel_features, extract_two_channel_features
from src.model_a import (FuApproxRegressor, augment_i1, causal_windows, rank_features_tsae)
from src.pronostia_pipeline import LEARNING_BEARINGS, causal_i1_features, lobo_folds


class ModelATests(unittest.TestCase):
    def test_fu_feature_dimensions_and_finite_values(self):
        t = np.arange(2560, dtype=np.float64) / 25600.0
        signal = np.sin(2 * np.pi * 1000 * t) + 0.2 * np.sin(2 * np.pi * 3000 * t)
        one = extract_channel_features(signal)
        both = extract_two_channel_features(signal, signal * 0.5)
        self.assertEqual(len(one), FEATURE_COUNT_PER_CHANNEL)
        self.assertEqual(len(one), 185)
        self.assertEqual(len(both), 370)
        self.assertTrue(np.isfinite(one).all())
        self.assertTrue(np.isfinite(both).all())

    def test_i1_transform_is_prefix_invariant(self):
        prefix = np.asarray([[1.0, 3.0], [1.5, 2.5], [2.0, 2.0], [2.5, 1.5]], dtype=np.float32)
        changed_future = prefix.copy()
        changed_future[3] = [900.0, -800.0]
        names = ["f0", "f1"]
        first, _ = augment_i1(prefix, names, [0, 1])
        second, _ = augment_i1(changed_future, names, [0, 1])
        np.testing.assert_allclose(first[:3], second[:3], rtol=0, atol=1e-6)

    def test_i1_prefix_changes_do_not_change_earlier_colloquium_features(self):
        rows_a = [{"x": float(x)} for x in [1, 2, 3, 4]]
        rows_b = [{"x": float(x)} for x in [1, 2, 3, 400]]
        a = causal_i1_features(rows_a, ["x"])
        b = causal_i1_features(rows_b, ["x"])
        self.assertEqual(a[:3], b[:3])

    def test_windows_only_contain_current_and_past(self):
        values = np.arange(18, dtype=np.float32).reshape(9, 2)
        changed = values.copy()
        changed[6:] = 9999
        original_windows = causal_windows(values, window=4)
        changed_windows = causal_windows(changed, window=4)
        np.testing.assert_array_equal(original_windows[:6], changed_windows[:6])

    def test_network_forward_is_finite_and_prefix_invariant(self):
        torch.manual_seed(3)
        model = FuApproxRegressor(feature_count=5).eval()
        values = np.arange(36, dtype=np.float32).reshape(9, 4)[:, :]
        values = np.concatenate((values, values[:, :1]), axis=1)
        changed = values.copy()
        changed[6:] *= -100
        original = model(torch.from_numpy(causal_windows(values, 4))).detach().numpy()
        altered = model(torch.from_numpy(causal_windows(changed, 4))).detach().numpy()
        self.assertEqual(original.shape, (9,))
        self.assertTrue(np.isfinite(original).all())
        np.testing.assert_allclose(original[:6], altered[:6], rtol=0, atol=1e-6)

    def test_tsae_selector_returns_fold_local_top_k_ranking(self):
        rng = np.random.default_rng(7)
        windows = rng.normal(size=(12, 4, 6)).astype(np.float32)
        selected, ranking = rank_features_tsae(windows, top_k=3, seed=7, epochs=1, batch_size=4)
        self.assertEqual(len(selected), 3)
        self.assertEqual(len(ranking), 6)
        self.assertEqual(len(set(selected.tolist())), 3)

    def test_outer_folds_are_exactly_six_development_bearings(self):
        folds = lobo_folds()
        self.assertEqual(len(folds), 6)
        self.assertEqual({held for _, held in folds}, set(LEARNING_BEARINGS))
        for train, held in folds:
            self.assertEqual(len(train), 5)
            self.assertNotIn(held, train)
            self.assertEqual(set(train) | {held}, set(LEARNING_BEARINGS))


if __name__ == "__main__":
    unittest.main()
