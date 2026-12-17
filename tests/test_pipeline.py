import tempfile
import unittest
from pathlib import Path

from src.pronostia_pipeline import (Snapshot, causal_i1_features, life_fraction_labels,
                                   load_bearing, load_temperature, read_measurement,
                                   vibration_features, lobo_folds)
from src.reference_models import make_r1, make_r2


class PipelineTests(unittest.TestCase):
    def test_comma_and_semicolon_are_detected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            comma = root / "comma.csv"
            semicolon = root / "semi.csv"
            comma.write_text("1,2,3,4,0.5,-1\n", encoding="utf-8")
            semicolon.write_text("1;2;3;4;0.5;-1\n", encoding="utf-8")
            self.assertEqual(read_measurement(comma, 6), [[1, 2, 3, 4, .5, -1]])
            self.assertEqual(read_measurement(semicolon, 6), [[1, 2, 3, 4, .5, -1]])

    def test_temperature_short_recording_keeps_its_actual_rows(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "short.csv"
            path.write_text("12;5;47;9;164.63\n12;5;48;0;164.63\n", encoding="utf-8")
            self.assertEqual(len(load_temperature(path)), 2)

    def test_bad_width_and_non_numeric_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            bad = Path(temp) / "bad.csv"
            bad.write_text("1,2,3,4,5\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                read_measurement(bad, 6)
            bad.write_text("1,2,3,4,x,6\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                read_measurement(bad, 6)

    def test_labels_use_approved_one_based_formula(self):
        self.assertEqual(life_fraction_labels(4), [1.0, 2/3, 1/3, 0.0])
        with self.assertRaises(ValueError):
            life_fraction_labels(1)

    def test_features_use_last_two_acceleration_columns_and_file_index_time(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            folder = root / "Learning_set" / "Bearing1_1"
            folder.mkdir(parents=True)
            (folder / "acc_00002.csv").write_text("0,0,0,100,2,4\n0,0,0,200,4,8\n", encoding="utf-8")
            (folder / "acc_00001.csv").write_text("0,0,0,999900,1,3\n0,0,0,5,3,5\n", encoding="utf-8")
            snapshots = load_bearing(root, "Learning_set", "Bearing1_1")
            self.assertEqual([s.elapsed_seconds for s in snapshots], [0, 10])
            self.assertEqual(snapshots[0].sample_clock, (999900.0, 1000005.0))
            self.assertEqual(snapshots[0].horizontal, (1.0, 3.0))
            self.assertAlmostEqual(vibration_features(snapshots[0])["h_rms"], (5 ** .5))

    def test_i1_is_causal_and_lobo_uses_only_six_learning_bearings(self):
        rows = [{"x": 1.0}, {"x": 2.0}, {"x": 4.0}]
        base = causal_i1_features(rows, ["x"], baseline_window=2, rolling_window=2)
        changed_future = causal_i1_features(rows[:2] + [{"x": 1000.0}], ["x"], baseline_window=2, rolling_window=2)
        self.assertEqual(base[:2], changed_future[:2])
        # After the first two points the baseline remains the median of that
        # initial prefix; later large values must not move that baseline.
        prefix_baseline = causal_i1_features([{"x": 1.0}, {"x": 3.0}, {"x": 100.0}],
                                             ["x"], baseline_window=2, rolling_window=2)
        self.assertAlmostEqual(prefix_baseline[2]["x_relative"], 50.0, delta=1e-6)
        folds = lobo_folds()
        self.assertEqual(len(folds), 6)
        for training, held_out in folds:
            self.assertEqual(len(training), 5)
            self.assertNotIn(held_out, training)
            self.assertTrue(all(b.startswith("Bearing") for b in training))

    def test_ridge_constructors_keep_preprocessing_in_pipeline_without_fitting(self):
        r1 = make_r1()
        r2 = make_r2()
        self.assertEqual(len(r1.steps), 2)
        self.assertEqual(len(r2.steps), 3)
        self.assertFalse(hasattr(r1[-1], "coef_"))
        self.assertFalse(hasattr(r2[-1], "coef_"))


if __name__ == "__main__":
    unittest.main()
