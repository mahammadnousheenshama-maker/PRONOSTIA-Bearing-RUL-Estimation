import json
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
import run_final_evaluation as final_eval


class FinalEvaluationProtocolTests(unittest.TestCase):
    def test_frozen_configuration_selects_only_approved_models_and_ruls(self):
        path = PROJECT_ROOT / "experiment_results" / "final_evaluation_freeze_20261215" / "frozen_configuration.json"
        config = json.loads(path.read_text(encoding="utf-8"))
        final_eval._verify_frozen_configuration(config)
        self.assertEqual(config["primary_model"], "A+I1")
        self.assertEqual(config["paired_h1_baseline"], "A")
        self.assertEqual(config["secondary_model"], "C")
        self.assertEqual(config["A"]["training"]["seed"], config["A+I1"]["training"]["seed"])
        self.assertFalse(config["final_test_accessed_during_preparation"])
        self.assertNotIn("official_challenge_rul_seconds", config)
        truth = json.loads((path.parent / "challenge_rul_truth.json").read_text(encoding="utf-8"))
        self.assertEqual(truth["actual_rul_seconds"]["Bearing1_4"], 339)

    def test_life_fraction_to_seconds_inverts_approved_label(self):
        # T=101, k=51 gives y=(101-51)/(101-1)=0.5 and 50 snapshots remain.
        seconds = final_eval._life_fraction_to_rul_seconds(0.5, 51)
        self.assertAlmostEqual(seconds, 500.0)
        self.assertIsNone(final_eval._life_fraction_to_rul_seconds(1.0, 51))

    def test_prediction_validity_counts_range_violations_and_saturation_without_clipping(self):
        predictions = {"Bearing1_1": {"A": [-0.1, 0.4, 1.0, 1.2, float("nan")]}}
        audit = final_eval._prediction_validity(predictions, ("A",))["A"]
        self.assertEqual(audit["invalid_out_of_range_count"], 2)
        self.assertEqual(audit["nonfinite_count"], 1)
        self.assertEqual(audit["invalid_total_count"], 3)
        self.assertEqual(audit["saturated_equal_one_count"], 1)
        self.assertFalse(audit["predictions_clipped"])

    def test_challenge_score_has_asymmetric_early_and_late_penalties(self):
        # 10% late: 0.25; 20% early: 0.5 under the PHM 2012 rule.
        self.assertAlmostEqual(final_eval._challenge_score(100.0, 110.0), 0.25)
        self.assertAlmostEqual(final_eval._challenge_score(100.0, 80.0), 0.5)
        self.assertIsNone(final_eval._challenge_score(0.0, 10.0))

    def test_paired_h1_summary_uses_bearings_and_paired_scores(self):
        summary = final_eval._paired_bootstrap_relative_reduction(
            [1.0] * 11, [0.8] * 11, [0.5] * 11, [0.6] * 11, replicates=100)
        self.assertAlmostEqual(summary["relative_bearing_macro_rmse_reduction"], 0.2)
        self.assertEqual(summary["bearings_improved_rmse"], 11)
        self.assertEqual(summary["bearings_improved_phm_score"], 11)
        self.assertAlmostEqual(summary["official_phm_mean_score_difference_AplusI1_minus_A"], 0.1)


if __name__ == "__main__":
    unittest.main()
