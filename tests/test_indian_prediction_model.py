import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from indian_prediction_model import (
    FEATURES, MIN_MODEL_FEATURE_COVERAGE, ModelPolicy, _metric, cross_sectional_percentile_ensemble,
    fit_latest_ensemble, high_activity_pullback_score, release_gate,
    validate_panel, walk_forward_validate,
)


def make_panel(nd=155, ns=15):
    rng = np.random.default_rng(17)
    rows = []
    for date in pd.bdate_range("2025-01-01", periods=nd):
        for security in range(ns):
            features = {column: float(rng.normal()) for column in FEATURES}
            features.update({
                "DATE": date,
                "SYMBOL": f"S{security:03d}",
                "SERIES": "EQ",
                "ISIN": f"INE{security:09d}",
                "PIT_ELIGIBLE": True,
                "PIT_MAPPING_STATUS": "verified_small_mid_eq",
                "MARKET_CAP_CLASS": "Small Cap" if security % 2 else "Mid Cap",
                "ASSET_CLASS": "Equity",
                "CORPORATE_ACTION_ADJUSTED": True,
                "DATA_RIGHTS_VERIFIED": True,
                "DATA_RIGHTS_EVIDENCE": "SYNTHETIC-TEST-ONLY-PERMISSION",
                "FWD5_CLOSE_TO_CLOSE": (
                    0.002 * features["RET1"]
                    + 0.001 * features["REL_VOL20"]
                    + rng.normal(0, 0.02)
                ),
                "FWD5_OPEN_TO_CLOSE": (
                    0.0015 * features["RET1"]
                    + rng.normal(0, 0.02)
                ),
                "FWD5_CLOSE_TO_CLOSE": (
                    0.002 * features["RET1"]
                    + 0.001 * features["REL_VOL20"]
                    + rng.normal(0, 0.02)
                ),
            })
            rows.append(features)
    return pd.DataFrame(rows)


class ModelTests(unittest.TestCase):
    def test_fail_closed_universe(self):
        panel = make_panel(3, 3)
        panel.loc[panel.SYMBOL.eq("S000"), "SERIES"] = "BE"
        panel.loc[panel.SYMBOL.eq("S001"), "PIT_ELIGIBLE"] = False
        panel.loc[panel.SYMBOL.eq("S002"), "CORPORATE_ACTION_ADJUSTED"] = False
        self.assertTrue(validate_panel(panel).empty)

    def test_model_validator_requires_written_rights_evidence_directly(self):
        panel = make_panel(2, 3)
        panel["DATA_RIGHTS_VERIFIED"] = False
        validated = validate_panel(panel)
        self.assertTrue(validated.empty)

        panel = make_panel(2, 3)
        panel["DATA_RIGHTS_EVIDENCE"] = ""
        validated = validate_panel(panel)
        self.assertTrue(validated.empty)

        panel = make_panel(2, 3)
        panel = panel.drop(columns=["DATA_RIGHTS_VERIFIED"])
        with self.assertRaisesRegex(ValueError, "DATA_RIGHTS_VERIFIED"):
            validate_panel(panel)

    def test_model_validator_excludes_rows_below_75_percent_feature_coverage(self):
        panel = make_panel(2, 2)
        sparse_features = FEATURES[:5]
        panel.loc[panel.SYMBOL.eq("S000"), sparse_features] = np.nan
        panel.loc[panel.SYMBOL.eq("S001"), FEATURES[:4]] = np.nan

        validated = validate_panel(panel)
        self.assertEqual(set(validated.SYMBOL), {"S001"})
        sparse = validated.loc[validated.SYMBOL.eq("S001")]
        self.assertEqual(len(sparse), 2)
        self.assertTrue((sparse["MODEL_FEATURE_COVERAGE"] >= MIN_MODEL_FEATURE_COVERAGE).all())
        self.assertTrue(sparse["MODEL_FEATURE_COVERAGE_GATE_PASSED"].all())

        # Four missing features leaves 15/19 (78.9%) and remains eligible;
        # five missing leaves 14/19 (73.7%) and must be excluded.
        self.assertAlmostEqual(float(sparse["MODEL_FEATURE_COVERAGE"].iloc[0]), 15 / 19)

    def test_false_strings_are_not_truthy(self):
        panel = make_panel(2, 3)
        panel["PIT_ELIGIBLE"] = panel["PIT_ELIGIBLE"].astype("object")
        panel.loc[panel.SYMBOL.eq("S000"), "PIT_ELIGIBLE"] = "False"
        panel["CORPORATE_ACTION_ADJUSTED"] = panel["CORPORATE_ACTION_ADJUSTED"].astype("object")
        panel.loc[panel.SYMBOL.eq("S001"), "CORPORATE_ACTION_ADJUSTED"] = "false"
        validated = validate_panel(panel)
        self.assertEqual(set(validated.SYMBOL), {"S002"})

    def test_blank_or_missing_symbol_is_excluded_even_with_valid_isin(self):
        panel = make_panel(1, 4)
        panel.loc[panel.SYMBOL.eq("S000"), "SYMBOL"] = ""
        panel.loc[panel.SYMBOL.eq("S001"), "SYMBOL"] = None
        validated = validate_panel(panel)
        self.assertEqual(set(validated.SYMBOL), {"S002", "S003"})
        self.assertEqual(len(validated), 2)

    def test_unknown_boolean_string_fails_closed(self):
        panel = make_panel(1, 2)
        panel["PIT_ELIGIBLE"] = panel["PIT_ELIGIBLE"].astype("object")
        panel.loc[panel.SYMBOL.eq("S000"), "PIT_ELIGIBLE"] = "maybe"
        self.assertNotIn("S000", set(validate_panel(panel).SYMBOL))

    def test_duplicates_rejected(self):
        panel = make_panel(2, 2)
        panel = pd.concat([panel, panel.iloc[[0]]])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            validate_panel(panel)

    def test_shared_ticker_with_distinct_isin_is_allowed(self):
        panel = make_panel(2, 2)
        second_security = panel.iloc[[0]].copy()
        second_security["ISIN"] = "INE999999999"
        panel = pd.concat([panel, second_security], ignore_index=True)
        validated = validate_panel(panel)
        same_ticker_session = validated.loc[
            validated["DATE"].eq(panel.iloc[0]["DATE"])
            & validated["SYMBOL"].eq(panel.iloc[0]["SYMBOL"])
        ]
        self.assertEqual(len(same_ticker_session), 2)
        self.assertEqual(same_ticker_session["ISIN"].nunique(), 2)

    def test_top_k_metrics_have_unambiguous_names(self):
        day = pd.DataFrame({"FWD5_OPEN_TO_CLOSE": [0.10, 0.08, 0.01, -0.01]}, index=[0, 1, 2, 3])
        score = pd.Series([4.0, 3.0, 2.0, 1.0], index=day.index)
        result = _metric(day, score, 2)
        self.assertEqual(result["top_k_overlap_rate"], 1.0)
        self.assertAlmostEqual(result["mean_forward_return_pct_gross"], 9.0)
        self.assertGreaterEqual(result["ndcg_at_k"], 0.0)
        self.assertLessEqual(result["ndcg_at_k"], 1.0)
        self.assertAlmostEqual(result["top_5pct_precision_at_k"], 0.5)
        self.assertAlmostEqual(result["top_5pct_recall_at_k"], 1.0)
        self.assertAlmostEqual(result["top_1pct_recall_at_k"], 1.0)
        self.assertNotIn("precision_at_k", result)

    def test_model_ensemble_percentiles_are_computed_per_session(self):
        index = ["d1_a", "d1_b", "d2_a", "d2_b"]
        dates = pd.Series(
            pd.to_datetime(["2026-01-02", "2026-01-02", "2026-01-05", "2026-01-05"]),
            index=index,
        )
        predictions = {
            "model_a": pd.Series([10000.0, 9000.0, 1.0, 0.0], index=index),
            "model_b": pd.Series([2.0, 1.0, 20000.0, 19000.0], index=index),
        }
        result = cross_sectional_percentile_ensemble(predictions, dates)
        self.assertEqual(result.tolist(), [1.0, 0.5, 1.0, 0.5])

    def test_high_activity_pullback_ranks_each_session_independently(self):
        day = pd.DataFrame({
            "DATE": pd.to_datetime([
                "2026-01-02", "2026-01-02", "2026-01-05", "2026-01-05",
            ]),
            "RET1": [-0.02, -0.01, -0.03, -0.01],
            "RET5": [0.20, 0.10, 0.12, 0.05],
            "RET20": [0.15, 0.08, 0.11, 0.06],
            "REL_VOL20": [10.0, 5.0, 3.0, 2.5],
            "REL_TURN20": [12.0, 6.0, 4.0, 3.0],
        }, index=["d1_a", "d1_b", "d2_a", "d2_b"])
        scores = high_activity_pullback_score(day)
        self.assertEqual(scores.tolist(), [1.0, 0.5, 1.0, 0.5])

    def test_high_activity_pullback_benchmark_captures_quickheal_like_setup(self):
        day = pd.DataFrame({
            "RET1": [-0.0461, -0.02, 0.03],
            "RET5": [0.1309, 0.02, 0.08],
            "RET20": [0.086, 0.05, 0.12],
            "REL_VOL20": [26.65, 3.0, 4.0],
            "REL_TURN20": [31.34, 3.2, 5.0],
        }, index=["QUICKHEAL", "weak_trend", "positive_day"])
        scores = high_activity_pullback_score(day)
        self.assertGreater(scores["QUICKHEAL"], 0.0)
        self.assertEqual(scores["weak_trend"], 0.0)
        self.assertEqual(scores["positive_day"], 0.0)

    def test_walk_forward_is_chronological_and_benchmarked(self):
        result = walk_forward_validate(make_panel(), ModelPolicy(80, 20, 5, 5))
        self.assertEqual(result["status"], "evaluated")
        self.assertIn("ensemble", result["methods"])
        self.assertIn("high_activity_pullback", result["methods"])
        pullback = result["baseline_definitions"]["high_activity_pullback"]
        self.assertEqual(pullback["prior_session_return_max_inclusive"], 0.0)
        self.assertEqual(pullback["five_session_return_min_inclusive"], 0.05)
        self.assertEqual(pullback["relative_volume_min_inclusive"], 2.0)
        self.assertIn("research benchmark only", pullback["scope"])
        self.assertIn("beats_best_baseline_gross", result["methods"]["ensemble"])
        for split in result["splits"]:
            self.assertLess(split["train_end"], split["test_start"])

    def test_walk_forward_caps_folds_and_rolling_training_window(self):
        policy = ModelPolicy(80, 20, 5, 5, max_train_sessions=120, max_folds=6)
        result = walk_forward_validate(make_panel(800, 10), policy)
        self.assertEqual(result["status"], "evaluated")
        self.assertLessEqual(len(result["splits"]), 6)
        self.assertTrue(all(split["train_sessions"] <= 120 for split in result["splits"]))
        self.assertTrue(all(1 <= split["test_sessions"] <= 20 for split in result["splits"]))

    def test_prediction_has_no_unvalidated_probabilities(self):
        result = fit_latest_ensemble(make_panel(), ModelPolicy(80, 20, 5, 5))
        self.assertEqual(result["status"], "research_rank_only")
        self.assertIsNone(result["probabilities"])
        self.assertIsNone(result["predicted_returns"])

    def test_latest_prediction_uses_feature_only_newest_session(self):
        panel = make_panel()
        latest = panel["DATE"].max()
        panel.loc[panel["DATE"].eq(latest), "FWD5_OPEN_TO_CLOSE"] = np.nan

        result = fit_latest_ensemble(panel, ModelPolicy(80, 20, 5, 5))

        self.assertEqual(result["status"], "research_rank_only")
        self.assertEqual(result["forecast_date"], latest.strftime("%Y-%m-%d"))
        self.assertEqual(len(result["candidates"]), 5)
        self.assertIsNone(result["probabilities"])
        self.assertIsNone(result["predicted_returns"])

    def test_gate_requires_holdout_and_data_quality(self):
        result = release_gate(
            point_in_time_universe_audited=True,
            corporate_actions_adjusted=True,
            out_of_sample_sessions=100,
            beats_best_baseline=True,
            beats_best_baseline_top5pct_recall=True,
            locked_holdout_passed=True,
            data_rights_verified=True,
        )
        self.assertTrue(result["ready"])
        self.assertFalse(result["expected_returns_allowed"])
        self.assertFalse(result["probabilities_allowed"])

    def test_release_gate_blocks_without_rights_and_separates_return_and_probability_release(self):
        common = {
            "point_in_time_universe_audited": True,
            "corporate_actions_adjusted": True,
            "out_of_sample_sessions": 100,
            "beats_best_baseline": True,
            "beats_best_baseline_top5pct_recall": True,
            "locked_holdout_passed": True,
        }
        without_rights = release_gate(**common)
        self.assertFalse(without_rights["ready"])
        self.assertFalse(without_rights["expected_returns_allowed"])
        self.assertTrue(any("data-use authorisation" in r for r in without_rights["reasons"]))

        return_validated = release_gate(
            **common, data_rights_verified=True, expected_returns_validated=True
        )
        self.assertTrue(return_validated["ready"])
        self.assertTrue(return_validated["expected_returns_allowed"])
        self.assertFalse(return_validated["probabilities_allowed"])

        probabilities_calibrated = release_gate(
            **common, data_rights_verified=True,
            expected_returns_validated=True, calibrated_probabilities_passed=True
        )
        self.assertTrue(probabilities_calibrated["expected_returns_allowed"])
        self.assertTrue(probabilities_calibrated["probabilities_allowed"])


if __name__ == "__main__":
    unittest.main()
