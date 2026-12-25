from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from corporate_action_engine import build_adjustment_decisions, apply_adjustments, split_price_continuity_ok


ISIN = "INE002A01018"


class CorporateActionEngineTests(unittest.TestCase):
    def verified(self, kind, **extra):
        return {
            "isin": ISIN, "ex_date": "2026-01-06", "event_type": kind,
            "source_status": "independently_verified", "source_ids": ["nse:filing:123"],
            "ratio_semantics": "normalized_old_to_new", **extra,
        }

    def test_bonus_1_for_1_factor_and_volume_reciprocal(self):
        decisions = build_adjustment_decisions(
            [self.verified("bonus", old_shares=1, new_shares=1)],
            {(ISIN, "2026-01-06"): 100},
        )
        self.assertEqual(decisions[0].status, "verified")
        self.assertAlmostEqual(decisions[0].price_factor, 0.5)
        self.assertAlmostEqual(decisions[0].volume_factor, 2.0)

    def test_split_5_for_1_uses_explicit_total_new_shares(self):
        decisions = build_adjustment_decisions(
            [self.verified("split", old_shares=1, new_shares=5)],
            {(ISIN, "2026-01-06"): 500},
        )
        self.assertAlmostEqual(decisions[0].price_factor, 0.2)
        self.assertAlmostEqual(decisions[0].volume_factor, 5.0)

    def test_dividend_total_return_factor(self):
        decisions = build_adjustment_decisions(
            [self.verified("dividend", cash_amount_per_share=5)],
            {(ISIN, "2026-01-06"): 100},
        )
        self.assertAlmostEqual(decisions[0].price_factor, 0.95)
        self.assertIsNone(decisions[0].volume_factor)

    def test_rights_terp_factor(self):
        decisions = build_adjustment_decisions(
            [self.verified("rights", old_shares=2, new_shares=1, subscription_price=60)],
            {(ISIN, "2026-01-06"): 100},
        )
        self.assertAlmostEqual(decisions[0].price_factor, 260 / 300)
        self.assertAlmostEqual(decisions[0].volume_factor, 1.5)

    def test_split_provider_adjustment_continuity_check(self):
        self.assertTrue(split_price_continuity_ok(100.0, 98.0))
        self.assertFalse(split_price_continuity_ok(100.0, 20.0))
        self.assertFalse(split_price_continuity_ok(100.0, 500.0))
        self.assertFalse(split_price_continuity_ok(None, 100.0))

    def test_upstox_official_api_provenance_is_accepted_with_explicit_terms(self):
        event = {
            "isin": ISIN, "ex_date": "2026-01-06", "event_type": "split",
            "source_status": "upstox_official_api_verified",
            "source_ids": ["upstox:corporate-actions:INE002A01018:0"],
            "ratio_semantics": "normalized_old_to_new",
            "old_shares": 1, "new_shares": 5,
        }
        decision = build_adjustment_decisions([event], {(ISIN, "2026-01-06"): 500})[0]
        self.assertEqual(decision.status, "verified")
        self.assertAlmostEqual(decision.price_factor, 0.2)

    def test_unverified_ratio_never_adjusts(self):
        event = self.verified("split", old_shares=1, new_shares=5)
        event["ratio_semantics"] = "unknown"
        decision = build_adjustment_decisions([event], {(ISIN, "2026-01-06"): 500})[0]
        self.assertEqual(decision.status, "unverified")
        self.assertIsNone(decision.price_factor)

    def test_adjustment_only_changes_pre_ex_date_and_preserves_input(self):
        frame = pd.DataFrame({
            "ISIN": [ISIN, ISIN], "DATE": ["2026-01-05", "2026-01-06"],
            "OPEN": [100, 50], "HIGH": [105, 55], "LOW": [95, 48],
            "CLOSE": [100, 52], "VOLUME": [1000, 2000],
        })
        decision = build_adjustment_decisions(
            [self.verified("bonus", old_shares=1, new_shares=1)],
            {(ISIN, "2026-01-06"): 100},
        )[0]
        adjusted = apply_adjustments(frame, [decision])
        self.assertEqual(frame.loc[0, "CLOSE"], 100)
        self.assertEqual(adjusted.loc[0, "CLOSE"], 50)
        self.assertEqual(adjusted.loc[0, "VOLUME"], 2000)
        self.assertEqual(adjusted.loc[1, "CLOSE"], 52)
        self.assertEqual(adjusted.loc[1, "VOLUME"], 2000)

    def test_dividends_are_not_applied_to_price_only_series(self):
        frame = pd.DataFrame({
            "ISIN": [ISIN], "DATE": ["2026-01-05"], "OPEN": [100],
            "HIGH": [101], "LOW": [99], "CLOSE": [100], "VOLUME": [1000],
        })
        decision = build_adjustment_decisions(
            [self.verified("dividend", cash_amount_per_share=5)],
            {(ISIN, "2026-01-06"): 100},
        )[0]
        price_only = apply_adjustments(frame, [decision])
        total_return = apply_adjustments(frame, [decision], include_dividends=True)
        self.assertEqual(price_only.loc[0, "CLOSE"], 100)
        self.assertAlmostEqual(total_return.loc[0, "CLOSE"], 95)


if __name__ == "__main__":
    unittest.main()
