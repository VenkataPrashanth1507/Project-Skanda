from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from collect_upstox_corporate_actions import normalize_event


ISIN = "INE002A01018"


class UpstoxCorporateActionNormalizationTests(unittest.TestCase):
    def test_bonus_ratio_string_is_not_guessed(self):
        event = {
            "name": "Bonus",
            "expiry_date": "14 Aug 2025",
            "ratio": "1:1",
            "event_details": [{"name": "Details", "value": "Bonus issue in ratio 1:1"}],
        }
        normalized = normalize_event(ISIN, event, 0)
        self.assertEqual(normalized["event_type"], "bonus")
        self.assertEqual(normalized["normalization_status"], "unverified")
        self.assertIn("not guessed", normalized["normalization_reason"])

    def test_bonus_with_explicit_share_counts_is_normalized(self):
        event = {
            "name": "Bonus",
            "expiry_date": "14 Aug 2025",
            "ratio": "1:1",
            "event_details": [
                {"name": "Old Shares", "value": "1"},
                {"name": "Bonus Shares", "value": "1"},
            ],
        }
        normalized = normalize_event(ISIN, event, 1)
        self.assertEqual(normalized["normalization_status"], "verified")
        self.assertEqual(normalized["old_shares"], 1)
        self.assertEqual(normalized["new_shares"], 1)
        self.assertEqual(normalized["ratio_semantics"], "normalized_old_to_new")

    def test_dividend_uses_provider_amount_and_ex_date(self):
        event = {
            "name": "Dividend",
            "expiry_date": "14 Aug 2025",
            "amount": 5.5,
            "event_details": [],
        }
        normalized = normalize_event(ISIN, event, 2)
        self.assertEqual(normalized["normalization_status"], "verified")
        self.assertEqual(normalized["event_type"], "dividend")
        self.assertEqual(normalized["cash_amount_per_share"], 5.5)
        self.assertEqual(normalized["ex_date"], "2025-08-14")

    def test_unsupported_event_is_not_silently_accepted(self):
        event = {"name": "Demerger", "expiry_date": "14 Aug 2025", "event_details": []}
        normalized = normalize_event(ISIN, event, 3)
        self.assertEqual(normalized["event_type"], "unsupported")
        self.assertEqual(normalized["normalization_status"], "unverified")


if __name__ == "__main__":
    unittest.main()
