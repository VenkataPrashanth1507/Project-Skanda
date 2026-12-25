from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from point_in_time_universe import reconstruct_point_in_time_universe


def snapshot(snapshot_id, start, end, rows):
    return {
        "snapshot_id": snapshot_id,
        "valid_from_conservative": start,
        "valid_to": end,
        "rows": rows,
    }


class PointInTimeUniverseTests(unittest.TestCase):
    def setUp(self):
        self.snapshots = [
            snapshot("H1", "2025-01-06", "2025-06-30", [
                {"isin": "INE000A01011", "nse_symbol": "ALPHA", "category": "Small Cap"},
                {"isin": "INE000B01011", "nse_symbol": "BETA", "category": "Large Cap"},
                {"isin": "INE000C01011", "nse_symbol": "DUP", "category": "Small Cap"},
                {"isin": "INE000D01011", "nse_symbol": "DUP", "category": "Mid Cap"},
            ]),
            snapshot("H2", "2025-07-06", "2025-12-31", [
                {"isin": "INE000A01011", "nse_symbol": "ALPHA", "category": "Mid Cap"},
            ]),
        ]

    def test_exact_symbol_maps_to_isin_and_category_for_its_historical_interval(self):
        source = pd.DataFrame([
            {"DATE": "2025-02-03", "SYMBOL": "ALPHA", "SERIES": "EQ"},
            {"DATE": "2025-08-04", "SYMBOL": "ALPHA", "SERIES": "EQ"},
        ])
        result, meta = reconstruct_point_in_time_universe(source, self.snapshots)
        self.assertEqual(result["ISIN"].tolist(), ["INE000A01011", "INE000A01011"])
        self.assertEqual(result["MARKET_CAP_CLASS"].tolist(), ["Small Cap", "Mid Cap"])
        self.assertEqual(result["PIT_SNAPSHOT_ID"].tolist(), ["H1", "H2"])
        self.assertTrue(result["PIT_ELIGIBLE"].all())
        self.assertEqual(meta["rows_small_mid_eq_eligible"], 2)

    def test_upstox_isin_is_authoritative_when_ticker_changed_or_ambiguous(self):
        source = pd.DataFrame([
            {"DATE": "2025-02-03", "SYMBOL": "RENAMED", "SERIES": "EQ", "UPSTOX_ISIN": "INE000A01011"},
            {"DATE": "2025-02-03", "SYMBOL": "DUP", "SERIES": "EQ", "UPSTOX_ISIN": "INE000A01011"},
        ])
        result, _ = reconstruct_point_in_time_universe(source, self.snapshots)
        self.assertEqual(result["ISIN"].tolist(), ["INE000A01011", "INE000A01011"])
        self.assertEqual(result["PIT_MAPPING_STATUS"].tolist(), ["verified_small_mid_eq", "verified_small_mid_eq"])
        self.assertEqual(result["PIT_IDENTITY_METHOD"].tolist(), ["upstox_isin", "upstox_isin"])
        self.assertTrue(result["PIT_ELIGIBLE"].all())

    def test_transition_days_remain_unclassified(self):
        source = pd.DataFrame([
            {"DATE": "2025-07-03", "SYMBOL": "ALPHA", "SERIES": "EQ"},
        ])
        result, _ = reconstruct_point_in_time_universe(source, self.snapshots)
        self.assertEqual(result.iloc[0]["PIT_MAPPING_STATUS"], "no_valid_snapshot")
        self.assertFalse(bool(result.iloc[0]["PIT_ELIGIBLE"]))

    def test_ambiguous_symbol_is_never_assigned_an_isin(self):
        source = pd.DataFrame([
            {"DATE": "2025-03-03", "SYMBOL": "DUP", "SERIES": "EQ"},
        ])
        result, _ = reconstruct_point_in_time_universe(source, self.snapshots)
        self.assertEqual(result.iloc[0]["PIT_MAPPING_STATUS"], "ambiguous_identity_mapping")
        self.assertTrue(pd.isna(result.iloc[0]["ISIN"]))
        self.assertFalse(bool(result.iloc[0]["PIT_ELIGIBLE"]))

    def test_large_cap_and_non_eq_rows_are_not_eligible(self):
        source = pd.DataFrame([
            {"DATE": "2025-03-03", "SYMBOL": "BETA", "SERIES": "EQ"},
            {"DATE": "2025-03-03", "SYMBOL": "ALPHA", "SERIES": "BZ"},
        ])
        result, _ = reconstruct_point_in_time_universe(source, self.snapshots)
        self.assertEqual(result["PIT_MAPPING_STATUS"].tolist(), ["not_small_mid_cap", "not_mainboard_eq"])
        self.assertFalse(result["PIT_ELIGIBLE"].any())

    def test_unmatched_symbol_is_not_guessed(self):
        source = pd.DataFrame([
            {"DATE": "2025-03-03", "SYMBOL": "UNKNOWN", "SERIES": "EQ"},
        ])
        result, _ = reconstruct_point_in_time_universe(source, self.snapshots)
        self.assertEqual(result.iloc[0]["PIT_MAPPING_STATUS"], "symbol_not_in_snapshot")
        self.assertTrue(pd.isna(result.iloc[0]["ISIN"]))


if __name__ == "__main__":
    unittest.main()
