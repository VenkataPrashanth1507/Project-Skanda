import unittest
import pandas as pd
from pathlib import Path

class DailyPanelContractTests(unittest.TestCase):
    def test_model_targets_are_five_session_specific(self):
        source=Path(__file__).resolve().parents[1]/"scripts"/"build_skanda_panel.py"
        text=source.read_text(encoding="utf-8")
        self.assertIn('FWD{h}_CLOSE_TO_CLOSE',text)
        self.assertIn('FWD5_OPEN_TO_CLOSE',text)
        self.assertIn('pit.drop(columns=["DATE","SYMBOL","SERIES","UPSTOX_ISIN"])',text)
        self.assertNotIn('if not manifest.get("complete")',text)
        self.assertIn('no point-in-time eligible NSE Small/Mid rows',text)
        self.assertIn('no securities remain after unresolved corporate-action',text)
        self.assertIn('universe_coverage_verified',text)
        self.assertIn('g.close.shift(-5)/g.open.shift(-1)-1',text)
        self.assertIn('for h in (1,5,10,20)',text)
        self.assertIn('window_end - pd.DateOffset(years=2)',text)
    def test_panel_separates_provider_coverage_from_historical_scope(self):
        source=Path(__file__).resolve().parents[1]/"scripts"/"build_skanda_panel.py"
        text=source.read_text(encoding="utf-8")
        self.assertIn('d["CORPORATE_ACTION_ADJUSTED"]=True',text)
        self.assertIn('d["CORPORATE_ACTION_COVERAGE_VERIFIED"]=ca_provider_coverage_complete',text)
        self.assertIn('d["CORPORATE_ACTION_HISTORICAL_SCOPE_CONFIRMED"]=ca_historical_scope_confirmed',text)
        self.assertIn('split_price_continuity_ok',text)
        self.assertIn('rights_event_isins=',text)
        self.assertIn('bonus_event_isins=',text)

if __name__=="__main__":
    unittest.main()
