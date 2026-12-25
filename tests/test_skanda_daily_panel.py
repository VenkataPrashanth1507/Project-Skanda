import unittest
import pandas as pd
from pathlib import Path

class DailyPanelContractTests(unittest.TestCase):
    def test_model_targets_are_five_session_specific(self):
        source=Path(__file__).resolve().parents[1]/"scripts"/"build_skanda_panel.py"
        text=source.read_text(encoding="utf-8")
        self.assertIn('FWD{h}_CLOSE_TO_CLOSE',text)
        self.assertIn('for h in (1,5,10,20)',text)
    def test_panel_never_self_certifies_corporate_action_coverage(self):
        source=Path(__file__).resolve().parents[1]/"scripts"/"build_skanda_panel.py"
        text=source.read_text(encoding="utf-8")
        self.assertIn('d["CORPORATE_ACTION_ADJUSTED"]=True',text)
        self.assertIn('d["CORPORATE_ACTION_COVERAGE_VERIFIED"]=ca_provider_coverage_complete',text)

if __name__=="__main__":
    unittest.main()
