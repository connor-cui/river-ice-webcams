# AI-assisted (Claude), 2026-11-30, see ai_log.md
"""Checks that the adopted v1 uncertainty pack matches the depth-round numbers and that the season helper runs."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import v1_uncertainty as vu  # noqa: E402


class TestV1Uncertainty(unittest.TestCase):
    def test_pack_matches_depth_round(self):
        k = vu.build()
        self.assertAlmostEqual(k["platt_slope"], 1.187, places=3)
        self.assertAlmostEqual(k["platt_intercept"], -0.968, places=3)
        self.assertEqual(k["ltt_margin"], 0.19)

    def test_sets_and_review(self):
        self.assertEqual(vu.answer_set(0.98), "ice")
        self.assertEqual(vu.answer_set(0.02), "open")
        self.assertEqual(vu.answer_set(0.5), "ice or open")
        self.assertTrue(vu.review(0.5))
        self.assertFalse(vu.review(0.95))
        self.assertTrue(0 < vu.calibrate(0.5) < 0.5)        # centred on the 21% ice share

    def test_season_one_ice_period(self):
        rng = np.random.default_rng(0)
        days = pd.date_range("2025-01-01 18:00", periods=60, freq="D", tz="UTC")
        truth = np.r_[np.zeros(15), np.ones(30), np.zeros(15)]
        p = np.clip(np.where(truth == 1, 0.85, 0.15) + rng.normal(0, 0.12, 60), 0.01, 0.99)
        p[[20, 33]] = 0.1                                   # two one-day misses inside the ice period
        tab, ev = vu.season(days, p, "America/Chicago")
        self.assertEqual(ev["ice_runs"], 1)
        self.assertLessEqual(abs((pd.Timestamp(ev["ice_on"]) - pd.Timestamp("2025-01-16")).days), 2)


if __name__ == "__main__":
    unittest.main()
