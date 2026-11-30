# AI-assisted (Claude), 2026-11-30, see ai_log.md
"""Synthetic checks for src/depth_phenology.py (no project data)."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import depth_phenology as ph  # noqa: E402


def season(seed=0, on=40, off=120, n=170, noise=0.25, missing=0.15):
    rng = np.random.default_rng(seed)
    truth = np.zeros(n, int)
    truth[on:off] = 1
    p = np.where(truth == 1, 0.85, 0.12) + rng.normal(0, noise, n)
    p = np.clip(p, 0.01, 0.99)
    p[rng.random(n) < missing] = np.nan
    return truth, p


class TestPhenology(unittest.TestCase):
    def test_hmm_recovers_dates_better_than_threshold(self):
        e_hmm, e_thr = [], []
        for s in range(30):
            truth, p = season(s)
            _, path = ph.hmm_posterior(p)
            eh, et = ph.events(path), ph.events(ph.threshold_state(p))
            e_hmm.append(abs(eh["ice_on"] - 40) + abs(eh["ice_off"] - 120))
            e_thr.append(ph.events(ph.threshold_state(p))["n_runs"])
            self.assertLessEqual(ph.events(path)["n_runs"], et["n_runs"])
        self.assertLess(np.mean(e_hmm), 6)

    def test_posterior_is_probability_and_missing_ok(self):
        _, p = season(1, missing=0.5)
        post, path = ph.hmm_posterior(p)
        self.assertTrue(np.all((post >= 0) & (post <= 1)))
        self.assertEqual(len(post), len(p))
        self.assertTrue(set(np.unique(path)) <= {0, 1})

    def test_events_on_known_state(self):
        st = np.array([0] * 5 + [1] * 3 + [0] * 2 + [1] * 10 + [0] * 4)
        e = ph.events(st, k=7)
        self.assertEqual((e["ice_on"], e["ice_off"], e["n_runs"], e["ice_days"]), (10, 20, 2, 13))
        self.assertIsNone(ph.events(np.zeros(9, int))["ice_on"])

    def test_pelt_finds_two_changes(self):
        rng = np.random.default_rng(3)
        x = np.r_[rng.normal(-2, .5, 50), rng.normal(2, .5, 60), rng.normal(-2, .5, 50)]
        cps = ph.pelt(x)
        self.assertEqual(len(cps), 2)
        self.assertTrue(abs(cps[0] - 50) <= 3 and abs(cps[1] - 110) <= 3)
        st = ph.pelt_state(x)
        self.assertEqual(ph.events(st)["ice_on"], cps[0])

    def test_persistence_suppresses_flicker(self):
        p = np.array([.1] * 10 + [.9] + [.1] * 10 + [.9] * 8 + [.1] * 5)
        self.assertEqual(ph.events(ph.persistence_state(p, k=3), k=1)["n_runs"], 1)

    def test_daily_logits_local_days(self):
        t = pd.to_datetime(["2025-01-01T15:00Z", "2025-01-01T20:00Z", "2025-01-03T18:00Z", "2025-01-01T03:00Z"])
        d = ph.daily_logits(pd.DataFrame({"time_utc": t, "logit": [1.0, 3.0, -1.0, 9.0]}), "US/Central")
        self.assertEqual(len(d), 3)                      # Jan 1, 2 (missing), 3
        self.assertAlmostEqual(d.logit.iloc[0], 2.0)     # 03:00Z is night in Central time, dropped
        self.assertTrue(np.isnan(d.logit.iloc[1]) and d.n.iloc[1] == 0)


if __name__ == "__main__":
    unittest.main()
