# AI-assisted (Claude), 2026-11-18, see ai_log.md
"""Unit tests for the project's core functions, on SYNTHETIC data only (no project data is read or changed).

Each test checks a claim the methods depend on: metrics, the gage-group bootstrap, leakage-free grouped CV, the 10 km
gage grouping, the crew-free photo windows, freezing-degree-day arithmetic, QC flags, Holm correction and the
line-ending-proof MD5. Run from the project folder:

  .venv\\Scripts\\python.exe -m unittest discover -s tests -v
"""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import compute_fdd as cf  # noqa: E402
import eval_utils as ev  # noqa: E402
import http_cache as hc  # noqa: E402
import lr_cv  # noqa: E402
import make_splits as ms  # noqa: E402
import pair_images as pi  # noqa: E402
import qc_images as qc  # noqa: E402
import score_test as st  # noqa: E402


def toy_preds(n_groups=30, per=8, acc=0.85, seed=0):
    """Synthetic predictions: each group has `per` photos, ~30% ice, predictions right with prob `acc`."""
    rng = np.random.default_rng(seed)
    g = np.repeat(np.arange(n_groups), per)
    y = (rng.random(len(g)) < 0.3).astype(int)
    right = rng.random(len(g)) < acc
    pred = np.where(right, y, 1 - y)
    p = np.clip(np.where(pred == 1, 0.75, 0.25) + rng.normal(0, 0.1, len(g)), 0, 1)
    return pd.DataFrame({"group": g, "y": y, "pred": pred, "p_ice": p, "month": rng.choice([11, 12, 1, 2, 3, 4], len(g))})


class TestMetrics(unittest.TestCase):
    def test_summary_known_values(self):
        y = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0])
        p = np.array([1, 1, 1, 0, 0, 0, 0, 0, 1, 1])        # ice recall 3/4, open recall 4/6
        s = ev.summary(y, p)
        self.assertAlmostEqual(s["recall_ice"], 0.75)
        self.assertAlmostEqual(s["recall_open"], 4 / 6)
        self.assertAlmostEqual(s["bal_acc"], (0.75 + 4 / 6) / 2)

    def test_summary_one_class_is_nan_not_zero(self):
        s = ev.summary(np.zeros(5, int), np.zeros(5, int), np.full(5, 0.1))
        self.assertTrue(np.isnan(s["bal_acc"]) and np.isnan(s["recall_ice"]) and np.isnan(s["roc_auc"]))

    def test_class_weights_balance_the_classes(self):
        y = np.array([1] * 20 + [0] * 80)
        w = ev.class_weights(y)
        self.assertAlmostEqual(20 * w[1], 80 * w[0])

    def test_per_month_order_is_winter_order(self):
        self.assertEqual(list(ev.per_month(toy_preds()).index), [11, 12, 1, 2, 3, 4])


class TestBootstrap(unittest.TestCase):
    def test_fast_bal_acc_equals_slow_group_resampling(self):
        """The fast path (summed per-group counts) must equal concatenating the resampled groups."""
        d = toy_preds()
        units, counts = ev._site_counts(d, "pred")
        idx = np.random.default_rng(3).choice(len(units), size=(50, len(units)), replace=True)
        fast = ev._boot_bal_acc(counts, idx)
        groups = {u: g for u, g in d.groupby("group")}
        for row, f in zip(idx, fast):
            b = pd.concat([groups[units[i]] for i in row])
            self.assertAlmostEqual(ev.summary(b.y, b.pred)["bal_acc"], f, places=12)

    def test_ci_contains_estimate_and_perfect_model_is_one(self):
        d = toy_preds()
        lo, hi = ev.site_bootstrap_ci(d, n_boot=500, seed=1)
        self.assertLessEqual(lo, ev.summary(d.y, d.pred)["bal_acc"])
        self.assertGreaterEqual(hi, ev.summary(d.y, d.pred)["bal_acc"])
        perfect = d.assign(pred=d.y)
        self.assertEqual(ev.site_bootstrap_ci(perfect, n_boot=200, seed=1), (1.0, 1.0))

    def test_resampling_unit_is_group_when_present(self):
        d = toy_preds().assign(site=lambda x: x.index)        # every photo its own "site"
        self.assertEqual(ev._unit(d), "group")
        self.assertEqual(ev._unit(d.drop(columns="group")), "site")

    def test_paired_diff_of_identical_models_is_zero(self):
        d = toy_preds().assign(A=lambda x: x.pred, B=lambda x: x.pred)
        for metric in ("bal_acc", "recall_open", "recall_ice"):
            self.assertEqual(ev.paired_site_bootstrap_diff(d, "A", "B", metric=metric, n_boot=200, seed=1), (0.0, 0.0, 0.0))

    def test_paired_diff_sign_and_auc_guard(self):
        d = toy_preds(acc=0.7).assign(A=lambda x: x.y, B=lambda x: x.pred)  # A perfect, B 70%
        obs, lo, hi = ev.paired_site_bootstrap_diff(d, "A", "B", n_boot=500, seed=1)
        self.assertGreater(lo, 0)
        with self.assertRaises(ValueError):
            ev.paired_site_bootstrap_diff(d, "A", "B", metric="roc_auc")

    def test_score_test_boot_diff_matches_eval_utils(self):
        d = toy_preds(acc=0.8).assign(A=lambda x: x.y, B=lambda x: x.pred)
        obs, lo, hi, p, dropped = st.boot_diff(d, "A", "B")
        self.assertAlmostEqual(obs, ev.summary(d.y, d.A)["bal_acc"] - ev.summary(d.y, d.B)["bal_acc"])
        self.assertTrue(0 <= p <= 1 and lo <= obs <= hi)


class TestHolmAndMd5(unittest.TestCase):
    def test_holm_known_example(self):
        np.testing.assert_allclose(st.holm(np.array([0.01, 0.04, 0.03])), [0.03, 0.06, 0.06])

    def test_holm_never_above_one_and_monotone(self):
        adj = st.holm(np.array([0.5, 0.9, 0.001, 0.2]))
        self.assertTrue((adj <= 1).all())
        order = np.argsort([0.5, 0.9, 0.001, 0.2])
        self.assertTrue((np.diff(adj[order]) >= 0).all())

    def test_md5_ignores_line_endings(self):
        with tempfile.TemporaryDirectory() as t:
            a, b = Path(t) / "lf.csv", Path(t) / "crlf.csv"
            a.write_bytes(b"x,y\n1,2\n")
            b.write_bytes(b"x,y\r\n1,2\r\n")
            self.assertEqual(st.md5(a), st.md5(b))


class TestGroupedCV(unittest.TestCase):
    def setUp(self):
        """Each group has its own random 'look' and its own random label, so a model can only score well by
        recognising groups it trained on. Grouped CV must then score about chance."""
        rng = np.random.default_rng(0)
        n_groups, per = 60, 10
        look = rng.normal(0, 3, (n_groups, 64))
        g = np.repeat(np.arange(n_groups), per)
        self.X = look[g] + rng.normal(0, 0.3, (len(g), 64))
        lab = rng.permutation(np.r_[np.ones(n_groups // 2, int), np.zeros(n_groups - n_groups // 2, int)])
        fold = pd.Series(np.arange(n_groups) % 5)
        self.d = pd.DataFrame({"group": g, "y": lab[g], "fold": fold[g].to_numpy()})

    def test_no_group_leakage(self):
        p, info = lr_cv.lr_oof(self.d, self.X)
        ba = ev.summary(self.d.y, (p >= 0.5).astype(int))["bal_acc"]
        self.assertLess(ba, 0.70, "grouped CV scored well on group-identity data: leakage?")
        self.assertTrue(all(i["C"] in lr_cv.CS for i in info))

    def test_random_split_would_leak(self):
        """Sanity check of the test itself: the same data with folds assigned per PHOTO scores far higher."""
        pg, _ = lr_cv.lr_oof(self.d, self.X)
        d = self.d.assign(fold=np.random.default_rng(1).integers(0, 5, len(self.d)))
        pr, _ = lr_cv.lr_oof(d.assign(group=np.arange(len(d))), self.X)
        grouped = ev.summary(self.d.y, (pg >= 0.5).astype(int))["bal_acc"]
        random = ev.summary(d.y, (pr >= 0.5).astype(int))["bal_acc"]
        self.assertGreater(random - grouped, 0.3, f"random {random:.3f} vs grouped {grouped:.3f}")

    def test_features_fit_on_training_rows_only(self):
        f = lr_cv.Features().fit(self.X[:100])
        np.testing.assert_allclose(f.sc.mean_, self.X[:100].mean(0))

    def test_rows_with_missing_extra_features_are_skipped(self):
        E = np.ones((len(self.d), 1))
        E[:7] = np.nan
        p, _ = lr_cv.lr_oof(self.d, self.X, E=E)
        self.assertTrue(np.isnan(p[:7]).all() and not np.isnan(p[7:]).any())


class TestGageGroups(unittest.TestCase):
    def test_haversine_one_degree_latitude(self):
        self.assertAlmostEqual(ms.haversine_km(45, -93, 46, -93), 111.19, places=1)

    def test_groups_chain_within_10_km(self):
        km = 1 / 111.19                                      # degrees latitude per km
        c = pd.DataFrame({"site": ["A", "B", "C", "D"], "lat": [45, 45 + 8 * km, 45 + 16 * km, 46],
                          "lng": [-93, -93, -93, -93]})
        g = ms.gage_groups(c)
        self.assertEqual(g["A"], g["B"])
        self.assertEqual(g["B"], g["C"])                     # A-C 16 km apart, joined through B
        self.assertNotEqual(g["A"], g["D"])
        self.assertEqual(g["C"], "A")                        # group id = smallest site id

    def test_one_per_gage_day_keeps_closest_photo(self):
        df = pd.DataFrame({"site": ["S", "S", "S"], "gap_min": [-70, 25, -50],
                           "visit_time_utc": ["2025-01-02T15:00Z", "2025-01-02T18:00Z", "2025-01-03T15:00Z"]})
        out = ms.one_per_gage_day(df)
        self.assertEqual(sorted(out.gap_min), [-50, 25])

    def test_month_matched_equal_counts(self):
        rng = np.random.default_rng(0)
        df = pd.DataFrame({"month": rng.choice([12, 1, 2], 300), "label": rng.choice(["ice", "open"], 300, p=[.3, .7])})
        keep = ms.month_matched(df, seed=1)
        t = df[keep].groupby(["month", "label"]).size().unstack()
        self.assertTrue((t.ice == t.open).all())


class TestPhotoWindows(unittest.TestCase):
    """Crew-free windows: 45-80 min before the first reading, 20-80 min after the last."""

    @staticmethod
    def fake_listing(cam, start, end, interval_min, use_cache=True):
        base = pd.Timestamp("2025-01-15T12:00Z")
        frames = [base + pd.Timedelta(minutes=m) for m in range(-200, 400, 5)]
        return [(f"720/{cam}/{cam}___{t:%Y-%m-%dT%H-%M-%S}Z.jpg", t, 50_000) for t in frames if start <= t <= end]

    def test_key_time(self):
        self.assertEqual(pi.key_time("720/C/C___2025-01-14T16-00-02Z.jpg"), pd.Timestamp("2025-01-14T16:00:02Z"))
        self.assertTrue(pd.isna(pi.key_time("720/C/C___garbage.jpg")))

    def test_candidates_fall_in_windows(self):
        t_first, t_last = pd.Timestamp("2025-01-15T12:00Z"), pd.Timestamp("2025-01-15T13:30Z")
        with mock.patch.object(pi, "list_window", self.fake_listing):
            cands = pi.candidates("CAM", t_first, t_last, 5)
        self.assertTrue(cands)
        for _, t, gap, _ in cands:
            before = t_first - pd.Timedelta(minutes=80) <= t <= t_first - pd.Timedelta(minutes=45)
            after = t_last + pd.Timedelta(minutes=20) <= t <= t_last + pd.Timedelta(minutes=80)
            self.assertTrue(before or after)
            self.assertTrue(-80 <= gap <= -45 if before else 20 <= gap <= 80)

    def visits(self, rows):
        base = {"stateAbrv": "MN", "winter": "2024-25", "control_condition": "Ice - Cover", "label": "ice",
                "ingest.intr": 5}
        v = pd.DataFrame([{**base, **r} for r in rows])
        for c in ("t_first", "t_last", "visit_time_utc"):
            v[c] = pd.to_datetime(v[c], utc=True)
        return v

    def test_pair_skips_frames_in_another_visits_crew_window(self):
        # visit 1 ends 12:30; visit 2 at the same gage starts 13:40 -> its crew window starts 12:55,
        # so visit 1's after-window frames from 12:55 on are dropped; the kept frame is before 12:55
        vc = self.visits([
            {"field_visit_id": 1, "monitoring_location_id": "G", "camId": "CAM", "t_first": "2025-01-15T12:00Z",
             "t_last": "2025-01-15T12:30Z", "visit_time_utc": "2025-01-15T12:00Z"},
            {"field_visit_id": 2, "monitoring_location_id": "G", "camId": "CAM", "t_first": "2025-01-15T13:40Z",
             "t_last": "2025-01-15T14:00Z", "visit_time_utc": "2025-01-15T13:40Z"}])
        with mock.patch.object(pi, "list_window", self.fake_listing):
            paired, unpaired = pi.pair(vc)
        r = paired.set_index("field_visit_id").loc[1]
        busy_start = pd.Timestamp("2025-01-15T13:40Z") - pd.Timedelta(minutes=45)
        self.assertLess(r.image_time_utc, busy_start)
        self.assertTrue(abs(r.gap_min) <= 80 and (abs(r.gap_min) >= 45 or r.gap_min >= 20))

    def test_window_edges_are_excluded(self):
        """Documented edge: a frame exactly 45 min before the first reading (or 20 min after the last) lies on the
        visit's own crew-window boundary and is dropped, so the kept gaps are 45 < |gap| <= 80 before and
        20 < gap <= 80 after. Frames are stamped to the second, so exact hits are rare."""
        vc = self.visits([{"field_visit_id": 3, "monitoring_location_id": "G", "camId": "CAM",
                           "t_first": "2025-01-15T12:00Z", "t_last": "2025-01-15T12:30Z",
                           "visit_time_utc": "2025-01-15T12:00Z"}])
        with mock.patch.object(pi, "list_window", self.fake_listing):
            paired, _ = pi.pair(vc)
        self.assertEqual(paired.gap_min.iloc[0], 25.0)        # 12:50 (+20) dropped; next frame 12:55 (+25)

    def test_pair_keeps_closest_camera_per_visit(self):
        vc = self.visits([
            {"field_visit_id": 7, "monitoring_location_id": "G", "camId": cam, "t_first": "2025-01-15T12:00Z",
             "t_last": "2025-01-15T12:30Z", "visit_time_utc": "2025-01-15T12:00Z"} for cam in ("CAM1", "CAM2")])
        with mock.patch.object(pi, "list_window", self.fake_listing):
            paired, _ = pi.pair(vc)
        self.assertEqual(len(paired), 1)                     # one photo per visit, not one per camera


class TestTemporalTargets(unittest.TestCase):
    def test_noon_targets_survive_daylight_saving(self):
        """Visit on 2023-11-06 (US/Eastern; DST ended 2023-11-05): local noon is 17:00 UTC on every target day."""
        import temporal_frames as tf
        r = pd.Series({"visit_time_utc": pd.Timestamp("2023-11-06T19:50Z"), "tz": "US/Eastern"})
        got = {off: t for off, hr, t in tf.targets(r)}
        self.assertEqual(got[-1], pd.Timestamp("2023-11-05T17:00Z"))
        self.assertEqual(got[1], pd.Timestamp("2023-11-07T17:00Z"))
        self.assertEqual(got[-7], pd.Timestamp("2023-10-30T16:00Z"))   # still daylight time (UTC-4)


class TestFDD(unittest.TestCase):
    def test_afdd_cumulative_and_net(self):
        t = pd.Series([-5.0, -5.0, 3.0, -2.0, 10.0, 1.0])
        cum, net = cf.afdd(t)
        np.testing.assert_allclose(cum, [5, 10, 10, 12, 12, 12])
        np.testing.assert_allclose(net, [5, 10, 7, 9, 0, 0])   # thaw lowers it, never below 0

    def test_season_fills_short_gaps_only(self):
        idx = pd.date_range("2024-09-01", "2025-05-31", freq="D")
        daily = pd.Series(np.linspace(5, -5, len(idx)), index=idx)
        daily.loc["2024-12-10":"2024-12-11"] = np.nan          # 2-day gap: filled
        daily.loc["2025-01-10":"2025-01-14"] = np.nan          # 5-day gap: left missing
        t, _, after = cf.season_series(daily, 2024)
        self.assertFalse(t["2024-12-10":"2024-12-11"].isna().any())
        self.assertTrue(t["2025-01-10":"2025-01-14"].isna().all())
        self.assertFalse(cf.core_complete(t, 2024))
        self.assertAlmostEqual(after, 5 / len(t))


class TestQCAndCache(unittest.TestCase):
    def test_qc_flags(self):
        ok = {"read_ok": True, "mean_grey": 120, "lap_var": 500, "std_grey": 40, "kb": 80}
        self.assertEqual(qc.flag(ok), "")
        self.assertEqual(qc.flag({**ok, "mean_grey": 10, "kb": 5}), "dark;small")
        self.assertEqual(qc.flag({"read_ok": False}), "unreadable")

    def test_measure_dark_synthetic_image(self):
        import cv2
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "dark.jpg"
            cv2.imencode(".jpg", np.full((480, 640, 3), 8, np.uint8))[1].tofile(str(p))
            crop, m = qc.measure(p)
            self.assertEqual(crop.shape[0], 480 - qc.CROP_PX)
            self.assertIn("dark", qc.flag(m))

    def test_cache_key_ignores_param_order(self):
        a, _ = hc._cache_path("https://x.org/a", {"p": "1", "q": "2"})
        b, _ = hc._cache_path("https://x.org/a", {"q": "2", "p": "1"})
        c, _ = hc._cache_path("https://x.org/a", {"q": "3", "p": "1"})
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)

    def test_retry_after_parsing(self):
        self.assertEqual(hc._retry_after_seconds("120"), 120)
        self.assertEqual(hc._retry_after_seconds(None), 60)
        self.assertEqual(hc._retry_after_seconds("not a date"), 60)


class TestReviewFlag(unittest.TestCase):
    """src/review_flag.py (added 2026-11-19, AI-assisted (Claude), see ai_log.md)."""

    def test_budget_and_order(self):
        import review_flag as rf
        p = np.array([0.5, 0.9, 0.45, 0.1, 0.6, 0.99, 0.02, 0.7, 0.3, 0.8])
        f = rf.flag(rf.doubt(p), budget=0.2)              # ceil(2) photos: the two closest to 0.5
        self.assertEqual(f.sum(), 2)
        self.assertTrue(f[0] and f[2])

    def test_neighbours_rank_first(self):
        import review_flag as rf
        p = np.array([0.5, 0.99, 0.45])
        f = rf.flag(rf.doubt(p, [False, True, False]), budget=0.3)   # one photo: the disagreeing one
        self.assertTrue(f[1] and f.sum() == 1)

    def test_neighbour_disagree(self):
        import review_flag as rf
        fr = pd.DataFrame({"image_key": ["a", "a", "b", "c"], "day_offset": [-1, 1, -1, 7]})
        out = rf.neighbour_disagree(["a", "b", "c"], [0.9, 0.2, 0.9], fr, [0.8, 0.3, 0.6, 0.1], (-1, 1))
        self.assertEqual(list(out), [True, True, False])   # c's only frame is d+7, not counted

    def test_augrc_perfect_vs_reversed(self):
        import review_flag as rf
        wrong = np.array([1, 0, 0, 0])
        good = rf.augrc(np.array([0.0, 0.4, 0.4, 0.4]), wrong)   # the error is least confident
        bad = rf.augrc(np.array([0.4, 0.0, 0.0, 0.0]), wrong)
        self.assertLess(good, bad)

    def test_amendment4_pooling_and_verdicts(self):
        import review_flag as rf
        rng = np.random.default_rng(0)
        ws = []
        for w in range(2):
            n = 200
            d = pd.DataFrame({"image_key": [f"w{w}k{i}" for i in range(n)], "group": rng.integers(0, 40, n),
                              "y": rng.integers(0, 2, n), "river": rng.choice(["a", "b"], n),
                              "verdict": rng.choice(["I", "O", "P"], n)})
            p = np.clip(d.y * 0.7 + rng.normal(0.15, 0.25, n), 0, 1)
            ws.append(rf.winter_flags(d, p, rng.random(n) < .07, rng.random(n) < .05))
            self.assertEqual(int(ws[-1].flag_M.sum()), 16)        # ceil(8% of 200), within each winter
        one = pd.DataFrame(rf.amendment4(ws[:1], n_boot=100))
        both = pd.DataFrame(rf.amendment4(ws, n_boot=100))
        prim1 = one[one.comparison.str.startswith("M capture (PRIMARY")].iloc[0]
        self.assertLess(prim1.errors, 40)
        self.assertTrue(prim1.outcome.startswith("stage 1"))
        self.assertTrue(one[one.comparison.str.startswith("MN - M")].iloc[0].outcome.startswith("stage 1"))
        self.assertEqual(int(both.iloc[0].n), 400)
        self.assertTrue(both.comparison.str.contains("item 6").any())
        self.assertFalse(both[both.comparison.str.contains("item 6")].comparison.str.contains("PRIMARY").any())


if __name__ == "__main__":
    unittest.main()
