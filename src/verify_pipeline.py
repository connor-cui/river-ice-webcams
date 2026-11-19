# AI-assisted (Claude), 2026-11-16, see ai_log.md
"""Automatic checks of every pipeline stage's outputs against the project's rules.

Run after any stage:  python verify_pipeline.py [--stage pairing|qc|splits|fdd|baselines|package|phase3|external|improve|all]
Each check prints PASS/FAIL; the script exits 1 if anything fails. No network, no image loading
except existence checks, so it is cheap to run.
"""
import argparse
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_splits import GROUP_KM, haversine_km  # noqa: E402
from pair_images import CREW_BUFFER_AFTER_MIN, CREW_BUFFER_BEFORE_MIN, MAX_OFFSET_MIN  # noqa: E402
from qc_images import BOTTOM_OVERRIDES, CROP_OVERRIDES, CROP_PX, EXCLUDE_IMAGES  # noqa: E402

P, I, R = ROOT / "data" / "processed", ROOT / "data" / "interim", ROOT / "results"
fails = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail and not ok else ""))
    if not ok:
        fails.append(name)


def pairing():
    m = pd.read_csv(P / "manifest.csv")
    vc = pd.read_csv(I / "visits_at_cameras.csv")
    check("manifest: one row per visit", m.field_visit_id.is_unique)
    g = m.gap_min
    before_ok = (g <= -CREW_BUFFER_BEFORE_MIN) & (g >= -MAX_OFFSET_MIN)
    after_ok = (g >= CREW_BUFFER_AFTER_MIN) & (g <= MAX_OFFSET_MIN)
    check("pairing: every frame inside the crew-free windows", bool((before_ok | after_ok).all()),
          f"{int((~(before_ok | after_ok)).sum())} frames outside")
    check("pairing: no STANDPIPE camera", not m.camera.str.upper().str.endswith("_STANDPIPE").any())
    check("pairing: high_conf means |gap| <= 30", bool((m.high_conf == (g.abs() <= 30)).all()))
    imgs = ROOT / "data" / "raw" / "images"
    missing = [k for k in m.image_key if not (imgs / k).exists()]
    check("pairing: every image downloaded", not missing, f"{len(missing)} missing")
    # crew window vs OTHER visits at the same gage the same day (another crew could be on site)
    vc["t_first"] = pd.to_datetime(vc.t_first, utc=True)
    vc["t_last"] = pd.to_datetime(vc.t_last, utc=True)
    m["image_time_utc"] = pd.to_datetime(m.image_time_utc, utc=True)
    j = m[["field_visit_id", "site", "image_time_utc"]].merge(
        vc[["field_visit_id", "monitoring_location_id", "t_first", "t_last"]].rename(
            columns={"field_visit_id": "other", "monitoring_location_id": "site"}), on="site")
    j = j[j.field_visit_id != j.other]
    inside = (j.image_time_utc >= j.t_first - pd.Timedelta(minutes=CREW_BUFFER_BEFORE_MIN)) & \
             (j.image_time_utc <= j.t_last + pd.Timedelta(minutes=CREW_BUFFER_AFTER_MIN))
    check("pairing: no frame inside ANOTHER visit's crew window", not inside.any(), f"{int(inside.sum())} frames")


def qc():
    q = pd.read_csv(P / "manifest_qc.csv")
    cam = q.image_key.str.split("/").str[1]
    check("qc: top crop matches rules", bool((q.crop_px == cam.map(CROP_OVERRIDES).fillna(CROP_PX)).all()))
    check("qc: bottom crop matches rules", bool((q.crop_bottom_px == cam.map(BOTTOM_OVERRIDES).fillna(0)).all()))
    ex = q[q.image_key.isin(EXCLUDE_IMAGES)]
    check("qc: excluded frames fail QC", bool((~ex.qc_pass).all()))
    crops = P / "images_crop100"
    missing = [k for k in q[q.qc_pass].image_key if not (crops / k).exists()]
    check("qc: every passing image has a crop", not missing, f"{len(missing)} missing")


def splits():
    s = pd.read_csv(R / "splits.csv")
    lock = pd.read_csv(R / "locked_groups.csv")
    orig = set(pd.read_csv(R / "original_test_gages.csv").site)
    cams = pd.read_csv(I / "cameras_cold.csv").drop_duplicates("monitoring_location_id").set_index("monitoring_location_id")
    check("splits: test gages were never scored", set(s[s.split == "test"].site) <= orig)
    check("splits: no group on both sides", s.groupby("group").split.nunique().max() == 1)
    check("splits: no gage on both sides", s.groupby("site").split.nunique().max() == 1)
    lk = lock.set_index("group")
    agree = (s.split == s.group.map(lk.split)) & (s.fold == s.group.map(lk.fold))
    check("splits: match the lock file", bool(agree[s.split != "unlocked"].all()))
    tg, dg = sorted(set(s[s.split == "test"].site)), sorted(set(s[s.split == "dev"].site))
    mind = min(haversine_km(cams.loc[a, "lat"], cams.loc[a, "lng"], cams.loc[dg, "lat"].to_numpy(),
                            cams.loc[dg, "lng"].to_numpy()).min() for a in tg)
    check(f"splits: test-dev distance > {GROUP_KM} km", mind > GROUP_KM, f"{mind:.1f} km")
    day = pd.to_datetime(s.visit_time_utc, utc=True).dt.date
    check("splits: one frame per gage per day", not pd.DataFrame({"s": s.site, "d": day}).duplicated().any())
    check("splits: image keys unique", s.image_key.is_unique)
    mm = s[s.mm_eval]
    bal = mm.groupby(["split", "fold", "month"]).label.apply(lambda x: (x == "ice").sum() == (x == "open").sum())
    check("splits: month-matched subset balanced per fold x month", bool(bal.all()))
    dev = s[s.split == "dev"]
    check("splits: every dev fold has both classes", bool((dev.groupby("fold").label.nunique() == 2).all()))
    check("splits: shore/anchor not in main task", set(s.label) <= {"ice", "open"})


def fdd():
    v = pd.read_csv(I / "visit_fdd.csv")
    q = pd.read_csv(P / "manifest_qc.csv")
    check("fdd: one row per image", v.image_key.is_unique)
    check("fdd: covers every QC-passed image", set(q[q.qc_pass].image_key) == set(v.image_key))
    have = v.dropna(subset=["station"])
    check("fdd: one station per gage-winter", have.groupby(["site", "winter"]).station.nunique().max() == 1)
    check("fdd: AFDD_net <= AFDD_cum", bool((have.afdd_net <= have.afdd_cum + 1e-6).all()))
    tz = pd.read_csv(I / "cameras_cold.csv").set_index("camId").tz.to_dict()
    j = v.merge(q[["image_key", "camera", "visit_time_utc"]], on="image_key")
    local = [pd.Timestamp(t).tz_convert(tz.get(c, "UTC")).date() for t, c in zip(j.visit_time_utc, j.camera)]
    exp = pd.Series([pd.Timestamp(d) - pd.Timedelta(days=1) for d in local]).dt.date.astype(str)
    check("fdd: day-before uses the local date", bool((exp.to_numpy() == j.fdd_day.astype(str).to_numpy()).all()))


def baselines():
    s = pd.read_csv(R / "splits.csv")
    o = pd.read_csv(R / "oof_baselines.csv")
    dev = set(s[s.split == "dev"].image_key)
    check("baselines: OOF rows == dev images", set(o.image_key) == dev and o.image_key.is_unique)
    check("baselines: no test image", not (set(o.image_key) & set(s[s.split == "test"].image_key)))
    check("baselines: month probabilities complete", o.p_month.notna().all())


def package():
    z = zipfile.ZipFile(P / "colab_phase2_small.zip")
    s = pd.read_csv(R / "splits.csv")
    sd = pd.read_csv(z.open("splits_dev.csv"))
    check("package: dev rows only", set(sd.split) == {"dev"})
    check("package: same dev images as splits.csv", set(sd.image_key) == set(s[s.split == "dev"].image_key))
    cfg = json.load(z.open("crop_config.json"))
    check("package: crop config matches rules", cfg["default"] == CROP_PX and cfg["overrides"] == CROP_OVERRIDES
          and cfg["bottom"] == BOTTOM_OVERRIDES)
    for f in ("eval_utils.py", "lr_cv.py", "phase2_models.py"):
        check(f"package: {f} identical to src",
              z.read(f).replace(b"\r\n", b"\n") == (ROOT / "src" / f).read_bytes().replace(b"\r\n", b"\n"))
    ob = pd.read_csv(z.open("oof_baselines.csv"))
    check("package: baselines match dev images", set(ob.image_key) == set(sd.image_key))


def phase3():
    """Phase 3 (added 2026-11-17): frozen inputs, blind test package, protocol committed before predictions."""
    import hashlib
    import subprocess
    from score_test import FROZEN, md5
    for rel, h in FROZEN.items():
        check(f"phase3: {rel} unchanged since the protocol", md5(ROOT / rel) == h)
    s = pd.read_csv(R / "splits.csv")
    test = s[s.split == "test"]
    pr = pd.read_csv(R / "phase3_test_predictions_lr.csv")
    check("phase3: LR test predictions = the 209 locked test images", set(pr.image_key) == set(test.image_key)
          and len(pr) == 209 and pr.image_key.is_unique)
    check("phase3: LR prediction file holds no labels", not ({"label", "y"} & set(pr.columns)))
    pkg = P / "colab_phase3_small.zip"
    check("phase3: Colab package exists", pkg.exists(), "missing: run `score_test.py package` (data/ is not in git)")
    if pkg.exists():
        with zipfile.ZipFile(pkg) as z:
            tk = pd.read_csv(z.open("test_keys_nolabels.csv"))
            sd = pd.read_csv(z.open("splits_dev.csv"))
            check("phase3: Colab package test rows carry no labels", not ({"label", "y"} & set(tk.columns)))
            check("phase3: Colab package dev rows are exactly dev", set(sd.split) == {"dev"}
                  and set(sd.image_key) == set(s[s.split == "dev"].image_key))
            for f in ("eval_utils.py", "lr_cv.py", "phase2_models.py"):
                check(f"phase3: {f} in Colab package identical to src",
                      z.read(f).replace(b"\r\n", b"\n") == (ROOT / "src" / f).read_bytes().replace(b"\r\n", b"\n"))

    def first_commit(path):
        out = subprocess.run(["git", "log", "--diff-filter=A", "--format=%ct", "--", path], cwd=ROOT,
                             capture_output=True, text=True).stdout.split()
        return int(out[-1]) if out else None
    tp, tq = first_commit("docs/phase3_protocol.md"), first_commit("results/phase3_test_predictions_lr.csv")
    check("phase3: protocol committed before any test prediction", tp is not None and (tq is None or tp < tq))
    if (R / "phase3_test_SCORED.txt").exists():
        tr = pd.read_csv(R / "phase3_test_predictions_all.csv")
        check("phase3: scored predictions cover the 209 test images", set(tr.image_key) == set(test.image_key))
        ts = first_commit("results/phase3_test_results.csv")
        check("phase3: protocol committed before scoring", ts is None or tp < ts)
        stamp = (R / "phase3_test_SCORED.txt").read_text(encoding="utf-8")
        def any_eol_md5(p):
            """The stamp holds raw-byte MD5s (some files came from Colab with LF, others were written with
            CRLF), so accept the content in either line-ending form."""
            b = p.read_bytes().replace(b"\r\n", b"\n")
            return {hashlib.md5(b).hexdigest(), hashlib.md5(b.replace(b"\n", b"\r\n")).hexdigest()}
        same = all(any(f"{f} md5 {h}" in stamp for h in any_eol_md5(R / f))
                   for f in ["phase3_test_predictions_lr.csv"] + [f"phase3_test_lpft_seed{s}.csv" for s in (0, 1, 2)])
        check("phase3: prediction files unchanged since scoring (MD5 = scoring stamp)", same)
        m = tr.merge(pr, on="image_key", suffixes=("", "_lr"))
        lr_cols = [c for c in pr.columns if c.startswith("p_")]
        check("phase3: scored predictions equal the LR prediction file",
              all(np.allclose(m[c], m[c + "_lr"], equal_nan=True) for c in lr_cols))


def external():
    """Extra test on winter 2022-23 (added 2026-11-17): plan before data, no overlap with the project's data."""
    import subprocess

    def first_commit(path):
        out = subprocess.run(["git", "log", "--diff-filter=A", "--format=%ct", "--", path], cwd=ROOT,
                             capture_output=True, text=True).stdout.split()
        return int(out[-1]) if out else None
    tp = first_commit("docs/external_winter_protocol.md")
    tr = first_commit("results/external_2022_23_results.csv")
    check("external: plan committed before any external result", tp is not None and (tr is None or tp < tr))
    pr = R / "external_2022_23_predictions.csv"
    if not pr.exists():
        return
    e = pd.read_csv(pr)
    s = pd.read_csv(R / "splits.csv")
    check("external: no 2022-23 photo is in the project's splits", not (set(e.image_key) & set(s.image_key)))
    check("external: every photo is from winter 2022-23",
          bool(e.image_key.str.extract(r"___(\d{4}-\d{2})")[0].between("2022-11", "2023-04").all()))
    check("external: scored once (stamp present)", (R / "external_2022_23_SCORED.txt").exists())


def improve():
    """Improvement experiments (added 2026-11-18): plan before results, dev-only selection, one second look."""
    import subprocess

    def first_commit(path):
        out = subprocess.run(["git", "log", "--diff-filter=A", "--format=%ct", "--", path], cwd=ROOT,
                             capture_output=True, text=True).stdout.split()
        return int(out[-1]) if out else None
    tp = first_commit("docs/improvement_protocol.md")
    ts = first_commit("results/improve_dev_stage1.csv")
    tc = first_commit("results/improve_confirm_results.csv")
    check("improve: plan committed before any candidate result", tp is not None and (ts is None or tp < ts))
    check("improve: dev selection committed before the second look", ts is None or tc is None or ts < tc)
    if (R / "improve_dev_stage1.csv").exists():
        s1 = pd.read_csv(R / "improve_dev_stage1.csv")
        check("improve: every candidate scored on all 1,350 dev images", bool((s1.n == 1350).all()))
    if (R / "improve_confirm_results.csv").exists():
        check("improve: second look stamped once", (R / "improve_confirm_SCORED.txt").exists())
    v3 = ROOT / "models" / "v3_dinov2b_clsmean_all.joblib"
    if v3.exists():
        import joblib
        m = joblib.load(v3)
        check("improve: v3 trained on all 1,815 labelled photos", m.get("n_train") == 1815)
    # fresh validation set (added 2026-11-18)
    tf = first_commit("docs/fresh_visits_protocol.md")
    tr = first_commit("results/fresh_results.csv")
    check("fresh: plan committed before the fresh results", tf is not None and (tr is None or tf < tr))
    fp = R / "fresh_predictions.csv"
    if fp.exists():
        f = pd.read_csv(fp)
        s = pd.read_csv(R / "splits.csv")
        e = pd.read_csv(R / "external_2022_23_predictions.csv")
        check("fresh: no fresh photo is used anywhere else in the project",
              not (set(f.image_key) & (set(s.image_key) | set(e.image_key))))
        check("fresh: scored once (stamp present)", (R / "fresh_SCORED.txt").exists())
    # temporal context, dev only (added 2026-11-19, AI-assisted (Claude), see ai_log.md)
    tp, tr2 = first_commit("docs/temporal_protocol.md"), first_commit("results/temporal_dev_results.csv")
    check("temporal: plan committed before the temporal results", tp is not None and (tr2 is None or tp < tr2))
    tf = ROOT / "data" / "temporal" / "frames.csv"
    if tf.exists():
        fr = pd.read_csv(tf)
        s = pd.read_csv(R / "splits.csv")
        dev = set(s[s.split == "dev"].image_key)
        check("temporal: window frames only for dev photos", set(fr.image_key) <= dev)
        e = pd.read_csv(R / "external_2022_23_predictions.csv")
        other = set(s[s.split != "dev"].image_key) | set(e.image_key)
        if (R / "fresh_predictions.csv").exists():
            other |= set(pd.read_csv(R / "fresh_predictions.csv").image_key)
        check("temporal: no window frame is a test, 2022-23 or fresh photo", not (set(fr.frame_key) & other))
        # 7 window frames are labelled photos of another dev visit at the same gage (same group, same fold): allowed
        check("temporal: window frames that are dev photos come from the same gage group",
              all(s.set_index("image_key").group.get(a) == s.set_index("image_key").group.get(b)
                  for a, b in fr[fr.frame_key.isin(dev)][["image_key", "frame_key"]].itertuples(index=False))
              if "group" in s else True)
        check("temporal: no day-d frame", bool((~fr.day_offset.isin([0])).all()))
    # weather fusion and review flag (added 2026-11-19, AI-assisted (Claude), see ai_log.md)
    wp, wr = first_commit("docs/weather_and_review_flag_protocol.md"), first_commit("results/weather_fusion_results.csv")
    check("weather: plan committed before the weather results", wp is not None and (wr is None or wp < wr))
    rr = first_commit("results/review_flag_dev.csv")
    check("review flag: plan committed before the dev flag results", wp is not None and (rr is None or wp < rr))
    wpr = R / "weather_fusion_predictions.csv"
    if wpr.exists():
        w = pd.read_csv(wpr)
        check("weather: every arm keeps v2 where weather is missing",
              bool(np.allclose(w[w.afdd_net.isna() | w.tmean_c.isna()][["p_F0", "p_F", "p_FM"]].to_numpy().T,
                               w[w.afdd_net.isna() | w.tmean_c.isna()].p_S.to_numpy())))
    a4 = (ROOT / "docs" / "winter_2026_27_protocol.md").read_text(encoding="utf-8")
    check("2026-27: Amendment 4 (review flag) written", "## Amendment 4" in a4)
    out = subprocess.run(["git", "log", "-S", "## Amendment 4", "--format=%ct", "--", "docs/winter_2026_27_protocol.md"],
                         cwd=ROOT, capture_output=True, text=True).stdout.split()
    a4c = int(out[-1]) if out else None
    sc = first_commit("results/external_2026_27_review_flag.csv") or first_commit("results/external_2026_27_results.csv")
    check("2026-27: Amendment 4 committed before any 2026-27 result", a4c is not None and (sc is None or a4c < sc))


STAGES = {"pairing": pairing, "qc": qc, "splits": splits, "fdd": fdd, "baselines": baselines, "package": package,
          "phase3": phase3, "external": external, "improve": improve}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=list(STAGES) + ["all"])
    a = ap.parse_args()
    for name, fn in STAGES.items():
        if a.stage in (name, "all"):
            print(f"--- {name}")
            fn()
    print(f"\n{'ALL CHECKS PASSED' if not fails else f'{len(fails)} CHECK(S) FAILED: ' + '; '.join(fails)}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
