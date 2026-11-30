# AI-assisted (Claude), 2026-11-30, see ai_log.md
"""Independent re-check of the headline result (DINOv2-S probe, locked test, balanced accuracy 0.941).

Reads only committed results and cached embeddings; writes results/depth_verify.csv and a text summary.
Checks:
  1. recompute BA and the site-bootstrap CI from the scored prediction file;
  2. refit the v1 recipe from the cached phase-2 embeddings and confirm it reproduces the scored probabilities;
  3. split integrity: no test gage, camera or image in dev; nearest dev gage distance for every test gage;
  4. near-duplicate scenes: nearest dev embedding for each test photo vs the same statistic within dev across groups;
  5. label-permutation control: shuffle dev labels by whole gage group, refit, score test (should be ~0.5);
  6. sensitivity: BA after dropping photos judged unusable / label-contradicted (AI verdicts, descriptive only).
  python depth_verify.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_utils as ev  # noqa: E402
import lr_cv  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
EMBS = [ROOT / "data" / "processed" / "phase2_local_v2" / "out" / "emb_dinov2_vits14.npz",
        ROOT / "data" / "processed" / "phase3_test" / "out" / "emb_dinov2_vits14.npz"]


def emb(keys):
    lk = {}
    for f in EMBS:
        z = np.load(f, allow_pickle=True)
        lk.update(zip(z["keys"], z["emb"]))
    missing = [k for k in keys if k not in lk]
    return np.stack([lk[k] for k in keys]).astype(np.float64), missing


def fit_predict(Xd, yd, gd, Xt, C=None):
    C = C or lr_cv.choose_C(Xd, yd, gd)
    f = lr_cv.Features().fit(Xd)
    clf = lr_cv._fit(f.transform(Xd), yd, C)
    return clf.predict_proba(f.transform(Xt))[:, 1], C


def hav(lat1, lon1, lat2, lon2):
    r = np.radians
    a = np.sin(r(lat2 - lat1) / 2) ** 2 + np.cos(r(lat1)) * np.cos(r(lat2)) * np.sin(r(lon2 - lon1) / 2) ** 2
    return 2 * 6371 * np.arcsin(np.sqrt(a))


def main():
    rows, lines = [], []
    s = pd.read_csv(RES / "splits.csv")
    s["y"] = (s.label == "ice").astype(int)
    dev, test = s[s.split == "dev"].reset_index(drop=True), s[s.split == "test"].reset_index(drop=True)
    pr = pd.read_csv(RES / "phase3_test_predictions_all.csv").merge(test[["image_key", "camera"]], on="image_key")

    # 1. recompute
    g = pr.assign(pred=(pr.p_probe_dinov2_vits14 >= 0.5).astype(int))
    b = ev.summary(g.y, g.pred, g.p_probe_dinov2_vits14)
    lo, hi = ev.site_bootstrap_ci(g, n_boot=2000, seed=7)
    rows.append({"check": "1 recomputed test BA", "value": round(b["bal_acc"], 4), "detail": f"[{lo:.3f}, {hi:.3f}] seed 7"})

    # 2. refit v1 from cached embeddings
    Xd, md = emb(dev.image_key.tolist())
    Xt, mt = emb(pr.image_key.tolist())
    p, C = fit_predict(Xd, dev.y.to_numpy(), dev.group.to_numpy(), Xt)
    dmax = float(np.max(np.abs(p - pr.p_probe_dinov2_vits14)))
    flips = int(((p >= .5) != (pr.p_probe_dinov2_vits14 >= .5)).sum())
    rows.append({"check": "2 refit reproduces scored probabilities", "value": dmax,
                 "detail": f"max |diff|; {flips} call flips; C={C}; missing keys {len(md)}+{len(mt)}"})

    # 3. split integrity
    cams = pd.read_csv(ROOT / "data" / "interim" / "cameras_cold.csv")
    loc = cams.groupby("monitoring_location_id")[["lat", "lng"]].first()
    shared = {k: len(set(dev[k]) & set(test[k])) for k in ["image_key", "site", "group", "camera", "field_visit_id"]}
    rows.append({"check": "3a shared ids dev/test", "value": sum(shared.values()), "detail": str(shared)})
    dsites = [x for x in dev.site.unique() if x in loc.index]
    dist = []
    for t in test.site.unique():
        if t not in loc.index:
            continue
        la, lo_ = loc.loc[t]
        dist.append(hav(la, lo_, loc.loc[dsites].lat.to_numpy(), loc.loc[dsites].lng.to_numpy()).min())
    dist = np.array(dist)
    rows.append({"check": "3b nearest dev gage to each test gage (km)", "value": round(float(dist.min()), 2),
                 "detail": f"min; median {np.median(dist):.1f}; n test gages located {len(dist)}"})

    # 4. near duplicates (cosine)
    def unit(X):
        return X / np.linalg.norm(X, axis=1, keepdims=True)
    Ud, Ut = unit(Xd), unit(Xt)
    nn_test = (Ut @ Ud.T).max(axis=1)
    S = Ud @ Ud.T
    same = dev.group.to_numpy()[:, None] == dev.group.to_numpy()[None, :]
    S[same] = -1
    nn_dev = S.max(axis=1)
    rows.append({"check": "4 nearest-dev cosine, test photos", "value": round(float(np.median(nn_test)), 4),
                 "detail": f"median; max {nn_test.max():.4f}; dev-vs-other-group median {np.median(nn_dev):.4f}, "
                           f"99th pct {np.percentile(nn_dev, 99):.4f}; test photos above dev 99th pct: "
                           f"{int((nn_test > np.percentile(nn_dev, 99)).sum())}"})

    # 5. permutation control (shuffle labels by whole group, keep each group's labels together)
    rng = np.random.default_rng(0)
    perm_ba = []
    groups = dev.group.unique()
    for i in range(20):
        mapping = dict(zip(groups, rng.permutation(groups)))
        ysh = dev.y.copy()
        # give each group the label vector of another group (cycled to length)
        by = {k: v.to_numpy() for k, v in dev.groupby("group").y}
        for gname, idx in dev.groupby("group").indices.items():
            src = by[mapping[gname]]
            ysh.iloc[idx] = np.resize(src, len(idx))
        if ysh.nunique() < 2:
            continue
        pp, _ = fit_predict(Xd, ysh.to_numpy(), dev.group.to_numpy(), Xt, C=C)
        perm_ba.append(ev.summary(pr.y, (pp >= .5).astype(int))["bal_acc"])
    perm_ba = np.array(perm_ba)
    rows.append({"check": "5 permuted-label test BA (20 runs)", "value": round(float(perm_ba.mean()), 4),
                 "detail": f"mean; max {perm_ba.max():.3f}; real model {b['bal_acc']:.3f}"})

    # 6. sensitivity to AI photo verdicts (descriptive)
    v = pd.read_csv(RES / "photo_verdicts.csv").drop_duplicates("image_key")
    gv = g.merge(v[["image_key", "verdict"]], on="image_key", how="left")
    for name, keep in [("drop unusable (U)", gv.verdict != "U"),
                       ("clear only, photo agrees with label",
                        ((gv.verdict == "I") & (gv.y == 1)) | ((gv.verdict == "O") & (gv.y == 0)))]:
        h = gv[keep]
        rows.append({"check": f"6 BA, {name}", "value": round(ev.summary(h.y, h.pred)["bal_acc"], 4),
                     "detail": f"n {len(h)}; verdict coverage of test {gv.verdict.notna().mean():.0%} (AI verdicts)"})

    out = pd.DataFrame(rows)
    out.to_csv(RES / "depth_verify.csv", index=False)
    with pd.option_context("display.max_colwidth", 200, "display.width", 250):
        print(out.to_string(index=False))


if __name__ == "__main__":
    main()
