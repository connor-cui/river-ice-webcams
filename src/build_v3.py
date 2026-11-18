# AI-assisted (Claude), 2026-11-18, see ai_log.md
"""v3: the adopted recipe (frozen DINOv2-B/14, [CLS, mean patch token], logistic regression via lr_cv) trained on
ALL labelled photos: dev (1,350) + locked test (209) + winter 2022-23 (256) = 1,815.

Because every labelled photo is now training data, NO untouched test data is left for v3. What this script reports is
an internal estimate only: 5-fold cross-validation over all 1,815 photos with folds grouped by river (gages within
10 km merged), C chosen inside each training fold. It is NOT a held-out test, and the recipe itself was chosen after
the test sets had been looked at, so the estimate is optimistic. v1 (frozen DINOv2-S) stays the model in the results.

  python build_v3.py   -> models/v3_dinov2b_clsmean_all.joblib, results/v3_cv.csv
"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_utils as ev  # noqa: E402
import improve_lib as il  # noqa: E402
import lr_cv  # noqa: E402
import make_splits as ms  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "models" / "v3_dinov2b_clsmean_all.joblib"
EMB = ROOT / "data" / "improve" / "emb_vitb14_clsmean.npz"
SEED = 20261118


def all_labelled():
    s = pd.read_csv(ROOT / "results" / "splits.csv")
    s = s.assign(set=s.split.map({"dev": "dev", "test": "locked test"}))[["image_key", "site", "camera", "month",
                                                                           "label", "set", "mm_eval"]]
    e = pd.read_csv(ROOT / "data" / "external_2022_23" / "table.csv")
    rev = pd.read_csv(ROOT / "results" / "external_2022_23_camera_review.csv")
    e = e[~e.camera.isin(set(rev[rev.keep == 0].camera))]
    e = e.assign(set="winter 2022-23", mm_eval=False)[["image_key", "site", "camera", "month", "label", "set", "mm_eval"]]
    d = pd.concat([s, e], ignore_index=True)
    assert d.image_key.is_unique
    d["y"] = (d.label == "ice").astype(int)
    cams = pd.read_csv(ROOT / "data" / "interim" / "cameras_cold.csv").rename(columns={"monitoring_location_id": "site"})
    xy = cams.drop_duplicates("site").set_index("site")[["lat", "lng"]]
    groups = ms.gage_groups(xy.loc[sorted(d.site.unique())].reset_index())   # 10 km rule over ALL labelled gages
    d["group"] = d.site.map(groups)
    return d


def save_model_only():
    d = all_labelled()
    X = il.load_emb(EMB, d.image_key).astype(np.float32)
    _fit_save(d, X)


def _fit_save(d, X):
    y, g = d.y.to_numpy(), d.group.to_numpy()
    C = lr_cv.choose_C(X, y, g)
    f = lr_cv.Features().fit(X)
    clf = lr_cv._fit(f.transform(X), y, C)
    MODEL.parent.mkdir(exist_ok=True)
    joblib.dump({"features": f, "clf": clf, "C": C, "n_train": len(d), "n_ice": int(y.sum()),
                 "backbone": "facebookresearch/dinov2 dinov2_vitb14 ([CLS, mean patch])", "input": "224x448",
                 "trained_on": "dev + locked test + winter 2022-23 (all labelled photos)"}, MODEL)
    print(f"saved {MODEL} (C={C}, {len(d)} photos)")


def main():
    d = all_labelled()
    X = il.load_emb(EMB, d.image_key).astype(np.float32)
    print(f"{len(d)} labelled photos ({int(d.y.sum())} ice) from {d.site.nunique()} gages, {d.group.nunique()} groups:",
          d.groupby("set").y.agg(["size", "sum"]).to_dict("index"))

    # internal estimate: grouped 5-fold CV over everything (not a held-out test)
    fold = np.zeros(len(d), int)
    for k, (_, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(d, d.y, d.group)):
        fold[te] = k
    d["fold"] = fold
    p, info = lr_cv.lr_oof(d, X)
    rows = []
    for name, g in [("all 1,815", d)] + [(s, d[d.set == s]) for s in ("dev", "locked test", "winter 2022-23")]:
        q = p[g.index]
        gg = g.assign(pred=(q >= 0.5).astype(int))
        r = ev.summary(gg.y, gg.pred, q)
        lo, hi = ev.site_bootstrap_ci(gg, "bal_acc", n_boot=2000, seed=1)
        rows.append({"photos": name, "n": len(g), "n_ice": int(g.y.sum()), "bal_acc": r["bal_acc"],
                     "ci": f"[{lo:.3f}, {hi:.3f}]", "roc_auc": r["roc_auc"], "recall_ice": r["recall_ice"],
                     "recall_open": r["recall_open"],
                     "note": "grouped 5-fold CV over all labelled photos; internal estimate, NOT a held-out test"})
    res = pd.DataFrame(rows)
    res.to_csv(ROOT / "results" / "v3_cv.csv", index=False)
    print(res.drop(columns="note").round(3).to_string(index=False))
    print("C per fold:", [i["C"] for i in info])

    # final v3: fit on everything
    y, g = d.y.to_numpy(), d.group.to_numpy()
    C = lr_cv.choose_C(X, y, g)
    f = lr_cv.Features().fit(X)
    clf = lr_cv._fit(f.transform(X), y, C)
    MODEL.parent.mkdir(exist_ok=True)
    joblib.dump({"features": f, "clf": clf, "C": C, "n_train": len(d), "n_ice": int(y.sum()),
                 "backbone": "facebookresearch/dinov2 dinov2_vitb14 ([CLS, mean patch])", "input": "224x448",
                 "trained_on": "dev + locked test + winter 2022-23 (all labelled photos)"}, MODEL)
    print(f"saved {MODEL} (C={C}, {len(d)} photos)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
