# AI-assisted (Claude), 2026-11-17, see ai_log.md
"""Phase 3 checks that use DEV images only (the locked test set is never read here).

A. Leakage demonstration (plan.md: "one random-split experiment to show how leakage inflates scores"):
   same images, same model (frozen DINOv2 embedding + logistic regression), same tuning budget (lr_cv),
   scored with (i) the locked site-group folds and (ii) random image-level 5-fold splits, repeated over
   5 random seeds. In the random version the inner C search is also random (each image is its own group),
   exactly what a naive study would do. Refinement (critique 2026-11-17): the frozen probe barely gains from
   leakage, so two look-up models were added that show the mechanism directly: a 1-nearest-neighbour on the
   embeddings and a "site memory" model that never looks at the image (it predicts each site's ice share
   from the training folds). The ResNet-18 probe is included too.
B. Across-winter check (plan.md "temporal check"): train on 2023-24 -> test 2024-25, and train on
   2023-24 + 2024-25 -> test 2025-26.
   (i) all 2025-26 images; (ii) only 2025-26 images from gage groups NOT seen in the training winters
   (new rivers AND a new winter). Compared with the main cross-validation's scores on the same images.
Outputs: results/phase3_leakage.csv, results/phase3_temporal.csv, results/phase3_site_id.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_utils as ev  # noqa: E402
import lr_cv  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
EMB = ROOT / "data" / "processed" / "phase2_local_v2" / "out"


def load(models=("dinov2_vits14", "resnet18")):
    s = pd.read_csv(ROOT / "results" / "splits.csv")
    d = s[s.split == "dev"].reset_index(drop=True)
    assert (d.split == "dev").all()
    d["y"] = (d.label == "ice").astype(int)
    embs = {}
    for m in models:
        z = np.load(EMB / f"emb_{m}.npz", allow_pickle=True)
        lookup = dict(zip(z["keys"], z["emb"]))
        embs[m] = np.stack([lookup[k] for k in d.image_key])
    return d, embs


def bal(y, p):
    return ev.summary(y, (p >= 0.5).astype(int))["bal_acc"]


def site_memory(r, X=None):
    """Leakage probe with NO image content: P(ice) = ice share of the SAME site's training images
    (sites absent from training get the training prior). Scored at threshold = training prior, which is
    the class-balanced cut. Under site-grouped folds no site is ever in training, so it must score 0.5."""
    p = np.full(len(r), np.nan)
    for k in sorted(r.fold.unique()):
        tr, te = r.fold != k, r.fold == k
        prior = r.y[tr].mean()
        share = r[tr].groupby("site").y.mean()
        p[te.to_numpy()] = r.loc[te, "site"].map(share).fillna(prior).to_numpy() - prior + 0.5
    return p


def nearest_neighbour(r, X):
    """1-nearest-neighbour on standardised embeddings (cosine): a pure look-up model, the kind that
    profits most when a near-identical photo of the same site sits in the training folds."""
    from sklearn.neighbors import KNeighborsClassifier
    p = np.full(len(r), np.nan)
    for k in sorted(r.fold.unique()):
        tr, te = (r.fold != k).to_numpy(), (r.fold == k).to_numpy()
        sc = lr_cv.StandardScaler().fit(X[tr])
        knn = KNeighborsClassifier(n_neighbors=1, metric="cosine").fit(sc.transform(X[tr]), r.y[tr])
        p[te] = knn.predict(sc.transform(X[te]))
    return p


def probe(r, X):
    return lr_cv.lr_oof(r, X, seed=int(r.attrs.get("seed", 0)))[0]


def leakage(d, embs, seeds=(0, 1, 2, 3, 4)):
    """Same images and same model, scored with the locked site-group folds vs random image-level folds.
    Models: DINOv2 probe (the main model), ResNet-18 probe, 1-NN look-up on DINOv2, site-memory (no pixels)."""
    models = [("DINOv2 probe", probe, "dinov2_vits14"), ("ResNet-18 probe", probe, "resnet18"),
              ("1-NN look-up (DINOv2)", nearest_neighbour, "dinov2_vits14"),
              ("site memory (no image)", site_memory, None)]
    rows, p_main, p_rand0 = [], None, None
    for name, fn, emb in models:
        X = embs.get(emb)
        p = fn(d, X)
        if name == "DINOv2 probe":
            p_main = p
        g = d.assign(pred=(p >= 0.5).astype(int))
        lo, hi = ev.site_bootstrap_ci(g, "bal_acc", n_boot=2000, seed=1)
        rows.append({"model": name, "split": "site-group folds (locked)", "seed": "-",
                     "bal_acc": bal(d.y, p), "ci": f"[{lo:.3f}, {hi:.3f}]"})
        for split in ["site-winter folds", "random image folds"]:
            for s in seeds:
                r = d.copy()
                rng = np.random.default_rng(s)
                if split == "random image folds":       # every image its own unit (dev is already 1 frame/gage/day)
                    r["group"] = r["image_key"]
                else:                                   # same site may be in training, but only from OTHER winters
                    r["group"] = r["site"] + "|" + r["winter"]
                u = r["group"].unique()
                r["fold"] = r["group"].map(dict(zip(u, rng.permutation(len(u)) % 5)))
                r.attrs["seed"] = s
                pr = fn(r, X)
                if name == "DINOv2 probe" and split == "random image folds" and s == 0:
                    p_rand0 = pr
                rows.append({"model": name, "split": split, "seed": s, "bal_acc": bal(r.y, pr), "ci": ""})
    out = pd.DataFrame(rows)
    print(out.round(3).to_string(index=False))
    for name, *_ in models:
        m = out[out.model == name]
        grp = m.bal_acc.iloc[0]
        for split in ["site-winter folds", "random image folds"]:
            v = m[m.split == split].bal_acc
            print(f"{name:24s} {split:19s} {v.mean():.3f} +/- {v.std():.3f} (min {v.min():.3f}, max {v.max():.3f})"
                  f" vs site-group {grp:.3f}: inflation {v.mean() - grp:+.3f}")
    # Paired site-bootstrap CI for the DINOv2 gap (random seed 0 minus site-group), same images, same sites.
    g = d.assign(a=(p_rand0 >= 0.5).astype(int), b=(p_main >= 0.5).astype(int))
    obs, lo, hi = ev.paired_site_bootstrap_diff(g, "a", "b", n_boot=2000, seed=1)
    print(f"DINOv2 gap, random seed 0 minus site-group: {obs:+.3f} [{lo:+.3f}, {hi:+.3f}] (paired site bootstrap)")
    out = pd.concat([out, pd.DataFrame([{"model": "DINOv2 probe", "split": "gap: random seed 0 minus site-group",
                                         "seed": 0, "bal_acc": obs, "ci": f"[{lo:+.3f}, {hi:+.3f}]"}])])
    return out, p_main


def site_id_probe(d, X, min_images=6, seed=0):
    """Do the frozen embeddings identify the SITE? Logistic regression predicting site from the DINOv2
    embedding, random stratified 5-fold, sites with >= min_images dev images. Chance = largest-site share."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    keep = d.site.map(d.site.value_counts()) >= min_images
    y = d.site[keep].to_numpy()
    pipe = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000))
    pred = cross_val_predict(pipe, X[keep.to_numpy()], y, cv=StratifiedKFold(5, shuffle=True, random_state=seed))
    acc = float((pred == y).mean())
    chance = float(pd.Series(y).value_counts(normalize=True).iloc[0])
    print("")
    print(f"Site-ID probe: {keep.sum()} images from {len(set(y))} sites (>= {min_images} images each): "
          f"accuracy {acc:.3f} vs chance {chance:.3f}")
    return {"images": int(keep.sum()), "sites": len(set(y)), "site_id_accuracy": acc, "chance": chance}


def _fit_predict(d, X, train, test):
    f = lr_cv.Features().fit(X[train])
    C = lr_cv.choose_C(X[train], d.y.to_numpy()[train], d.group.to_numpy()[train])
    clf = lr_cv._fit(f.transform(X[train]), d.y.to_numpy()[train], C)
    return clf.predict_proba(f.transform(X[test]))[:, 1], C


def temporal(d, X, p_group):
    """Forward-in-time checks: train on earlier winters only, test on the next winter.
    Compared with the main site-group CV on the same images; AUROC shown next to balanced accuracy, so a
    shift in the threshold can be told apart from a loss of ranking ability."""
    from sklearn.metrics import roc_auc_score
    print("")
    print("Ice share per dev winter:")
    print(d.groupby("winter").y.agg(["size", "sum", "mean"]).round(3).to_string())
    steps = [(["2023-24"], "2024-25"), (["2023-24", "2024-25"], "2025-26")]
    rows = []
    for tr_w, te_w in steps:
        train = d.winter.isin(tr_w).to_numpy()
        test = (d.winter == te_w).to_numpy()
        p, C = _fit_predict(d, X, train, test)
        t = d[test].copy()
        t["p_temporal"], t["p_cv"] = p, p_group[test]
        seen = set(d[train].group)
        step = f"train {'+'.join(tr_w)} -> test {te_w}"
        for name, sub in [(f"all {te_w} dev images", t),
                          (f"{te_w}, gage groups unseen in training winters", t[~t.group.isin(seen)])]:
            for model, col in [(step, "p_temporal"), ("main site-group CV", "p_cv")]:
                sub2 = sub.assign(pred=(sub[col] >= 0.5).astype(int))
                lo, hi = ev.site_bootstrap_ci(sub2, "bal_acc", n_boot=2000, seed=1)
                rows.append({"images": name, "model": model, "C": C if col == "p_temporal" else "per fold",
                             "n": len(sub), "n_ice": int(sub.y.sum()), "bal_acc": bal(sub.y, sub[col]),
                             "ci": f"[{lo:.3f}, {hi:.3f}]", "roc_auc": roc_auc_score(sub.y, sub[col])})
    # Size-matched control (critique 2026-11-17): 2023-24 has only 329 images (32 ice), so a drop on 2024-25
    # could be the small training set rather than drift. Train on a random 2025-26 subsample with the SAME
    # number of images and ice images (5 seeds), test on the same 2024-25 images.
    tr_w = d[d.winter == "2023-24"]
    test = (d.winter == "2024-25").to_numpy()
    pool = d[d.winter == "2025-26"]
    bs = []
    for s in range(5):
        ice = pool[pool.y == 1].sample(int(tr_w.y.sum()), random_state=s)
        opn = pool[pool.y == 0].sample(int((tr_w.y == 0).sum()), random_state=s)
        train = d.index.isin(ice.index.union(opn.index))
        p, C = _fit_predict(d, X, train, test)
        bs.append((bal(d.y[test], p), roc_auc_score(d.y[test], p)))
    bs = np.array(bs)
    rows.append({"images": "all 2024-25 dev images",
                 "model": "size-matched control: train 329 random 2025-26 images (32 ice) -> test 2024-25",
                 "C": "per seed", "n": int(test.sum()), "n_ice": int(d.y[test].sum()),
                 "bal_acc": bs[:, 0].mean(), "ci": f"5 seeds: {bs[:, 0].min():.3f}-{bs[:, 0].max():.3f}",
                 "roc_auc": bs[:, 1].mean()})
    out = pd.DataFrame(rows)
    print("")
    print("Temporal checks:")
    print(out.round(3).to_string(index=False))
    return out


def main():
    d, embs = load()
    X = embs["dinov2_vits14"]
    print(f"Dev images: {len(d)} ({d.y.sum()} ice); embeddings {X.shape}")
    lk, p_group = leakage(d, embs)
    lk.to_csv(ROOT / "results" / "phase3_leakage.csv", index=False)
    sid = site_id_probe(d, X)
    pd.DataFrame([sid]).to_csv(ROOT / "results" / "phase3_site_id.csv", index=False)
    tm = temporal(d, X, p_group)
    tm.to_csv(ROOT / "results" / "phase3_temporal.csv", index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
