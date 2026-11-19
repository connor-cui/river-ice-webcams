# AI-assisted (Claude), 2026-11-19, see ai_log.md
"""Part A of docs/weather_and_review_flag_protocol.md: does air temperature add to v2's image prediction?
DEV ONLY, scored once by the frozen rule. Revised after the experiment-critic review (before any F result existed).

Outer fold k: test photos get v2's out-of-fold logit (model fit on the other folds). Training photos get an inner
out-of-fold logit (v2's recipe refit with the training folds as inner folds), so a stacker never sees a logit from a
model that trained on that photo. Stackers (class-balanced logistic regression, C = 1, standardised inputs), all on the
same rows (photos with weather; the others keep v2 in every arm):
  F0  image logit only                                      (reference: same recalibration, no weather)
  F   image logit + sqrt(AFDD_net) + mean air temp on d-1    (PRIMARY: F - F0)
  FM  image logit + month one-hot                           (descriptive calendar control)

  python src/weather_fusion.py          -> results/weather_fusion_results.csv, _changes.csv, _decision.txt,
                                           _predictions.csv, _coefs.csv
  python src/weather_fusion.py --dry    (F0 only, main folds; checks plumbing, writes nothing)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_utils as ev  # noqa: E402
import improve_lib as il  # noqa: E402
import lr_cv  # noqa: E402
import temporal_dev as td  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
DRY = "--dry" in sys.argv
MONTHS = (11, 12, 1, 2, 3, 4)


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def v2_fit_predict(X, y, g, tr, te):
    C = lr_cv.choose_C(X[tr], y[tr], g[tr])
    f = lr_cv.Features().fit(X[tr])
    return lr_cv._fit(f.transform(X[tr]), y[tr], C).predict_proba(f.transform(X[te]))[:, 1]


def stack(z_tr, z_te, E_tr, E_te, y_tr):
    A_tr, A_te = np.column_stack([z_tr, E_tr]), np.column_stack([z_te, E_te])
    sc = StandardScaler().fit(A_tr)
    st = LogisticRegression(C=1.0, class_weight=ev.class_weights(y_tr), max_iter=5000).fit(sc.transform(A_tr), y_tr)
    return st.predict_proba(sc.transform(A_te))[:, 1], st.coef_[0]


def fusion(d, X, W, M, fold_col):
    """p_S (v2 out of fold) and p for F0, F, FM; coefficient rows."""
    y, g, fold = d.y.to_numpy(), d.group.to_numpy(), d[fold_col].to_numpy()
    has_w = ~np.isnan(W).any(axis=1)
    p_s = np.full(len(d), np.nan)
    arms = {a: np.full(len(d), np.nan) for a in ("F0", "F", "FM")}
    coefs = []
    for k in sorted(set(fold)):
        tr, te = np.where(fold != k)[0], np.where(fold == k)[0]
        p_s[te] = v2_fit_predict(X, y, g, tr, te)
        z_tr = np.full(len(d), np.nan)
        for j in sorted(set(fold[tr])):                      # inner out-of-fold image logits for training photos
            itr, ite = tr[fold[tr] != j], tr[fold[tr] == j]
            z_tr[ite] = logit(v2_fit_predict(X, y, g, itr, ite))
        trw, tew = tr[has_w[tr]], te[has_w[te]]
        extra = {"F0": np.zeros((len(d), 0)), "F": W, "FM": M}
        for a in (("F0",) if DRY else arms):
            arms[a][te] = p_s[te]
            arms[a][tew], c = stack(z_tr[trw], logit(p_s[tew]), extra[a][trw], extra[a][tew], y[trw])
            names = {"F0": ["image_logit"], "F": ["image_logit", "sqrt_afdd_net", "tmean_c"],
                     "FM": ["image_logit"] + [f"m{m}" for m in MONTHS]}[a]
            coefs.append({"folds": fold_col, "fold": int(k), "arm": a, **dict(zip(names, c.round(3))),
                          "n_train": len(trw)})
    return p_s, arms, coefs


def mde80(r):
    return 2.8 * (r["ci_hi"] - r["ci_lo"]) / 3.92


def main():
    d = il.dev_table()
    for c, v in il.repeat_folds(d).items():
        d[c] = v
    w = pd.read_csv(ROOT / "data" / "interim" / "visit_fdd.csv")[["image_key", "tmean_c"]].drop_duplicates("image_key")
    d = d.merge(w, on="image_key", how="left")
    W = np.column_stack([np.sqrt(d.afdd_net.to_numpy(float)), d.tmean_c.to_numpy(float)])
    M = np.column_stack([(d.month == m).astype(float) for m in MONTHS])
    X = il.load_emb(ROOT / "data" / "improve" / "emb_vitb14_clsmean.npz", d.image_key).astype(np.float32)
    ref = pd.read_csv(RES / "error_analysis_predictions.csv")
    ref = ref[ref.set == "dev (out-of-fold)"].set_index("image_key").p_c3
    v = pd.read_csv(RES / "photo_verdicts.csv").drop_duplicates("image_key").set_index("image_key").verdict
    print(f"dev photos {len(d)}, with weather {int((~np.isnan(W).any(axis=1)).sum())}", flush=True)
    rows, coefs = [], []

    def add(fold_col, name, role, mask, p_new, p_ref):
        dd = d[mask].reset_index(drop=True)
        r, fix, brk = td.compare(dd, p_new[mask], p_ref[mask])
        rows.append({"folds": fold_col, "comparison": name, "role": role, "n": int(mask.sum()), **r, "mde80": mde80(r)})
        return r, fix, brk

    allm = np.ones(len(d), bool)
    for fold_col in (("fold",) if DRY else ("fold", "fold_r1", "fold_r2")):
        p_s, arms, c = fusion(d, X, W, M, fold_col)
        coefs += c
        if fold_col == "fold":
            assert np.allclose(p_s, ref.loc[d.image_key].to_numpy(), atol=1e-6), "S does not reproduce stored v2"
        if DRY:
            add(fold_col, "F0 - S (dry run)", "plumbing", allm, arms["F0"], p_s)
            continue
        r, fix, brk = add(fold_col, "F - F0", "PRIMARY", allm, arms["F"], arms["F0"])
        add(fold_col, "F - S", "deployment secondary", allm, arms["F"], p_s)
        if fold_col == "fold":
            add(fold_col, "F0 - S", "descriptive (recalibration only)", allm, arms["F0"], p_s)
            add(fold_col, "FM - F0", "descriptive (calendar control)", allm, arms["FM"], arms["F0"])
            add(fold_col, "F - FM", "descriptive (weather vs calendar)", allm, arms["F"], arms["FM"])
            add(fold_col, "F - F0, month-matched subset", "descriptive", d.mm_eval.astype(bool).to_numpy(),
                arms["F"], arms["F0"])
            add(fold_col, "F - F0, Jan-Feb", "descriptive", d.month.isin([1, 2]).to_numpy(), arms["F"], arms["F0"])
            ch = d.assign(fixed=fix.to_numpy(), broken=brk.to_numpy(), verdict=d.image_key.map(v).fillna("none"))
            changes = ch[ch.fixed | ch.broken].groupby(["verdict", "label", "month"])[["fixed", "broken"]].sum().reset_index()
            pred = d[["image_key", "group", "month", "y", "afdd_net", "tmean_c"]].assign(
                p_S=p_s, p_F0=arms["F0"], p_F=arms["F"], p_FM=arms["FM"])
        print(f"{fold_col}: F - F0 {r['diff_bal_acc']:+.4f} [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}]", flush=True)
    res = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    print(res.round(4).to_string(index=False))
    if DRY:
        print("dry run: nothing written")
        return 0
    res.to_csv(RES / "weather_fusion_results.csv", index=False)
    changes.to_csv(RES / "weather_fusion_changes.csv", index=False)
    pred.to_csv(RES / "weather_fusion_predictions.csv", index=False)
    pd.DataFrame(coefs).to_csv(RES / "weather_fusion_coefs.csv", index=False)
    prim = res[res.comparison == "F - F0"]
    m = prim[prim.folds == "fold"].iloc[0]
    cond = {"CI above 0": m.ci_lo > 0, "gain >= +0.005": m.diff_bal_acc >= 0.005,
            "group sign test p < 0.05 and more groups for than against":
                bool(m.group_sign_p < 0.05 and m.groups_for > m.groups_against),
            "positive in all 3 fold runs": bool((prim.diff_bal_acc > 0).all())}
    verdict = "ADOPT F (dev-only, exploratory)" if all(cond.values()) else "no gain" if m.ci_hi < 0.01 else "inconclusive"
    fs = res[(res.comparison == "F - S") & (res.folds == "fold")].iloc[0]
    # interpretation guard: among F's fixed photos (vs F0) that have a photo verdict, share whose verdict contradicts
    # the USGS label (O labelled ice, I labelled open)
    fx = changes[changes.fixed > 0]
    ver = fx[fx.verdict != "none"]
    contra = ver[((ver.verdict == "O") & (ver.label == "ice")) | ((ver.verdict == "I") & (ver.label == "open"))]
    n_ver, n_con, n_none = int(ver.fixed.sum()), int(contra.fixed.sum()), int(fx[fx.verdict == "none"].fixed.sum())
    guard = n_ver > 0 and n_con / n_ver >= 0.5
    text = "\n".join([f"{k}: {v}" for k, v in cond.items()] + [
        f"smallest detectable F - F0 at 80% power (main folds): {m.mde80:+.4f}",
        f"F - S (deployment secondary): {fs.diff_bal_acc:+.4f} [{fs.ci_lo:+.4f}, {fs.ci_hi:+.4f}]; "
        f"'F better than v2' only if this CI is above 0: {bool(fs.ci_lo > 0)}",
        f"F's fixed photos (vs F0): {n_ver} with a verdict, of which {n_con} label-contradicted; {n_none} without a "
        f"verdict (guard provisional until they are reviewed blind)",
        f"interpretation guard triggered (report as 'predicts the USGS ice flag'): {guard}", f"DECISION: {verdict}"])
    (RES / "weather_fusion_decision.txt").write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
