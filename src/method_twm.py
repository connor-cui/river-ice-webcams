# AI-assisted (Claude), 2026-12-02, see ai_log.md
"""M2, Temporal Witness Model (docs/methods_plan.md, frozen dccf3f4 before running).

Hidden daily ice state x_t per camera-winter (Nov 1 - Apr 30), sticky Markov chain (stay 0.98). Three witnesses:
  image   : cross-fitted logistic head on DINOv2-S CLS (the head used for a camera never saw that camera's group),
            tempered scaled likelihood (p / prior) ** 0.5
  crew    : the visit label, with per-class flip rates (Beta(2, 18) prior)
  qualifier: USGS daily discharge qualifier proxy (amendment 1), per-class flip rates (Beta(2, 8) prior)
EM, 10 rounds: forward-backward -> refit flip rates and the head (labelled photos with soft targets from the
posterior on their visit day; unlabelled daily frames with posterior >= 0.9 or <= 0.1 as targets).
The scored model is the head alone (inductive): it predicts held-out-fold photos from the image only.
Variants: a full | b no unlabelled frames | c no qualifier | d no temporal coupling (stay 0.5).
Placebo: e shuffled qualifier days (within camera-winter).
  python method_twm.py dev   -> results/methods_twm_dev.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_utils as ev  # noqa: E402
import lr_cv  # noqa: E402
import methods_base as mb  # noqa: E402
import methods_eval as me  # noqa: E402

PRIOR, TEMPER, STAY, ITERS = 0.212, 0.5, 0.98, 10
A_CREW, A_QUAL = (2, 18), (2, 8)


def seq_data(ctx):
    """Per camera-winter with daily frames: day index, frame keys, qualifier series."""
    d = ctx.un[ctx.un.kind == "daily"].copy()
    q = pd.read_csv(me.U / "usgs_daily.csv")
    q["day"] = pd.to_datetime(q.day).dt.date
    qd = {(s, dd): v for s, dd, v in zip(q.site, q.day, q.ice)}
    out = {}
    for (cam, w), g in d.groupby(["camera", "winter"]):
        y0 = int(w[:4])
        days = pd.date_range(f"{y0}-11-01", f"{y0 + 1}-04-30", freq="D").date
        site = g.site.iloc[0]
        out[(cam, w)] = {"days": days, "site": site,
                         "frames": {pd.Timestamp(dd).date(): k for dd, k in zip(g.day, g.key)},
                         "qual": np.array([qd.get((site, dd), np.nan) for dd in days], float)}
    return out


def fwd_bwd(L, stay):
    """L: (n, 2) observation likelihoods. Returns posterior P(ice) per day."""
    n = len(L)
    A = np.array([[stay, 1 - stay], [1 - stay, stay]])
    a = np.zeros((n, 2))
    a[0] = np.array([1 - PRIOR, PRIOR]) * L[0]
    a[0] /= a[0].sum()
    for t in range(1, n):
        a[t] = (a[t - 1] @ A) * L[t]
        a[t] /= a[t].sum()
    b = np.ones((n, 2))
    for t in range(n - 2, -1, -1):
        b[t] = A @ (L[t + 1] * b[t + 1])
        b[t] /= b[t].sum()
    post = a * b
    return post[:, 1] / post.sum(1)


def fit_lr(X, y, w, C):
    cw = ev.class_weights(np.round(y).astype(int)) if len(set(np.round(y))) == 2 else None
    sw = w * np.where(y >= .5, cw[1], cw[0]) if cw else w
    return LogisticRegression(C=C, max_iter=5000).fit(X, (y >= .5).astype(int), sample_weight=sw)


class TWM:
    def __init__(self, variant="a", seed=0):
        self.v, self.seed = variant, seed
        self.stay = 0.5 if variant == "d" else STAY

    def _image_L(self, p):
        # The head is a class-balanced logistic regression, so its p already corresponds to a 50% prior:
        # scaled likelihood = p / 0.5. (Run 1 divided by the 21% dev prior, which double-counts the class
        # weighting and inflates ice evidence about 2x per frame; fixed 2026-12-02 as a bug, not a tuning choice.)
        p = np.clip(p, 1e-4, 1 - 1e-4)
        return np.c_[((1 - p) / 0.5) ** TEMPER, (p / 0.5) ** TEMPER]

    def fit(self, tr, ctx):
        Xl = ctx.X(tr, "cls")
        yl = tr.y.to_numpy().astype(float)
        g = tr.group.to_numpy()
        self.C = lr_cv.choose_C(Xl, yl.astype(int), g)
        self.f = lr_cv.Features().fit(Xl)
        Zl = self.f.transform(Xl)
        S = {k: v for k, v in ctx._twm_seq.items() if k[0] in set(tr.camera)}
        rng = np.random.default_rng(self.seed)
        if self.v == "e":
            for v in S.values():
                v["qual"] = rng.permutation(v["qual"])
        # cross-fitting parts over gage groups
        ug = np.unique(g)
        part = dict(zip(ug, rng.permutation(len(ug)) % 5))
        tr_part = np.array([part[x] for x in g])
        cam_part = {c: part[gg] for c, gg in zip(tr.camera, g)}
        vis = {}
        for i, r in enumerate(tr.itertuples()):
            vis.setdefault((r.camera, r.winter), []).append(i)
        uk = {k: [kk for kk in v["frames"].values()] for k, v in S.items()}
        Zu = {k: self.f.transform(np.stack([ctx.un_emb[x][:384] for x in v])) if v else None for k, v in uk.items()}
        soft = yl.copy()                              # targets for labelled photos
        flip = {"crew": np.array([0.1, 0.1]), "qual": np.array([0.2, 0.2])}   # P(witness wrong | state open/ice)
        self.flip_hist = []
        u_X, u_y = None, None
        for it in range(ITERS + 1):
            heads = []
            for k in range(5):
                m = tr_part != k
                Xh, yh, wh = Zl[m], soft[m], np.ones(m.sum())
                if u_X is not None and self.v != "b":
                    um = u_part != k
                    Xh, yh, wh = np.r_[Xh, u_X[um]], np.r_[yh, u_y[um]], np.r_[wh, np.full(um.sum(), 0.5)]
                heads.append(fit_lr(Xh, yh, wh, self.C))
            if it == ITERS:
                break
            cnt = {"crew": np.zeros((2, 2)), "qual": np.zeros((2, 2))}   # [state, witness says ice]
            new_soft = yl.copy()
            uX, uy, up = [], [], []
            for key, s in S.items():
                cam = key[0]
                if cam not in cam_part:
                    continue
                h = heads[cam_part[cam]]
                n = len(s["days"])
                L = np.ones((n, 2))
                didx = {dd: i for i, dd in enumerate(s["days"])}
                frames = [(didx[dd], j) for j, dd in enumerate(s["frames"]) if dd in didx]
                if frames and Zu[key] is not None:
                    pu = h.predict_proba(Zu[key])[:, 1]
                    for t, j in frames:
                        L[t] *= self._image_L(pu[j:j + 1])[0]
                vrows = []
                for i in vis.get(key, []):
                    dd = pd.Timestamp(tr.image_time_utc.iloc[i]).tz_convert("UTC").date()
                    if dd in didx:
                        t = didx[dd]
                        pl = h.predict_proba(Zl[i:i + 1])[:, 1]
                        L[t] *= self._image_L(pl)[0]
                        c = yl[i]
                        L[t] *= np.array([flip["crew"][0] if c == 1 else 1 - flip["crew"][0],
                                          1 - flip["crew"][1] if c == 1 else flip["crew"][1]])
                        vrows.append((i, t))
                if self.v != "c":
                    for t, qv in enumerate(s["qual"]):
                        if not np.isnan(qv):
                            L[t] *= np.array([flip["qual"][0] if qv == 1 else 1 - flip["qual"][0],
                                              1 - flip["qual"][1] if qv == 1 else flip["qual"][1]])
                post = fwd_bwd(L, self.stay)
                for i, t in vrows:
                    new_soft[i] = post[t]
                    cnt["crew"][1, int(yl[i])] += post[t]
                    cnt["crew"][0, int(yl[i])] += 1 - post[t]
                for t, qv in enumerate(s["qual"]):
                    if not np.isnan(qv):
                        cnt["qual"][1, int(qv)] += post[t]
                        cnt["qual"][0, int(qv)] += 1 - post[t]
                for t, j in frames:
                    if post[t] >= 0.9 or post[t] <= 0.1:
                        uX.append(Zu[key][j])
                        uy.append(float(post[t] >= .5))
                        up.append(cam_part[cam])
            for w_, (a0, b0) in (("crew", A_CREW), ("qual", A_QUAL)):
                c = cnt[w_]
                flip[w_] = np.array([(c[0, 1] + a0) / (c[0].sum() + a0 + b0),       # open state, witness says ice
                                     (c[1, 0] + a0) / (c[1].sum() + a0 + b0)])      # ice state, witness says open
            self.flip_hist.append({k: v.copy() for k, v in flip.items()})
            soft = new_soft
            if uX:
                u_X, u_y, u_part = np.array(uX), np.array(uy), np.array(up)
        Xh, yh, wh = Zl, soft, np.ones(len(Zl))
        if u_X is not None and self.v != "b":
            Xh, yh, wh = np.r_[Xh, u_X], np.r_[yh, u_y], np.r_[wh, np.full(len(u_y), 0.5)]
        self.head = fit_lr(Xh, yh, wh, self.C)
        self.flip = flip
        self.n_unlab = 0 if u_X is None else len(u_y)
        self.n_soft_changed = int(((soft >= .5) != (yl >= .5)).sum())
        return self

    def predict(self, rows, ctx):
        return self.head.predict_proba(self.f.transform(ctx.X(rows, "cls")))[:, 1]


def dev_run(variants=("a", "b", "c", "d", "e")):
    dev, _ = me.table()
    ctx = me.Ctx()
    ctx._twm_seq = seq_data(ctx)
    print(f"camera-winters with daily frames: {len(ctx._twm_seq)}", flush=True)
    rows = []
    base_row, base = me.dev_report("v1", mb.V1, dev, ctx)
    rows.append(base_row)
    names = {"a": "TWM-a full (main)", "b": "TWM-b no unlabelled frames", "c": "TWM-c no qualifier",
             "d": "TWM-d no temporal coupling", "e": "placebo shuffled qualifier"}
    for v in variants:
        fitted = []

        def fac(v=v):
            m = TWM(v)
            fitted.append(m)
            return m
        r, ps = me.dev_report(names[v], fac, dev, ctx, base=base)
        r["crew_flip_open"] = float(np.mean([m.flip["crew"][0] for m in fitted]))
        r["crew_flip_ice"] = float(np.mean([m.flip["crew"][1] for m in fitted]))
        r["qual_flip_open"] = float(np.mean([m.flip["qual"][0] for m in fitted]))
        r["qual_flip_ice"] = float(np.mean([m.flip["qual"][1] for m in fitted]))
        r["n_unlab"] = float(np.mean([m.n_unlab for m in fitted]))
        r["n_labels_flipped"] = float(np.mean([m.n_soft_changed for m in fitted]))
        rows.append(r)
        print(f"{names[v]:30s} BA {r['ba']:.4f} dBA {r['d_ba']:+.4f} (min {r['d_ba_min']:+.4f}) "
              f"[{r['d_ba_lo']:+.4f}, {r['d_ba_hi']:+.4f}] AUROC {r['auroc']:.4f} ECE {r['ece']:.3f} "
              f"crew flips open/ice {r['crew_flip_open']:.3f}/{r['crew_flip_ice']:.3f} "
              f"labels flipped {r['n_labels_flipped']:.0f} unlab {r['n_unlab']:.0f}", flush=True)
    pd.DataFrame(rows).to_csv(me.RES / "methods_twm_dev.csv", index=False)


if __name__ == "__main__":
    {"dev": dev_run}[sys.argv[1]]()
