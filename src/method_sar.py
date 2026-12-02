# AI-assisted (Claude), 2026-12-02, see ai_log.md
"""M1, Seasonal Anchor Residuals (docs/methods_plan.md, frozen dccf3f4 before running).

Each camera-winter gets a label-free open-water reference: the robust median of its own Oct 15-31 noon embeddings
(DINOv2-S CLS, the same features as v1). A photo is described by how it differs from that reference.
  (a) r = z - anchor          (main variant, fixed in advance)
  (b) [z, r]
  (c) [z, s],  s = (1 - cos(z, anchor)) / spread of the anchor frames
Placebos: anchor from a random other camera (same winter when possible); camera's whole-season mean (camera-winters
with daily frames only); one global anchor (must equal v1).
Rows with no anchor fall back to v1's prediction (the fallback model is trained on the same training rows).
  python method_sar.py dev          # all variants and placebos on dev, 3 fold assignments -> results/methods_sar_dev.csv
  python method_sar.py heldout NAME # one frozen variant, scored once on locked test + winter 2022-23
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lr_cv  # noqa: E402
import methods_base as mb  # noqa: E402
import methods_eval as me  # noqa: E402

RES = me.RES
MIN_FRAMES = 5


def robust_anchor(E):
    m0 = np.median(E, 0)
    c = (E @ m0) / (np.linalg.norm(E, axis=1) * np.linalg.norm(m0) + 1e-9)
    keep = E[c >= np.percentile(c, 10)]
    a = np.median(keep, 0)
    ca = (keep @ a) / (np.linalg.norm(keep, axis=1) * np.linalg.norm(a) + 1e-9)
    return a, max(float(np.std(1 - ca)), 1e-3)


class Anchors:
    """anchor[(camera, winter)] = (vector, spread, source) with fallback to the camera's other winters."""

    def __init__(self, ctx, kind="anchors"):
        un = ctx.un[ctx.un.kind == kind]
        E = {k: v[:384] for k, v in ctx.un_emb.items()}
        self.cw, self.cam = {}, {}
        for (cam, w), g in un.groupby(["camera", "winter"]):
            X = np.stack([E[k] for k in g.key])
            if len(X) >= MIN_FRAMES:
                self.cw[(cam, w)] = robust_anchor(X)
        for cam, g in un.groupby("camera"):
            X = np.stack([E[k] for k in g.key])
            if len(X) >= MIN_FRAMES:
                self.cam[cam] = robust_anchor(X)

    def get(self, cam, w):
        if (cam, w) in self.cw:
            return self.cw[(cam, w)]
        return self.cam.get(cam)


class SAR:
    def __init__(self, variant="a", anchor_mode="own", seed=0):
        self.variant, self.mode, self.seed = variant, anchor_mode, seed

    def _anchor_table(self, rows, ctx):
        A = ctx._sar_anchors if self.mode != "season" else ctx._sar_season
        out = []
        cams = sorted({c for c, _ in A.cw} | set(A.cam))
        rng = np.random.default_rng(self.seed)
        perm = {c: cams[(i + 1 + rng.integers(len(cams) - 1)) % len(cams)] for i, c in enumerate(cams)}
        for r in rows.itertuples():
            cam = perm.get(r.camera, r.camera) if self.mode == "random" else r.camera
            a = A.get(cam, r.winter)
            if self.mode == "random" and a is None:
                a = A.cam.get(cam)
            out.append(a)
        return out

    def _feats(self, rows, ctx):
        Z = ctx.X(rows, "cls")
        anc = self._anchor_table(rows, ctx)
        ok = np.array([a is not None for a in anc])
        F = np.full((len(rows), {"a": 384, "b": 768, "c": 385, "d": 768}[self.variant]), np.nan)
        for i, a in enumerate(anc):
            if a is None:
                continue
            v, sp = a
            z = Z[i]
            if self.variant == "a":
                F[i] = z - v
            elif self.variant == "b":
                F[i] = np.r_[z, z - v]
            elif self.variant == "c":
                cs = z @ v / (np.linalg.norm(z) * np.linalg.norm(v) + 1e-9)
                F[i] = np.r_[z, (1 - cs) / sp]
            else:                               # d (post-hoc R3): scale-free change, [z_hat, z_hat - a_hat]
                zh, vh = z / np.linalg.norm(z), v / np.linalg.norm(v)
                F[i] = np.r_[zh, zh - vh]
        return F, ok

    def fit(self, tr, ctx):
        self.fb = mb.V1().fit(tr, ctx)
        F, ok = self._feats(tr, ctx)
        y, g = tr.y.to_numpy()[ok], tr.group.to_numpy()[ok]
        self.C = lr_cv.choose_C(F[ok], y, g)
        self.f = lr_cv.Features().fit(F[ok])
        self.clf = lr_cv._fit(self.f.transform(F[ok]), y, self.C)
        self.train_cov = ok.mean()
        return self

    def predict(self, rows, ctx):
        p = self.fb.predict(rows, ctx)
        F, ok = self._feats(rows, ctx)
        if ok.any():
            p[ok] = self.clf.predict_proba(self.f.transform(F[ok]))[:, 1]
        return p


class Ens:
    """Post-hoc R2: mean logit of v1 (absolute view) and SAR-a (change view)."""

    def fit(self, tr, ctx):
        self.a, self.b = mb.V1().fit(tr, ctx), SAR("a").fit(tr, ctx)
        return self

    def predict(self, rows, ctx):
        lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))  # noqa: E731
        return 1 / (1 + np.exp(-(lg(self.a.predict(rows, ctx)) + lg(self.b.predict(rows, ctx))) / 2))


def refine1():
    dev, _ = me.table()
    ctx = me.Ctx()
    prep(ctx)
    _, base = me.dev_report("v1", mb.V1, dev, ctx)
    rows = []
    for name, fac in [("R2 mean-logit v1 + SAR-a", Ens), ("R3 SAR-d scale-free [z,r]", lambda: SAR("d"))]:
        r, ps = me.dev_report(name, fac, dev, ctx, base=base)
        r["gage_ratio"], r["gage_p"] = gage_ratio(dev, ps["fold"])
        rows.append(r)
        print(f"{name:28s} BA {r['ba']:.4f} dBA {r['d_ba']:+.4f} (min {r['d_ba_min']:+.4f}) [{r['d_ba_lo']:+.4f}, "
              f"{r['d_ba_hi']:+.4f}] AUROC {r['auroc']:.4f} [{r['d_auroc_lo']:+.4f}, {r['d_auroc_hi']:+.4f}] "
              f"Brier {r['brier']:.4f} MCC {r['mcc']:.4f} gage ratio {r['gage_ratio']:.2f}", flush=True)
    pd.DataFrame(rows).assign(post_hoc=True).to_csv(RES / "methods_sar_refine1.csv", index=False)


def prep(ctx):
    ctx._sar_anchors = Anchors(ctx, "anchors")
    ctx._sar_season = Anchors(ctx, "daily") if (ctx.un.kind == "daily").any() else None


def coverage(rows, ctx, kind="anchors"):
    A = ctx._sar_anchors if kind == "anchors" else ctx._sar_season
    return np.array([A.get(r.camera, r.winter) is not None for r in rows.itertuples()])


def gage_ratio(dev, p, n_perm=2000, seed=0):
    """Depth round H statistic: variance of per-gage error rate vs permutation null (within label x set)."""
    rng = np.random.default_rng(seed)
    e = ((p >= .5).astype(int) != dev.y).to_numpy().astype(float)
    big = dev.group.map(dev.group.value_counts()) >= 5
    gi = dev.group[big].astype("category").cat.codes.to_numpy()
    err = e[big.to_numpy()]
    ys = dev.y[big].to_numpy()
    obs = np.var(np.bincount(gi, err) / np.bincount(gi), ddof=1)
    null = []
    for _ in range(n_perm):
        x = err.copy()
        for c in (0, 1):
            ix = np.where(ys == c)[0]
            x[ix] = rng.permutation(x[ix])
        null.append(np.var(np.bincount(gi, x) / np.bincount(gi), ddof=1))
    return obs / np.mean(null), (1 + np.sum(np.array(null) >= obs)) / (1 + n_perm)


def dev_run():
    dev, _ = me.table()
    ctx = me.Ctx()
    prep(ctx)
    cov = coverage(dev, ctx)
    print(f"dev rows with an own anchor (or camera fallback): {cov.mean():.3f}", flush=True)
    rows, base_row = [], None
    base_row, base = me.dev_report("v1", mb.V1, dev, ctx)
    base_row.update(gage_ratio=gage_ratio(dev, base["fold"])[0])
    rows.append(base_row)
    cands = [("SAR-a (main)", lambda: SAR("a")), ("SAR-b [z,r]", lambda: SAR("b")), ("SAR-c [z,s]", lambda: SAR("c")),
             ("placebo random-camera anchor", lambda: SAR("a", "random"))]
    for name, fac in cands:
        r, ps = me.dev_report(name, fac, dev, ctx, base=base)
        r["gage_ratio"], r["gage_p"] = gage_ratio(dev, ps["fold"])
        rows.append(r)
        print(f"{name:32s} BA {r['ba']:.4f} dBA {r['d_ba']:+.4f} (min {r['d_ba_min']:+.4f}) "
              f"[{r['d_ba_lo']:+.4f}, {r['d_ba_hi']:+.4f}] AUROC {r['auroc']:.4f} gage ratio {r['gage_ratio']:.2f}",
              flush=True)
    # anchored subset only (no fallback rows), main variant vs v1
    sub = dev[cov].reset_index(drop=True)
    p_own = me.oof(lambda: SAR("a"), dev, ctx, "fold")
    pb = base["fold"][cov]
    m_a, m_b = me.metrics(sub.y, p_own[cov]), me.metrics(sub.y, pb)
    lo, hi = me.paired_boot(sub, p_own[cov], pb, "ba")
    rows.append({"method": "SAR-a on anchored rows only (locked folds)", "n": len(sub), "ba": m_a["ba"],
                 "auroc": m_a["auroc"], "d_ba": m_a["ba"] - m_b["ba"], "d_ba_lo": lo, "d_ba_hi": hi})
    print(f"anchored subset n {len(sub)}: SAR-a BA {m_a['ba']:.4f} vs v1 {m_b['ba']:.4f} [{lo:+.4f}, {hi:+.4f}]")
    if ctx._sar_season is not None:
        sc = coverage(dev, ctx, "daily") & cov
        if sc.sum() > 50:
            ss = dev[sc].reset_index(drop=True)
            r1, p1 = me.dev_report("placebo season-mean anchor (subset)", lambda: SAR("a", "season"), dev, ctx, base=base,
                                   folds=("fold",))
            ma = me.metrics(ss.y, p1["fold"][sc])
            mo = me.metrics(ss.y, p_own[sc])
            rows.append({"method": "season-mean anchor vs own Oct anchor (subset)", "n": int(sc.sum()),
                         "ba": ma["ba"], "ba_own_anchor": mo["ba"]})
            print(f"subset with daily frames n {sc.sum()}: season-mean anchor BA {ma['ba']:.4f} vs Oct anchor {mo['ba']:.4f}")
    pd.DataFrame(rows).to_csv(RES / "methods_sar_dev.csv", index=False)


if __name__ == "__main__":
    {"dev": dev_run, "refine1": refine1}[sys.argv[1]]()
