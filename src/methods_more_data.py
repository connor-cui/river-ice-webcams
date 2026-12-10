# AI-assisted (Claude), 2026-12-10, see ai_log.md
"""More labelled data, docs/methods_plan.md amendment 7 (frozen before running). Dev only.
  D1  extra crew-free frames of the same visit as extra training rows (same label, group and fold)
  D2  USGS "Ice - Shore" / "Ice - Anchor" visits at development gages (already paired and cropped by the project's
      pairing rules; QC'd and embedded here): how v1 scores them, adding them to training as "not ice cover", and an
      "any ice" view.
  python methods_more_data.py -> results/methods_more_data_dev.csv, results/methods_more_data_summary.txt
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lr_cv  # noqa: E402
import methods_base as mb  # noqa: E402
import methods_eval as me  # noqa: E402

ROOT = me.ROOT
MORE = ROOT / "data" / "more"


def extra_frames(ctx):
    f = pd.read_csv(ROOT / "data" / "extra_frames" / "frames.csv")
    z = np.load(ROOT / "data" / "improve" / "emb_vits14_cls.npz", allow_pickle=True)
    emb = dict(zip(z["keys"], z["emb"].astype(np.float32)))
    f = f[f.qc_pass & f.extra_key.isin(emb)]
    ctx._extra = {k: [emb[e] for e in g.extra_key] for k, g in f.groupby("image_key")}


def shore_photos(dev):
    """Shore/anchor photos at development gage groups, QC'd and embedded with DINOv2-S CLS (cached)."""
    import qc_images as qc
    m = pd.read_csv(ROOT / "data" / "processed" / "manifest.csv")
    sh = m[m.label.isin(["shore", "anchor"])].copy()
    s = pd.read_csv(me.RES / "splits.csv").drop_duplicates("site").set_index("site")
    sh["split"], sh["group"] = sh.site.map(s.split), sh.site.map(s.group)
    sh = sh[sh.split == "dev"].reset_index(drop=True)
    MORE.mkdir(parents=True, exist_ok=True)
    cache = MORE / "emb_shore_s_cls.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        emb = dict(zip(z["keys"], z["emb"]))
        qcp = dict(zip(z["keys"], z["qc"]))
    else:
        import torch
        from PIL import Image
        import phase2_models as pm
        torch.set_num_threads(8)
        bb = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14").eval()
        emb, qcp = {}, {}
        for k in sh.image_key:
            raw = next((Path(b) / k for b in (ROOT / "data" / "raw" / "images", ROOT / "data" / "processed" / "images")
                        if (Path(b) / k).exists()), None)
            flag = qc.flag(qc.measure(raw, qc.crop_px_for(k), qc.bottom_px_for(k))[1]) if raw else "missing"
            qcp[k] = flag
            with torch.no_grad():
                x = pm.EVAL_TF(Image.open(ROOT / "data" / "processed" / "images_crop100" / k).convert("RGB"))
                emb[k] = bb(x[None]).numpy()[0].astype(np.float32)
        np.savez(cache, keys=np.array(list(emb), dtype=object), emb=np.stack(list(emb.values())),
                 qc=np.array([qcp[k] for k in emb], dtype=object))
    sh["qc"] = sh.image_key.map(qcp).fillna("missing")
    sh = sh[sh.qc == ""].reset_index(drop=True)
    sh["emb"] = list(np.stack([emb[k] for k in sh.image_key]))
    g2f = {fc: dict(zip(dev.group, dev[fc])) for fc in ("fold", "fold_r1", "fold_r2")}
    for fc in g2f:
        sh[fc] = sh.group.map(g2f[fc])
    return sh.dropna(subset=["fold"]).reset_index(drop=True)


class Aug:
    """v1 recipe trained on originals + extra frames (weight w) [+ shore photos as y = 0]."""

    def __init__(self, w_extra=1.0, shore=None, use_extra=True):
        self.w, self.shore, self.use_extra = w_extra, shore, use_extra

    def fit(self, tr, ctx):
        X, y, g, w = [ctx.X(tr, "cls")], [tr.y.to_numpy()], [tr.group.to_numpy()], [np.ones(len(tr))]
        if self.use_extra:
            for k, yy, gg in zip(tr.image_key, tr.y, tr.group):
                ex = ctx._extra.get(k, [])
                if ex:
                    X.append(np.stack(ex)); y.append(np.full(len(ex), yy)); g.append(np.full(len(ex), gg))
                    w.append(np.full(len(ex), self.w))
        if self.shore is not None:
            sh = self.shore[self.shore.group.isin(set(tr.group))]
            if len(sh):
                X.append(np.stack(sh.emb)); y.append(np.zeros(len(sh), int)); g.append(sh.group.to_numpy())
                w.append(np.ones(len(sh)))
        X, y, g, w = np.vstack(X), np.concatenate(y), np.concatenate(g), np.concatenate(w)
        self.C = lr_cv.choose_C(X, y, g)
        self.f = lr_cv.Features().fit(X)
        cw = {1: 0.5 / y.mean(), 0: 0.5 / (1 - y.mean())}
        from sklearn.linear_model import LogisticRegression
        self.clf = LogisticRegression(C=self.C, max_iter=5000).fit(
            self.f.transform(X), y, sample_weight=w * np.where(y == 1, cw[1], cw[0]))
        return self

    def predict(self, rows, ctx):
        return self.clf.predict_proba(self.f.transform(ctx.X(rows, "cls")))[:, 1]

    def predict_emb(self, E):
        return self.clf.predict_proba(self.f.transform(E))[:, 1]


def main():
    dev, _ = me.table()
    ctx = me.Ctx(unlabelled=False)
    extra_frames(ctx)
    sh = shore_photos(dev)
    L, rows = [], []
    say = lambda s: (print(s, flush=True), L.append(s))  # noqa: E731
    say(f"extra frames available for {sum(1 for k in dev.image_key if k in ctx._extra)} of {len(dev)} dev photos "
        f"({sum(len(ctx._extra.get(k, [])) for k in dev.image_key)} frames); shore/anchor photos at dev gages passing "
        f"QC: {len(sh)} ({sh.label.value_counts().to_dict()})")
    base_row, base = me.dev_report("v1", mb.V1, dev, ctx)
    rows.append(base_row)
    for name, fac in [("D1a extra frames, weight 1 (main)", lambda: Aug(1.0)),
                      ("D1b extra frames, weight 0.5", lambda: Aug(0.5)),
                      ("D2ii shore photos as not-ice-cover (main)", lambda: Aug(use_extra=False, shore=sh)),
                      ("D1a + D2ii", lambda: Aug(1.0, shore=sh))]:
        r, ps = me.dev_report(name, fac, dev, ctx, base=base)
        rows.append(r)
        say(f"{name:42s} BA {r['ba']:.4f} dBA {r['d_ba']:+.4f} (min {r['d_ba_min']:+.4f}) [{r['d_ba_lo']:+.4f}, "
            f"{r['d_ba_hi']:+.4f}] AUROC {r['auroc']:.4f} precision {r['precision']:.3f} recall {r['recall']:.3f}")
    # D2 (i) and (iii): out-of-fold v1 scores of shore photos, locked folds
    p_sh = np.full(len(sh), np.nan)
    for k in sorted(dev.fold.unique()):
        m = mb.V1().fit(dev[dev.fold != k].reset_index(drop=True), ctx)
        idx = np.where(sh.fold == k)[0]
        if len(idx):
            p_sh[idx] = m.clf.predict_proba(m.f.transform(np.stack(sh.emb.iloc[idx])))[:, 1]
    sh["p_v1"] = p_sh
    say(f"D2i v1 on shore-ice photos (out-of-fold, n {len(sh)}): called ice-cover on {(p_sh >= .5).mean():.0%}; "
        f"median P {np.nanmedian(p_sh):.2f}")
    any_y = np.r_[dev.y.to_numpy(), np.ones(len(sh), int)]
    any_p = np.r_[base["fold"], p_sh]
    ma = me.metrics(any_y, any_p)
    say(f"D2iii 'any ice' view (cover + shore + anchor vs clear), v1 out-of-fold: BA {ma['ba']:.3f}, recall "
        f"{ma['recall']:.3f} (ice-cover-only recall {me.metrics(dev.y, base['fold'])['recall']:.3f}); descriptive")
    pd.DataFrame(rows).to_csv(me.RES / "methods_more_data_dev.csv", index=False)
    sh.drop(columns=["emb"]).to_csv(me.RES / "methods_more_data_shore_scores.csv", index=False)
    (me.RES / "methods_more_data_summary.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
