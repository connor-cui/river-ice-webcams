# AI-assisted (Claude), 2026-12-02, see ai_log.md
"""M4, Anchor Cross-Attention Network (docs/methods_plan.md amendment 1, frozen 86145cd before running).

Frozen DINOv2-S vision transformer -> 128 regional patch tokens (2x2-pooled 16x32 grid) for the photo (x) and for its
camera-winter's October anchor (a = mean of the anchor frames kept by M1's filter). Trainable network:
  per region  h_i = GELU(W [x_i, x_i - a_i, x_i * a_i])      (1152 -> 64, dropout 0.25)
  gated attention pooling (Ilse et al. 2018): w_i = softmax(v^T (tanh(V h_i) * sigmoid(U h_i)))
  logit = c^T sum_i w_i h_i
Class-weighted BCE, AdamW lr 1e-3 wd 1e-2, 60 epochs, batch 64, 5 seeds averaged. Variants:
  a full (main) | b no anchor (regions [x] only = attention-MIL) | c placebo: random other camera's anchor
Rows without an anchor fall back to v1 (variants a, c).
  python method_acan.py dev   -> results/methods_acan_dev.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import methods_base as mb  # noqa: E402
import methods_eval as me  # noqa: E402
MIN_FRAMES = 5   # same anchor rule as M1 (method_sar.py)

U = me.U
EPOCHS, BATCH, LR, WD, SEEDS, HID = 60, 64, 1e-3, 1e-2, 5, 64
torch.set_num_threads(8)


def load_patches(ctx, anchors=True):
    lk = pd.read_csv(U / "patch_lab_keys.csv").key.tolist()
    ctx._pl = np.load(U / "patch_lab.npy", mmap_mode="r")
    ctx._pl_idx = {k: i for i, k in enumerate(lk)}
    ctx._anc, ctx._anc_cam = {}, {}
    if not anchors:
        return
    ak = pd.read_csv(U / "patch_anchor_keys.csv").key.tolist()
    PA = np.load(U / "patch_anchor.npy", mmap_mode="r")
    aidx = {k: i for i, k in enumerate(ak)}
    un = ctx.un[(ctx.un.kind == "anchors") & ctx.un.key.isin(aidx)]
    anc, anc_cam = {}, {}

    def robust_mean(keys):
        E = np.stack([ctx.un_emb[k][:384] for k in keys])
        m0 = np.median(E, 0)
        c = (E @ m0) / (np.linalg.norm(E, axis=1) * np.linalg.norm(m0) + 1e-9)
        kept = [k for k, cc in zip(keys, c) if cc >= np.percentile(c, 10)]
        return np.mean(np.stack([PA[aidx[k]].astype(np.float32) for k in kept]), 0)
    for (cam, w), g in un.groupby(["camera", "winter"]):
        if len(g) >= MIN_FRAMES:
            anc[(cam, w)] = robust_mean(g.key.tolist())
    for cam, g in un.groupby("camera"):
        if len(g) >= MIN_FRAMES:
            anc_cam[cam] = robust_mean(g.key.tolist())
    ctx._anc, ctx._anc_cam = anc, anc_cam


class Net(nn.Module):
    def __init__(self, d_in):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(d_in, HID), nn.GELU(), nn.Dropout(0.25))
        self.V, self.U, self.v = nn.Linear(HID, 32), nn.Linear(HID, 32), nn.Linear(32, 1)
        self.out = nn.Linear(HID, 1)

    def forward(self, x):
        h = self.proj(x)
        a = self.v(torch.tanh(self.V(h)) * torch.sigmoid(self.U(h))).squeeze(-1)
        w = torch.softmax(a, dim=1)
        return self.out((w.unsqueeze(-1) * h).sum(1)).squeeze(-1), w


class ACAN:
    def __init__(self, variant="a", seed=0, calibrate=False):
        """calibrate (refinement round 2, post-hoc, from the diagnostics: calibration slope 0.28 = over-confident):
        fit a class-balanced Platt map on cross-fitted inner-fold logits of the training gages, then apply it."""
        self.v, self.seed, self.cal = variant, seed, calibrate

    def _anchor(self, cam, w, ctx):
        if self.v == "c":                      # placebo: a fixed random OTHER camera (stable across runs)
            import zlib
            cams = [c for c in sorted(ctx._anc_cam) if c != cam]
            other = cams[np.random.default_rng(zlib.crc32(cam.encode())).integers(len(cams))]
            return ctx._anc_cam.get(other)
        return ctx._anc.get((cam, w), ctx._anc_cam.get(cam))

    def _inputs(self, rows, ctx):
        X = np.stack([ctx._pl[ctx._pl_idx[k]] for k in rows.image_key]).astype(np.float32)
        if self.v == "b":
            return X, np.ones(len(rows), bool)
        ok, out = np.zeros(len(rows), bool), np.zeros((len(rows), 128, 3 * 384), np.float32)
        for i, r in enumerate(rows.itertuples()):
            a = self._anchor(r.camera, r.winter, ctx)
            if a is not None:
                ok[i] = True
                out[i] = np.concatenate([X[i], X[i] - a, X[i] * a], 1)
        return out, ok

    def fit(self, tr, ctx, targets=None):
        """targets: optional soft labels in [0, 1] (method M5); default the crew labels."""
        self.platt = None
        if self.cal:
            from sklearn.linear_model import LogisticRegression
            from sklearn.model_selection import GroupKFold
            lg, yy, keep = np.full(len(tr), np.nan), tr.y.to_numpy(), np.zeros(len(tr), bool)
            for itr, ite in GroupKFold(3).split(tr, yy, tr.group):
                sub = ACAN(self.v, self.seed + 7).fit(tr.iloc[itr].reset_index(drop=True), ctx,
                                                       None if targets is None else np.asarray(targets)[itr])
                z, ok = sub.logits(tr.iloc[ite].reset_index(drop=True), ctx)
                lg[ite[ok]], keep[ite[ok]] = z[ok], True
            self.platt = LogisticRegression(C=1e6, class_weight="balanced").fit(lg[keep][:, None], yy[keep])
        if self.v != "b":
            self.fb = mb.V1().fit(tr, ctx)
        X, ok = self._inputs(tr, ctx)
        yy = tr.y.to_numpy() if targets is None else np.asarray(targets)
        X, y = X[ok], yy[ok].astype(np.float32)
        self.mu, self.sd = X.reshape(-1, X.shape[-1]).mean(0), X.reshape(-1, X.shape[-1]).std(0) + 1e-6
        Xt = torch.from_numpy((X - self.mu) / self.sd)
        yt = torch.from_numpy(y)
        pw = torch.tensor((1 - y.mean()) / max(y.mean(), 1e-6))
        self.nets = []
        for s in range(SEEDS):
            torch.manual_seed(1000 * self.seed + s)
            net = Net(Xt.shape[-1])
            opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WD)
            lossf = nn.BCEWithLogitsLoss(pos_weight=pw)
            for _ in range(EPOCHS):
                net.train()
                perm = torch.randperm(len(Xt))
                for i in range(0, len(Xt), BATCH):
                    b = perm[i:i + BATCH]
                    opt.zero_grad()
                    lossf(net(Xt[b])[0], yt[b]).backward()
                    opt.step()
            net.eval()
            self.nets.append(net)
        return self

    def logits(self, rows, ctx):
        X, ok = self._inputs(rows, ctx)
        z = np.full(len(rows), np.nan)
        if ok.any():
            Xt = torch.from_numpy((X[ok] - self.mu) / self.sd)
            with torch.no_grad():
                z[ok] = torch.stack([net(Xt)[0] for net in self.nets]).mean(0).numpy()
        return z, ok

    def predict(self, rows, ctx, return_attn=False):
        if self.platt is not None and not return_attn:
            z, ok = self.logits(rows, ctx)
            p = self.fb.predict(rows, ctx) if self.v != "b" else np.zeros(len(rows))
            if ok.any():
                p[ok] = self.platt.predict_proba(z[ok][:, None])[:, 1]
            return p
        X, ok = self._inputs(rows, ctx)
        p = self.fb.predict(rows, ctx) if self.v != "b" else np.zeros(len(rows))
        if ok.any():
            Xt = torch.from_numpy((X[ok] - self.mu) / self.sd)
            with torch.no_grad():
                outs = [net(Xt) for net in self.nets]
            # class-weighted training centres the logit on a 50% prior, like v1's balanced logistic regression
            p[ok] = torch.sigmoid(torch.stack([o[0] for o in outs]).mean(0)).numpy()
            if return_attn:
                return p, torch.stack([o[1] for o in outs]).mean(0).numpy(), ok
        return p


def dev_run(variants=("a", "b", "c")):
    dev, _ = me.table()
    need_anchor = any(v != "b" for v in variants)
    ctx = me.Ctx(unlabelled=need_anchor)
    load_patches(ctx, need_anchor)
    have = np.array([(r.camera, r.winter) in ctx._anc or r.camera in ctx._anc_cam for r in dev.itertuples()])
    print(f"dev rows with an anchor: {have.mean():.3f}", flush=True)
    rows = []
    base_row, base = me.dev_report("v1", mb.V1, dev, ctx)
    rows.append(base_row)
    names = {"a": "ACAN-a full (main)", "b": "ACAN-b no anchor (attention-MIL)", "c": "placebo random-camera anchor"}
    for v in variants:
        r, ps = me.dev_report(names[v], lambda v=v: ACAN(v), dev, ctx, base=base)
        rows.append(r)
        print(f"{names[v]:34s} BA {r['ba']:.4f} dBA {r['d_ba']:+.4f} (min {r['d_ba_min']:+.4f}) "
              f"[{r['d_ba_lo']:+.4f}, {r['d_ba_hi']:+.4f}] AUROC {r['auroc']:.4f} "
              f"[dAUROC {r['d_auroc_lo']:+.4f}, {r['d_auroc_hi']:+.4f}] ECE {r['ece']:.3f}", flush=True)
        np.save(me.RES.parent / "data" / "unlab" / f"acan_{v}_oof.npy", np.stack([ps[k] for k in ps]))
    tag = "" if need_anchor else "_b"
    pd.DataFrame(rows).to_csv(me.RES / f"methods_acan_dev{tag}.csv", index=False)


def refine2():
    """Refinement round 2 (post-hoc): calibrated versions of ACAN-a and ACAN-b."""
    dev, _ = me.table()
    ctx = me.Ctx()
    load_patches(ctx, True)
    _, base = me.dev_report("v1", mb.V1, dev, ctx)
    rows = []
    for name, fac in [("ACAN-a calibrated (R2)", lambda: ACAN("a", calibrate=True)),
                      ("ACAN-b calibrated (R2)", lambda: ACAN("b", calibrate=True))]:
        r, ps = me.dev_report(name, fac, dev, ctx, base=base)
        rows.append(r)
        print(f"{name:26s} BA {r['ba']:.4f} dBA {r['d_ba']:+.4f} (min {r['d_ba_min']:+.4f}) [{r['d_ba_lo']:+.4f}, "
              f"{r['d_ba_hi']:+.4f}] AUROC {r['auroc']:.4f} [{r['d_auroc_lo']:+.4f}, {r['d_auroc_hi']:+.4f}] "
              f"precision {r['precision']:.3f} recall {r['recall']:.3f} logloss {r['logloss']:.3f} ECE {r['ece']:.3f}",
              flush=True)
    pd.DataFrame(rows).assign(post_hoc=True).to_csv(me.RES / "methods_acan_refine2.csv", index=False)


if __name__ == "__main__":
    if sys.argv[1] == "refine2":
        refine2()
    elif sys.argv[1] == "dev":
        dev_run(tuple(sys.argv[2]) if len(sys.argv) > 2 else ("a", "b", "c"))
