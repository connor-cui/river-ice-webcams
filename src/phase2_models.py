# AI-assisted (Claude), 2026-11-16, see ai_log.md
"""Phase 2 image models, run on Google Colab (GPU) via notebooks/phase2_colab.ipynb.

All models use the same 5 site-grouped DEV folds from splits.csv, class weights recomputed per
training fold, threshold 0.5, and are scored with eval_utils on: all dev / month-matched / Jan-Feb.
  1. probe:  frozen ResNet-18 or DINOv2-small embedding -> logistic regression
             (C chosen on an inner site-grouped split of each training fold)
  2. fusion: embedding -> PCA(32) fitted in the training fold, + sqrt(AFDD_net) -> logistic regression
  3. lpft:   ResNet-18, linear-probe 5 epochs then fine-tune all layers (LP-FT), early stopping on an
             inner site-grouped validation split; label smoothing 0.1; mild augmentation (no hue).
Input size is 224 x 448 (height x width): the cropped frames are ~2.4:1, so a square centre crop
would discard most of the river.
Everything is cached to OUT_DIR (Google Drive) so a disconnected Colab session can resume.
"""
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

import eval_utils as ev

H, W = 224, 448
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
CS = [0.001, 0.01, 0.1, 1.0, 10.0]


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_table(data_dir):
    """Dev rows of splits.csv joined with AFDD; y = 1 for ice."""
    data_dir = Path(data_dir)
    s = pd.read_csv(data_dir / "splits_dev.csv")
    v = pd.read_csv(data_dir / "visit_fdd_dev.csv")[["image_key", "afdd_net", "afdd_cum"]]
    d = s.merge(v, on="image_key", how="left")
    assert (d.split == "dev").all(), "package must contain dev rows only"
    d["y"] = (d.label == "ice").astype(int)
    return d.reset_index(drop=True)


# ---------------------------------------------------------------- images
EVAL_TF = transforms.Compose([transforms.Resize((H, W)), transforms.ToTensor(),
                              transforms.Normalize(MEAN, STD)])
TRAIN_TF = transforms.Compose([
    transforms.RandomResizedCrop((H, W), scale=(0.6, 1.0), ratio=(1.7, 2.4)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),   # no hue: colour matters for ice
    transforms.RandomRotation(5),
    transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


class Frames(Dataset):
    def __init__(self, df, img_dir, tf):
        self.keys, self.y = df.image_key.tolist(), df.y.tolist()
        self.img_dir, self.tf = Path(img_dir), tf

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, i):
        im = Image.open(self.img_dir / self.keys[i]).convert("RGB")
        return self.tf(im), self.y[i]


def device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def fetch_images(df, img_dir, crop_cfg, pause=0.05):
    """Download each 720-px frame from the public USGS S3 bucket and crop the overlay
    (same rule as qc_images.py: crop_cfg = {"default": 100, "overrides": {camId: px}}).
    Skips images already on disk, so it can be re-run after a disconnect."""
    import requests
    img_dir = Path(img_dir)
    s = requests.Session()
    s.headers["User-Agent"] = "student-river-ice-research/0.1"
    done = 0
    for key in df.image_key:
        dest = img_dir / key
        if dest.exists():
            continue
        for attempt in range(5):
            r = s.get("https://usgs-nims-images.s3.amazonaws.com/" + key, timeout=60)
            if r.status_code == 200:
                break
            time.sleep(5 * (attempt + 1))
        r.raise_for_status()
        im = Image.open(__import__("io").BytesIO(r.content)).convert("RGB")
        px = crop_cfg["overrides"].get(key.split("/")[1], crop_cfg["default"])
        dest.parent.mkdir(parents=True, exist_ok=True)
        im.crop((0, px, im.width, im.height)).save(dest, quality=95)
        done += 1
        time.sleep(pause)
    return done


# ---------------------------------------------------------------- 1. frozen embeddings
def backbone(name):
    if name == "resnet18":
        m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        m.fc = nn.Identity()
        return m
    if name == "dinov2_vits14":
        return torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")
    raise ValueError(name)


@torch.no_grad()
def embed(df, img_dir, name, out_dir, batch=64):
    """Embeddings for every row of df, cached as out_dir/emb_<name>.npz (keyed by image_key)."""
    cache = Path(out_dir) / f"emb_{name}.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        lookup = dict(zip(z["keys"], z["emb"]))
        if all(k in lookup for k in df.image_key):
            return np.stack([lookup[k] for k in df.image_key])
    m = backbone(name).to(device()).eval()
    nw = 2 if device() == "cuda" else 0  # worker processes break on Windows CPU runs
    dl = DataLoader(Frames(df, img_dir, EVAL_TF), batch_size=batch, num_workers=nw)
    out = []
    for x, _ in dl:
        out.append(m(x.to(device())).float().cpu().numpy())
    emb = np.concatenate(out)
    np.savez(cache, keys=df.image_key.values, emb=emb)
    return emb


def _fit_lr(X, y, C):
    return LogisticRegression(C=C, class_weight=ev.class_weights(y), max_iter=3000).fit(X, y)


def choose_C(X, y, groups, seed):
    """Pick C by balanced accuracy on an inner 3-fold site-grouped split of the training fold."""
    best, best_c = -1, CS[0]
    gkf = GroupKFold(n_splits=3)
    for C in CS:
        scores = []
        for tr, va in gkf.split(X, y, groups):
            if len(set(y[tr])) < 2 or len(set(y[va])) < 2:
                continue
            p = _fit_lr(X[tr], y[tr], C).predict(X[va])
            scores.append(ev.summary(y[va], p)["bal_acc"])
        if scores and np.mean(scores) > best:
            best, best_c = np.mean(scores), C
    return best_c


def probe_cv(d, emb, seed=0, fusion=False, pca_dim=32):
    """Out-of-fold probabilities for the frozen probe (or fusion with sqrt AFDD_net)."""
    p_all = np.full(len(d), np.nan)
    use = d.afdd_net.notna().values if fusion else np.ones(len(d), bool)
    for k in sorted(d.fold.unique()):
        tr = np.where((d.fold != k).values & use)[0]
        te = np.where((d.fold == k).values & use)[0]
        sc = StandardScaler().fit(emb[tr])
        Xtr, Xte = sc.transform(emb[tr]), sc.transform(emb[te])
        if fusion:
            pca = PCA(n_components=min(pca_dim, len(tr) - 1), random_state=seed).fit(Xtr)
            f = np.sqrt(d.afdd_net.values)
            fs = StandardScaler().fit(f[tr, None])
            Xtr = np.hstack([pca.transform(Xtr), fs.transform(f[tr, None])])
            Xte = np.hstack([pca.transform(Xte), fs.transform(f[te, None])])
        y = d.y.values
        C = choose_C(Xtr, y[tr], d.site.values[tr], seed)
        p_all[te] = _fit_lr(Xtr, y[tr], C).predict_proba(Xte)[:, 1]
    return p_all


# ---------------------------------------------------------------- 3. LP-FT ResNet-18
def _bal_acc(model, dl):
    model.eval(); ys, ps = [], []
    with torch.no_grad():
        for x, y in dl:
            ps.append(torch.softmax(model(x.to(device())), 1)[:, 1].float().cpu().numpy()); ys.append(y.numpy())
    y, p = np.concatenate(ys), np.concatenate(ps)
    return ev.summary(y, (p >= 0.5).astype(int))["bal_acc"], p


def lpft_fold(d, k, img_dir, out_dir, seed=0, lp_epochs=5, ft_epochs=20, patience=5, batch=32,
              max_train=None, log=print):
    """Train on all dev folds except k; return out-of-fold probabilities for fold k (cached)."""
    out_dir = Path(out_dir)
    cache = out_dir / f"oof_lpft_fold{k}_seed{seed}.npy"
    if cache.exists():
        return np.load(cache)
    set_seed(seed)
    train = d[d.fold != k]
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    itr, iva = next(gss.split(train, train.y, train.site))
    tr, va, te = train.iloc[itr], train.iloc[iva], d[d.fold == k]
    if max_train:
        tr = tr.sample(min(max_train, len(tr)), random_state=seed)
    w = ev.class_weights(tr.y)
    nw = 2 if device() == "cuda" else 0
    dl_tr = DataLoader(Frames(tr, img_dir, TRAIN_TF), batch_size=batch, shuffle=True, num_workers=nw)
    dl_va = DataLoader(Frames(va, img_dir, EVAL_TF), batch_size=64, num_workers=nw)
    dl_te = DataLoader(Frames(te, img_dir, EVAL_TF), batch_size=64, num_workers=nw)

    m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    m.fc = nn.Linear(512, 2)
    m = m.to(device())
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor([w[0], w[1]], dtype=torch.float32, device=device()),
                                  label_smoothing=0.1)
    scaler = torch.amp.GradScaler(enabled=device() == "cuda")

    def run_epochs(opt, sched, n, stage):
        best, best_state, bad = -1, None, 0
        for ep in range(n):
            m.train(); t0 = time.time()
            for x, y in dl_tr:
                opt.zero_grad()
                with torch.autocast(device_type=device(), enabled=device() == "cuda"):
                    loss = loss_fn(m(x.to(device())), y.to(device()))
                scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            if sched:
                sched.step()
            ba, _ = _bal_acc(m, dl_va)
            log(f"fold {k} {stage} epoch {ep + 1}: inner-val bal_acc {ba:.3f} ({time.time() - t0:.0f}s)")
            if ba > best:
                best, bad = ba, 0
                best_state = {kk: v.detach().clone() for kk, v in m.state_dict().items()}
            else:
                bad += 1
                if bad >= patience:
                    break
        m.load_state_dict(best_state)
        return best

    for name, p in m.named_parameters():          # stage 1: linear probe (head only)
        p.requires_grad = name.startswith("fc.")
    opt = torch.optim.AdamW(m.fc.parameters(), lr=1e-3, weight_decay=1e-4)
    run_epochs(opt, None, lp_epochs, "LP")
    for p in m.parameters():                       # stage 2: fine-tune everything, low LR
        p.requires_grad = True
    opt = torch.optim.AdamW([{"params": [p for n, p in m.named_parameters() if not n.startswith("fc.")], "lr": 1e-4},
                             {"params": m.fc.parameters(), "lr": 1e-3}], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=ft_epochs)
    best = run_epochs(opt, sched, ft_epochs, "FT")
    _, p_te = _bal_acc(m, dl_te)
    np.save(cache, p_te)
    torch.save(m.state_dict(), out_dir / f"lpft_fold{k}_seed{seed}.pt")
    log(f"fold {k} done: best inner-val bal_acc {best:.3f}")
    return p_te


def lpft_cv(d, img_dir, out_dir, seed=0, **kw):
    p_all = np.full(len(d), np.nan)
    for k in sorted(d.fold.unique()):
        idx = np.where(d.fold.values == k)[0]
        p_all[idx] = lpft_fold(d, k, img_dir, out_dir, seed=seed, **kw)
    return p_all


# ---------------------------------------------------------------- reporting
def report(d, probs, month_oof=None, out_csv=None):
    """probs: {model_name: oof probability array}. Prints and returns the comparison table."""
    d = d.copy()
    if month_oof is not None:
        d = d.merge(month_oof[["image_key", "p_month"]], on="image_key", how="left")
        probs = {"month": d.p_month.values, **probs}
    rows = []
    for name, p in probs.items():
        d["p_ice"] = p
        d["pred"] = (d.p_ice >= 0.5).astype(int)
        g0 = d[d.p_ice.notna()]
        for sub, g in [("all dev", g0), ("month-matched", g0[g0.mm_eval]), ("Jan-Feb", g0[g0.month.isin([1, 2])])]:
            r = ev.summary(g.y, g.pred, g.p_ice)
            lo, hi = ev.site_bootstrap_ci(g, "bal_acc", n_boot=500, seed=1)
            r.update({"model": name, "subset": sub, "bal_acc_ci": f"[{lo:.2f}, {hi:.2f}]"})
            rows.append(r)
    res = pd.DataFrame(rows)[["model", "subset", "n", "bal_acc", "bal_acc_ci", "roc_auc",
                              "macro_f1", "recall_ice", "recall_open"]]
    if out_csv:
        res.to_csv(out_csv, index=False)
    return res
