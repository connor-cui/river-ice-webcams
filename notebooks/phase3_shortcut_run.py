# AI-assisted (Claude), 2026-11-17, see ai_log.md
"""Phase 3 shortcut tests on DEV images (docs/phase3_protocol.md section 6). Runs on Colab (GPU) after
phase3_lpft_run.py, which already downloaded and cropped every dev image to /content/data3/images.
In a cell:   exec(open('/content/phase3_shortcut_run.py').read())

1. One water mask per SITE: SegFormer-b0 (ADE20K) on every OPEN-water dev image of the site; classes water,
   sea, river, lake merged; site mask = pixels marked water in at least half of those open images
   (fixed cameras). Ice images are never segmented (ADE20K has no ice/snow class).
2. Variants of every dev image of a site with a mask: water-only and background-only, each with three fills
   (grey, heavy blur, tiled patches of the kept region); same-site swaps: this image's water pasted onto the
   banks of another date at the same site with the OPPOSITE label (test) and with the SAME label (control).
3. Every variant is embedded (DINOv2-small, ResNet-18) and scored by the dev FOLD model that never saw its
   site (logistic regression refit per fold exactly as lr_cv does on the ORIGINAL images).
4. Background-only and water-only probes trained (site-grouped CV) on grey-fill variants.
5. Grad-CAM energy inside the water mask / mask area share, per image (ResNet-18 layer4; DINOv2 last
   block norm1 tokens), for the fold probe's ice logit. Supporting evidence only.
Everything is saved to /content/phase3_shortcut_outputs.zip (one download). The eye check of the masks and the
decision rule are applied locally (src/analyze_shortcuts.py), so mask rejections never need a re-run.
"""
import hashlib, io, json, os, sys, time, zipfile
import numpy as np, pandas as pd, torch, torch.nn as nn
from PIL import Image, ImageDraw, ImageFilter

DATA, IMG = '/content/data3', '/content/data3/images'
SO = '/content/shortcut'
os.makedirs(SO, exist_ok=True)
sys.path.insert(0, DATA)
import phase2_models as pm  # noqa: E402
import lr_cv  # noqa: E402

DEV = pd.read_csv(f'{DATA}/splits_dev.csv')
assert (DEV.split == 'dev').all()
DEV['y'] = (DEV.label == 'ice').astype(int)
dev_device = 'cuda' if torch.cuda.is_available() else 'cpu'
GREY = (124, 116, 104)                                     # ImageNet mean colour
rng = np.random.default_rng(0)
t0 = time.time()

# ------------------------------------------------------------------ 1. site masks
from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor  # noqa: E402
SEG = 'nvidia/segformer-b0-finetuned-ade-512-512'
proc = SegformerImageProcessor.from_pretrained(SEG)
seg = SegformerForSemanticSegmentation.from_pretrained(SEG).to(dev_device).eval()
id2label = seg.config.id2label
WATER_IDS = [i for i, n in id2label.items() if n in ('water', 'sea', 'river', 'lake')]
print('water classes:', {i: id2label[i] for i in WATER_IDS})


@torch.no_grad()
def water_prob_mask(im):
    x = proc(images=im, return_tensors='pt').to(dev_device)
    logits = seg(**x).logits                                   # (1, 150, h/4, w/4)
    up = torch.nn.functional.interpolate(logits, size=im.size[::-1], mode='bilinear', align_corners=False)
    lab = up.argmax(1)[0].cpu().numpy()
    return np.isin(lab, WATER_IDS)


masks, mask_rows = {}, []
for cam, g in DEV.groupby('camera'):
    opn = g[g.y == 0]
    votes, size = None, None
    for k in opn.image_key:
        im = Image.open(f'{IMG}/{k}').convert('RGB')
        if size is None:
            size = im.size
        if im.size != size:
            im = im.resize(size)
        m = water_prob_mask(im).astype(np.float32)
        votes = m if votes is None else votes + m
    if votes is None:
        mask_rows.append({'camera': cam, 'n_open': 0, 'mask_frac': np.nan})
        continue
    mk = votes >= max(1, len(opn)) / 2
    masks[cam] = mk
    mask_rows.append({'camera': cam, 'n_open': len(opn), 'mask_frac': float(mk.mean()), 'w': size[0], 'h': size[1]})
mask_df = pd.DataFrame(mask_rows)
mask_df.to_csv(f'{SO}/site_masks.csv', index=False)
np.savez_compressed(f'{SO}/site_masks.npz', **{c.replace('/', '_'): m for c, m in masks.items()})
print(f'masks: {len(masks)} cameras with >=1 open image; {time.time() - t0:.0f}s')

# contact sheets for the eye check: open reference image with the mask in red, 6 x 5 per sheet
cams = sorted(masks)
for s in range(0, len(cams), 30):
    sheet = Image.new('RGB', (6 * 260, 5 * 140), 'white')
    for j, cam in enumerate(cams[s:s + 30]):
        k = DEV[(DEV.camera == cam) & (DEV.y == 0)].image_key.iloc[0]
        im = Image.open(f'{IMG}/{k}').convert('RGB')
        mk = masks[cam]
        if mk.shape[::-1] != im.size:
            im = im.resize(mk.shape[::-1])
        a = np.asarray(im).copy()
        a[mk] = (0.5 * a[mk] + 0.5 * np.array([255, 0, 0])).astype(np.uint8)
        tile = Image.fromarray(a).resize((256, 120))
        ImageDraw.Draw(tile).text((3, 3), f'{s + j}', fill='yellow')
        sheet.paste(tile, ((j % 6) * 260, (j // 6) * 140))
    sheet.save(f'{SO}/mask_sheet_{s // 30:02d}.jpg', quality=85)
pd.DataFrame({'index': range(len(cams)), 'camera': cams}).to_csv(f'{SO}/mask_sheet_index.csv', index=False)


# ------------------------------------------------------------------ 2. variants
def load(k, cam):
    im = Image.open(f'{IMG}/{k}').convert('RGB')
    mk = masks[cam]
    if mk.shape[::-1] != im.size:
        im = im.resize(mk.shape[::-1])
    return im, mk


def tile_fill(a, keep, p=16):
    """Fill the removed region with random p x p patches taken from fully-kept areas (Xiao et al. style)."""
    h, w = keep.shape
    cand = [(y, x) for y in range(0, h - p, p) for x in range(0, w - p, p) if keep[y:y + p, x:x + p].all()]
    out = a.copy()
    if not cand:
        out[~keep] = GREY
        return out
    for y in range(0, h, p):
        for x in range(0, w, p):
            blk = ~keep[y:y + p, x:x + p]
            if blk.any():
                sy, sx = cand[rng.integers(len(cand))]
                src = a[sy:sy + p, sx:sx + p][:blk.shape[0], :blk.shape[1]]
                out[y:y + p, x:x + p][blk] = src[blk]
    return out


def fill(im, keep, how):
    a = np.asarray(im)
    if how == 'grey':
        out = a.copy(); out[~keep] = GREY
    elif how == 'blur':
        b = np.asarray(im.filter(ImageFilter.GaussianBlur(25)))
        out = a.copy(); out[~keep] = b[~keep]
    else:
        out = tile_fill(a, keep)
    return Image.fromarray(out)


usable = DEV[DEV.camera.isin(masks.keys())].reset_index(drop=True)
rows = []                                     # one row per variant: variant id, source key, partner, water label
for _, r in usable.iterrows():
    for kind in ('water_only', 'background_only'):
        for how in ('grey', 'blur', 'tile'):
            rows.append({'variant': f'{kind}_{how}', 'image_key': r.image_key, 'partner': '', 'y_water': r.y,
                         'y_background': r.y})
    same_site = usable[(usable.camera == r.camera) & (usable.image_key != r.image_key)]
    for kind, pool in (('swap_cross', same_site[same_site.y != r.y]), ('swap_same', same_site[same_site.y == r.y])):
        if len(pool):
            b = pool.iloc[rng.integers(len(pool))]
            rows.append({'variant': kind, 'image_key': r.image_key, 'partner': b.image_key, 'y_water': r.y,
                         'y_background': int(b.y)})
V = pd.DataFrame(rows)
V = V.merge(usable[['image_key', 'site', 'group', 'camera', 'fold', 'month', 'mm_eval']], on='image_key')
print(len(usable), 'dev images at masked sites ->', len(V), 'variants')


def make_variant(v):
    im, mk = load(v.image_key, v.camera)
    if v.variant.startswith('water_only'):
        return fill(im, mk, v.variant.split('_')[-1])
    if v.variant.startswith('background_only'):
        return fill(im, ~mk, v.variant.split('_')[-1])
    bg, _ = load(v.partner, v.camera)                       # swap: partner's banks + this image's water
    a = np.asarray(bg).copy(); a[mk] = np.asarray(im)[mk]
    return Image.fromarray(a)


# ------------------------------------------------------------------ 3. embeddings + fold models
class PILFrames(torch.utils.data.Dataset):
    def __init__(self, items): self.items = items
    def __len__(self): return len(self.items)
    def __getitem__(self, i): return pm.EVAL_TF(self.items[i]())


@torch.no_grad()
def embed_items(model, items, bs=64):
    dl = torch.utils.data.DataLoader(PILFrames(items), batch_size=bs, num_workers=2)
    return np.concatenate([model(x.to(dev_device)).float().cpu().numpy() for x in dl])


def fold_models(X, d):
    """Per dev fold: Features + LR fitted on the other folds (same as lr_cv.lr_oof)."""
    out = {}
    y, g = d.y.to_numpy(), d.group.to_numpy()
    for k in sorted(d.fold.unique()):
        tr = d.fold.to_numpy() != k
        C = lr_cv.choose_C(X[tr], y[tr], g[tr])
        f = lr_cv.Features().fit(X[tr])
        out[k] = (f, lr_cv._fit(f.transform(X[tr]), y[tr], C), C)
    return out


results, emb_store = {}, {}
for name in ('dinov2_vits14', 'resnet18'):
    bb = pm.backbone(name).to(dev_device).eval()
    Xo = embed_items(bb, [lambda k=k: Image.open(f'{IMG}/{k}').convert('RGB') for k in DEV.image_key])
    fm = fold_models(Xo, DEV)
    p_orig = np.zeros(len(DEV))
    for k, (f, clf, C) in fm.items():
        idx = DEV.fold.to_numpy() == k
        p_orig[idx] = clf.predict_proba(f.transform(Xo[idx]))[:, 1]
    DEV[f'p_orig_{name}'] = p_orig
    Xv = embed_items(bb, [lambda v=v: make_variant(v) for v in V.itertuples()])
    pv = np.zeros(len(V))
    for k, (f, clf, C) in fm.items():
        idx = V.fold.to_numpy() == k
        pv[idx] = clf.predict_proba(f.transform(Xv[idx]))[:, 1]
    V[f'p_{name}'] = pv
    emb_store[name] = (Xo, Xv, fm)
    print(name, 'done', f'{time.time() - t0:.0f}s', 'C per fold', [fm[k][2] for k in sorted(fm)])
    del bb; torch.cuda.empty_cache()

# ------------------------------------------------------------------ 4. probes trained on grey-fill variants
probe_rows = []
for name in ('dinov2_vits14', 'resnet18'):
    _, Xv, _ = emb_store[name]
    for kind in ('background_only_grey', 'water_only_grey'):
        sel = (V.variant == kind).to_numpy()
        d = V[sel].rename(columns={'y_water': 'y'}).reset_index(drop=True)
        p, _ = lr_cv.lr_oof(d, Xv[sel])
        d['p'] = p
        d[['image_key', 'p']].assign(model=name, trained_on=kind).to_csv(f'{SO}/probe_{name}_{kind}.csv', index=False)

# ------------------------------------------------------------------ 5. Grad-CAM energy in the water mask
def head_from_lr(f, clf):
    """Linear layer equal to standardise -> LR (ice logit)."""
    w = clf.coef_[0] / f.sc.scale_
    b = clf.intercept_[0] - np.sum(clf.coef_[0] * f.sc.mean_ / f.sc.scale_)
    lin = nn.Linear(len(w), 1)
    lin.weight.data = torch.tensor(w[None], dtype=torch.float32); lin.bias.data = torch.tensor([b], dtype=torch.float32)
    return lin.to(dev_device)


cam_rows = []
for name in ('resnet18', 'dinov2_vits14'):
    bb = pm.backbone(name).to(dev_device).eval()
    layer = bb.layer4[-1] if name == 'resnet18' else bb.blocks[-1].norm1
    store = {}
    def fwd(m, i, o):                                            # tensor hook: safe with in-place ReLU
        store['a'] = o
        o.register_hook(lambda g: store.__setitem__('g', g))
    h1 = layer.register_forward_hook(fwd)
    _, _, fm = emb_store[name]
    heads = {k: head_from_lr(f, clf) for k, (f, clf, C) in fm.items()}
    for r in usable.itertuples():
        im, mk = load(r.image_key, r.camera)
        x = pm.EVAL_TF(im)[None].to(dev_device).requires_grad_(True)
        bb.zero_grad()
        logit = heads[r.fold](bb(x))[0, 0]
        logit.backward()
        a, g = store['a'].detach(), store['g'].detach()
        if name == 'resnet18':                                   # (1, 512, 7, 14)
            cam = torch.relu((g.mean((2, 3), keepdim=True) * a).sum(1))[0]
        else:                                                    # (1, 1 + 16*32, 384), drop CLS
            a, g = a[0, 1:], g[0, 1:]
            cam = torch.relu((g.mean(0, keepdim=True) * a).sum(1)).reshape(pm.H // 14, pm.W // 14)
        cam = cam.cpu().numpy()
        mk_small = np.asarray(Image.fromarray(mk.astype(np.uint8) * 255).resize(cam.shape[::-1], Image.BILINEAR)) / 255
        tot = cam.sum()
        cam_rows.append({'image_key': r.image_key, 'model': name, 'y': r.y, 'pred_ice_logit': float(logit),
                         'energy_in_water': float((cam * mk_small).sum() / tot) if tot > 0 else np.nan,
                         'mask_area': float(mk_small.mean())})
    h1.remove()
    del bb; torch.cuda.empty_cache()
    print('grad-cam', name, f'{time.time() - t0:.0f}s')

# ------------------------------------------------------------------ save everything in ONE zip
V.to_csv(f'{SO}/variants_predictions.csv', index=False)
DEV[['image_key', 'site', 'group', 'camera', 'fold', 'month', 'mm_eval', 'y', 'p_orig_dinov2_vits14',
     'p_orig_resnet18']].to_csv(f'{SO}/original_predictions.csv', index=False)
pd.DataFrame(cam_rows).to_csv(f'{SO}/gradcam_energy.csv', index=False)
zp = '/content/phase3_shortcut_outputs.zip'
with zipfile.ZipFile(zp, 'w', zipfile.ZIP_DEFLATED) as z:
    for fn in sorted(os.listdir(SO)):
        z.write(f'{SO}/{fn}', fn)
    for s in (0, 1, 2):                         # the LP-FT test predictions travel in the same single download
        for fn in [f for f in os.listdir('/content') if f.startswith('out3_')]:
            p = f'/content/{fn}/phase3_test_lpft_seed{s}.csv'
            if os.path.exists(p):
                z.write(p, f'phase3_test_lpft_seed{s}.csv')
print('saved', zp, os.path.getsize(zp) // 1000, 'KB', 'md5', hashlib.md5(open(zp, 'rb').read()).hexdigest(),
      f'total {time.time() - t0:.0f}s')
