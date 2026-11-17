# AI-assisted (Claude), 2026-11-16, see ai_log.md
"""Write notebooks/phase2_colab.ipynb (run it on Google Colab with a T4 GPU)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

CELLS = [
    ("markdown", """# Phase 2 — image models on Colab (river ice vs open water)
AI-assisted (Claude), 2026-11-16, see ai_log.md

**How to run (no Google Drive needed):** *Runtime → Change runtime type → T4 GPU*, then *Run all*.
The first cell shows an upload box: choose `data/processed/colab_phase2_small.zip` (tables + code,
dev rows only). The notebook then downloads the dev images from the public USGS S3 bucket and applies
the same overlay crop as the laptop pipeline (100 px; 120 px for two Alaska cameras).

Results are kept in this Colab session (`/content/out`) and the last cell downloads them as
`phase2_results.zip`. If Colab disconnects, run all again (the upload is needed again).
Expected time: images ~3 min, embeddings ~5 min, LP-FT ~15 min per seed (3 seeds)."""),
    ("code", """import os, sys, json, zipfile, hashlib, torch
DATA = '/content/data'
if not os.path.exists('/content/colab_phase2_small.zip'):
    from google.colab import files
    files.upload()   # choose data/processed/colab_phase2_small.zip
zipfile.ZipFile('/content/colab_phase2_small.zip').extractall(DATA)   # always refresh from the package
# results folder is named after the split's fingerprint, so caches from an old split are never reused
OUT = '/content/out_' + hashlib.md5(open(f'{DATA}/splits_dev.csv', 'rb').read()).hexdigest()[:8]
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, DATA)
print('results folder:', OUT)
print('Python', sys.version.split()[0], '| GPU:',
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE - switch runtime to GPU!')"""),
    ("code", """import numpy as np, pandas as pd, phase2_models as pm
pd.set_option('display.width', 160)
d = pm.load_table(DATA)
month_oof = pd.read_csv(f'{DATA}/oof_baselines.csv')
IMG = f'{DATA}/images'
n_new = pm.fetch_images(d, IMG, json.load(open(f'{DATA}/crop_config.json')))
print(n_new, 'images downloaded;', len(d), 'dev images;', d.groupby('fold').y.agg(['size', 'sum']).T)"""),
    ("markdown", "## 1–2. Frozen embeddings → logistic regression, and image + FDD fusion"),
    ("code", """probs = {}
for name in ['resnet18', 'dinov2_vits14']:
    emb = pm.embed(d, IMG, name, OUT)
    probs[f'probe_{name}'] = pm.probe_cv(d, emb)
    probs[f'fusion_{name}'] = pm.probe_cv(d, emb, fusion=True)
    print(name, emb.shape)
res = pm.report(d, probs, month_oof=month_oof, out_csv=f'{OUT}/results_probe.csv')
res.round(3)"""),
    ("markdown", "## 3. LP-FT ResNet-18 (5 folds x 3 seeds; resumes from cached folds)"),
    ("code", """import time
t0 = time.time()
for seed in (0, 1, 2):          # plan.md: three seeds for training randomness
    probs[f'lpft_resnet18_s{seed}'] = pm.lpft_cv(d, IMG, OUT, seed=seed)
print(f'LP-FT done in {(time.time() - t0) / 60:.0f} min')
res = pm.report(d, probs, month_oof=month_oof, out_csv=f'{OUT}/results_phase2.csv')
oof = d[['image_key', 'site', 'month', 'fold', 'mm_eval', 'y']].copy()
for k, p in probs.items():
    oof[f'p_{k}'] = p
oof.to_csv(f'{OUT}/oof_phase2.csv', index=False)
res.round(3)"""),
    ("markdown", """## Gate G2 check and download
G2 passes if the pipeline ran end to end and an image model beats the majority-class guess (0.50) on
site-grouped validation, i.e. the lower end of its 95% CI on *all dev* is above 0.50.
The last cell downloads `phase2_results.zip` (result tables + out-of-fold predictions, no images);
unzip it into the project's `results/` folder."""),
    ("code", """all_dev = res[(res.subset == 'all dev') & (res.model != 'month')]
all_dev = all_dev.assign(ci_low=all_dev.bal_acc_ci.str.extract(r'\\[([\\d.]+)').astype(float))
print(all_dev[['model', 'bal_acc', 'bal_acc_ci']].to_string(index=False))
print('\\nG2:', 'PASS' if (all_dev.ci_low > 0.5).any() else 'NOT YET')"""),
    ("code", """with zipfile.ZipFile('/content/phase2_results.zip', 'w') as z:
    for f in os.listdir(OUT):
        if f.endswith('.csv'):
            z.write(f'{OUT}/{f}', f)
from google.colab import files
files.download('/content/phase2_results.zip')"""),
]


def main():
    nb = {"nbformat": 4, "nbformat_minor": 5,
          "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3"},
                       "accelerator": "GPU", "colab": {"provenance": []}},
          "cells": []}
    for i, (kind, src) in enumerate(CELLS):
        cell = {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True), "id": f"c{i}"}
        if kind == "code":
            cell.update({"execution_count": None, "outputs": []})
            compile(src, f"cell{i}", "exec")
        nb["cells"].append(cell)
    out = ROOT / "notebooks" / "phase2_colab.ipynb"
    out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print(f"Wrote {out} ({len(CELLS)} cells; all code cells compile)")


if __name__ == "__main__":
    main()

