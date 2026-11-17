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

Each LP-FT seed saves its own results file as soon as it finishes and tries to download it; if the browser
blocks the download (Chrome may block repeated downloads), use the Files panel → right-click the file →
Download. If Colab disconnects, upload the zip again and run only the seeds that are still missing. Expected time: images ~3 min, LP-FT
~12 min per seed (3 seeds)."""),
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
    ("markdown", """## LP-FT ResNet-18, one seed per cell
The frozen-embedding probes and fusion run on the laptop (`run_probes_local.py`); only the GPU part runs
here. Each cell trains 5 folds for one seed (~12 min) and **downloads that seed's out-of-fold
predictions immediately**, so a Colab disconnect never loses a finished seed. Put the downloaded
`oof_lpft_seed*.csv` files into the project's `results/colab_phase2_v3/` folder."""),
] + [("code", f"""seed = {s}
p = pm.lpft_cv(d, IMG, OUT, seed=seed)
oof = d[['image_key', 'site', 'month', 'fold', 'mm_eval', 'y']].copy()
oof[f'p_lpft_resnet18_s{{seed}}'] = p
f = f'{{OUT}}/oof_lpft_seed{{seed}}.csv'
oof.to_csv(f, index=False)
from eval_utils import summary
print(f'seed {{seed}}: balanced accuracy on all dev =', round(summary(oof.y, (p >= 0.5).astype(int))['bal_acc'], 3))
from google.colab import files
files.download(f)""") for s in (0, 1, 2)]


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

