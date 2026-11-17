# AI-assisted (Claude), 2026-11-17, see ai_log.md
"""Write notebooks/phase3_lpft_test.ipynb: LP-FT ResNet-18 trained on ALL dev images (same procedure as
inside each dev CV fold, incl. the inner group split for early stopping), predicting the locked test images.
The package (data/processed/colab_phase3_small.zip, from `score_test.py predict`) holds test image keys
WITHOUT labels, so nothing on Colab can score the test set. Scoring happens once, locally (score_test.py score).
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

CELLS = [
    ("markdown", """# Phase 3 — LP-FT ResNet-18 on all dev images → predictions for the locked test images
AI-assisted (Claude), 2026-11-17, see ai_log.md

*Runtime → Change runtime type → T4 GPU*, then run the cells in order. Upload
`data/processed/colab_phase3_small.zip`. Test rows have **no labels** here (dummy y = 0); this notebook only
writes probabilities. Each seed downloads `phase3_test_lpft_seed<s>.csv` → put it in the project's `results/`."""),
    ("code", """import os, sys, json, zipfile, hashlib, torch
DATA = '/content/data3'
if not os.path.exists('/content/colab_phase3_small.zip'):
    from google.colab import files
    files.upload()   # choose data/processed/colab_phase3_small.zip
zipfile.ZipFile('/content/colab_phase3_small.zip').extractall(DATA)
OUT = '/content/out3_' + hashlib.md5(open(f'{DATA}/splits_dev.csv', 'rb').read()).hexdigest()[:8]
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, DATA)
print('results folder:', OUT, '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')"""),
    ("code", """import numpy as np, pandas as pd, phase2_models as pm
dev = pd.read_csv(f'{DATA}/splits_dev.csv')
assert (dev.split == 'dev').all()
dev['y'] = (dev.label == 'ice').astype(int)
dev['fold'] = -1                                  # every dev image is training data
test = pd.read_csv(f'{DATA}/test_keys_nolabels.csv')
assert 'label' not in test.columns
test['y'] = 0                                     # dummy: labels are not in this package
test['fold'] = 99                                 # the one held-out "fold"
c = pd.concat([dev[['image_key', 'site', 'group', 'camera', 'month', 'y', 'fold']],
               test[['image_key', 'site', 'group', 'camera', 'month', 'y', 'fold']]], ignore_index=True)
IMG = f'{DATA}/images'
n_new = pm.fetch_images(c, IMG, json.load(open(f'{DATA}/crop_config.json')))
print(n_new, 'images downloaded;', len(dev), 'dev +', len(test), 'test')"""),
] + [("code", f"""seed = {s}
p = pm.lpft_fold(c, 99, IMG, OUT, seed=seed)      # trains on fold != 99 (= all dev), predicts fold 99 (= test)
out = c[c.fold == 99][['image_key']].copy()
out[f'p_lpft_resnet18_s{{seed}}'] = p
f = f'{{OUT}}/phase3_test_lpft_seed{{seed}}.csv'
out.to_csv(f, index=False)
r = np.round(p, 5)
h = 0
for v in r:
    h = (31 * h + int(round(v * 1e5))) % 1000000007
print('seed', seed, 'n', len(r), 'sum', round(float(r.sum()), 5), 'hash', h,
      'key-order md5', hashlib.md5(''.join(out.image_key).encode()).hexdigest())
print('VALUES', ','.join(f'{{v:.5f}}' for v in r))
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
    out = ROOT / "notebooks" / "phase3_lpft_test.ipynb"
    out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print(f"Wrote {out} ({len(CELLS)} cells; all code cells compile)")


if __name__ == "__main__":
    main()
