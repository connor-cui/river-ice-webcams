# AI-assisted (Claude), 2026-11-17, see ai_log.md
"""Same steps as notebooks/phase3_lpft_test.ipynb, as one script (easier to drive from the browser).
On Colab (T4): upload this file and data/processed/colab_phase3_small.zip to /content via the Files panel,
then in a cell:   exec(open('/content/phase3_lpft_run.py').read()); run_seed(0)
Test rows have NO labels in the package (dummy y = 0); this only writes probabilities."""
import hashlib, json, os, sys, zipfile
import numpy as np, pandas as pd, torch

DATA = '/content/data3'
zipfile.ZipFile('/content/colab_phase3_small.zip').extractall(DATA)
OUT = '/content/out3_' + hashlib.md5(open(f'{DATA}/splits_dev.csv', 'rb').read()).hexdigest()[:8]
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, DATA)
import phase2_models as pm  # noqa: E402

print('results folder:', OUT, '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')
dev = pd.read_csv(f'{DATA}/splits_dev.csv')
assert (dev.split == 'dev').all()
dev['y'] = (dev.label == 'ice').astype(int)
dev['fold'] = -1                                  # every dev image is training data
test = pd.read_csv(f'{DATA}/test_keys_nolabels.csv')
assert 'label' not in test.columns
test['y'] = 0                                     # dummy: labels are not in this package
test['fold'] = 99                                 # the one held-out "fold"
cols = ['image_key', 'site', 'group', 'camera', 'month', 'y', 'fold']
c = pd.concat([dev[cols], test[cols]], ignore_index=True)
IMG = f'{DATA}/images'
print(pm.fetch_images(c, IMG, json.load(open(f'{DATA}/crop_config.json'))), 'images downloaded;',
      len(dev), 'dev +', len(test), 'test')


def run_seed(seed):
    p = pm.lpft_fold(c, 99, IMG, OUT, seed=seed)   # trains on fold != 99 (= all dev), predicts fold 99 (= test)
    out = c[c.fold == 99][['image_key']].copy()
    out[f'p_lpft_resnet18_s{seed}'] = p
    f = f'{OUT}/phase3_test_lpft_seed{seed}.csv'
    out.to_csv(f, index=False)
    r = np.round(p, 5)
    h = 0
    for v in r:
        h = (31 * h + int(round(v * 1e5))) % 1000000007
    print('seed', seed, 'n', len(r), 'sum', round(float(r.sum()), 5), 'hash', h,
          'key-order md5', hashlib.md5(''.join(out.image_key).encode()).hexdigest())
    print('VALUES', ','.join(f'{v:.5f}' for v in r))
    return f
