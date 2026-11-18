# AI-assisted (Claude), 2026-11-17, see ai_log.md
"""Laptop-CPU version of notebooks/improve_embed_run.py for the backbones that fit in memory (DINOv2-S, -B).
Same feature variants (cls, clsmean, and their left-right-flip averages), same 224x448 input and normalisation,
same crops (read from the project's cropped images instead of re-cropping), saved as float16 in data/improve/.

  python improve_embed_local.py vits14 vitb14
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase2_models as pm  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "improve"
DIRS = [ROOT / "data" / "processed" / "images_crop100", ROOT / "data" / "external_2022_23" / "crops",
        ROOT / "data" / "extra_frames" / "crops"]


def path_of(key):
    for d in DIRS:
        if (d / key).exists():
            return d / key
    raise FileNotFoundError(key)


@torch.no_grad()
def run(hub_name, keys, bs=8):
    torch.set_num_threads(4)
    m = torch.hub.load("facebookresearch/dinov2", f"dinov2_{hub_name}").eval()
    feats = {"cls": [], "clsmean": [], "cls_flip": [], "clsmean_flip": []}
    t0 = time.time()
    for i in range(0, len(keys), bs):
        x = torch.stack([pm.EVAL_TF(Image.open(path_of(k)).convert("RGB")) for k in keys[i:i + bs]])
        outs = []
        for xx in (x, torch.flip(x, dims=[3])):
            o = m.forward_features(xx)
            cls, pt = o["x_norm_clstoken"], o["x_norm_patchtokens"].mean(1)
            outs.append((cls, torch.cat([cls, pt], 1)))
        feats["cls"].append(outs[0][0]); feats["clsmean"].append(outs[0][1])
        feats["cls_flip"].append((outs[0][0] + outs[1][0]) / 2)
        feats["clsmean_flip"].append((outs[0][1] + outs[1][1]) / 2)
        if i % 400 == 0:
            print(f"{hub_name}: {i}/{len(keys)} ({time.time() - t0:.0f}s)", flush=True)
    for k, v in feats.items():
        np.savez(OUT / f"emb_{hub_name}_{k}.npz", keys=np.array(keys), emb=torch.cat(v).numpy().astype(np.float16))
    print(f"done {hub_name} in {time.time() - t0:.0f}s", flush=True)


def main():
    import zipfile
    OUT.mkdir(parents=True, exist_ok=True)
    keys = pd.read_csv(zipfile.ZipFile(ROOT / "data" / "processed" / "improve_pkg.zip").open("keys.csv")).image_key.tolist()
    for name in sys.argv[1:]:
        run(name, keys)
    return 0


if __name__ == "__main__":
    sys.exit(main())
