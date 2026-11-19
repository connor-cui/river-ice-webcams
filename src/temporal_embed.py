# AI-assisted (Claude), 2026-11-18, see ai_log.md
"""DINOv2-B/14 [CLS, mean patch] embeddings of the QC-passing window frames (docs/temporal_protocol.md), on the laptop
CPU. Same input size, normalisation and feature as improve_embed_local.py's "clsmean" (no flip). Resumable: finished
chunks are saved in data/temporal/emb_parts/ and skipped on a rerun.

  python src/temporal_embed.py   -> data/temporal/emb_vitb14_clsmean.npz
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
T = ROOT / "data" / "temporal"
PARTS = T / "emb_parts"
CHUNK, BS = 500, 8


@torch.no_grad()
def main():
    torch.set_num_threads(8)
    f = pd.read_csv(T / "frames.csv")
    keys = sorted(set(f[f.qc_pass].frame_key))
    PARTS.mkdir(parents=True, exist_ok=True)
    m = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14").eval()
    t0 = time.time()
    for c in range(0, len(keys), CHUNK):
        part = PARTS / f"part_{c // CHUNK:04d}.npz"
        if part.exists():
            continue
        ks, out = keys[c:c + CHUNK], []
        for i in range(0, len(ks), BS):
            x = torch.stack([pm.EVAL_TF(Image.open(T / "crops" / k).convert("RGB")) for k in ks[i:i + BS]])
            o = m.forward_features(x)
            out.append(torch.cat([o["x_norm_clstoken"], o["x_norm_patchtokens"].mean(1)], 1))
        np.savez(part, keys=np.array(ks), emb=torch.cat(out).numpy().astype(np.float16))
        print(f"{c + len(ks)}/{len(keys)} frames ({time.time() - t0:.0f}s)", flush=True)
    parts = [np.load(p, allow_pickle=True) for p in sorted(PARTS.glob("part_*.npz"))]
    np.savez(T / "emb_vitb14_clsmean.npz", keys=np.concatenate([p["keys"] for p in parts]),
             emb=np.concatenate([p["emb"] for p in parts]))
    print(f"done: {sum(len(p['keys']) for p in parts)} frames", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
