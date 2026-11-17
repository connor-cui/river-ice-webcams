# AI-assisted (Claude), 2026-11-16, see ai_log.md
"""Run the frozen-embedding probes and image+FDD fusion on the laptop CPU (no GPU needed).

Uses the same dev-only package as Colab (extracted to data/processed/phase2_local_v2/), the same
phase2_models code and the same scoring. LP-FT is NOT run here (too slow / too much RAM on CPU).
Outputs: results/results_probe_local.csv, results/oof_probe_local.csv, embeddings cached in
data/processed/phase2_local_v2/out/ (delete that folder's emb_*.npz by hand if
the crop rules ever change: the cache is keyed by image name only).
"""
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PKG = ROOT / "data" / "processed" / "colab_phase2.zip"
LOCAL = ROOT / "data" / "processed" / "phase2_local_v2"


def main():
    zipfile.ZipFile(PKG).extractall(LOCAL)   # always refresh tables/code/images from the current package
    sys.path.insert(0, str(ROOT / "src"))
    import pandas as pd
    import phase2_models as pm
    import torch
    torch.set_num_threads(4)

    out = LOCAL / "out"
    out.mkdir(exist_ok=True)
    d = pm.load_table(LOCAL)
    month_oof = pd.read_csv(LOCAL / "oof_baselines.csv")
    probs = {}
    for name in ["resnet18", "dinov2_vits14"]:
        t0 = time.time()
        emb = pm.embed(d, LOCAL / "images", name, out, batch=16)
        print(f"{name}: embeddings {emb.shape} in {time.time() - t0:.0f}s", flush=True)
        probs[f"probe_{name}"] = pm.probe_cv(d, emb)
        probs[f"fusion_{name}"] = pm.probe_cv(d, emb, fusion=True)
    res = pm.report(d, probs, month_oof=month_oof, out_csv=ROOT / "results" / "results_probe_local.csv")
    pd.set_option("display.width", 160)
    print(res.round(3).to_string(index=False))
    oof = d[["image_key", "site", "month", "fold", "mm_eval", "y"]].copy()
    for k, p in probs.items():
        oof[f"p_{k}"] = p
    oof.to_csv(ROOT / "results" / "oof_probe_local.csv", index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
