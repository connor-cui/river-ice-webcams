# AI-assisted (Claude), 2026-11-16, see ai_log.md
"""Build data/processed/colab_phase2.zip for Google Drive: DEV images only (the locked test gages
are deliberately left out, so they cannot be scored by accident), plus the tables and code.
"""
import sys
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
CROP = PROC / "images_crop100"


def main():
    s = pd.read_csv(ROOT / "results" / "splits.csv")
    dev = s[s.split == "dev"]
    v = pd.read_csv(ROOT / "data" / "interim" / "visit_fdd.csv")
    out = PROC / "colab_phase2.zip"
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_STORED) as z:  # JPEGs don't compress
        z.writestr("splits_dev.csv", dev.to_csv(index=False))
        z.writestr("visit_fdd_dev.csv", v[v.image_key.isin(dev.image_key)].to_csv(index=False))
        z.write(ROOT / "results" / "oof_baselines.csv", "oof_baselines.csv")
        for f in ("eval_utils.py", "phase2_models.py"):
            z.write(ROOT / "src" / f, f)
        missing = 0
        for k in dev.image_key:
            p = CROP / k
            if p.exists():
                z.write(p, "images/" + k)
            else:
                missing += 1
    print(f"{out}: {len(dev)} dev images ({missing} missing), "
          f"{out.stat().st_size / 1e6:.0f} MB; test gages excluded: {s[s.split == 'test'].site.nunique()}")
    return 0 if missing == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
