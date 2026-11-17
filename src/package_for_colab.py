# AI-assisted (Claude), 2026-11-16, see ai_log.md
"""Build the Colab packages. DEV rows only: the locked test gages are deliberately left out,
so they cannot be scored by accident.
- data/processed/colab_phase2.zip        tables + code + cropped dev images (~145 MB, for the laptop probes)
- data/processed/colab_phase2_small.zip  tables + code + crop rule only (<1 MB); Colab downloads
                                         the images itself from the public USGS S3 bucket
"""
import json
import sys
import zipfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qc_images import BOTTOM_OVERRIDES, CROP_OVERRIDES, CROP_PX  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
CROP = PROC / "images_crop100"


def write_common(z, dev, v):
    z.writestr("splits_dev.csv", dev.to_csv(index=False))
    z.writestr("visit_fdd_dev.csv", v[v.image_key.isin(dev.image_key)].to_csv(index=False))
    z.writestr("crop_config.json", json.dumps({"default": CROP_PX, "overrides": CROP_OVERRIDES,
                                               "bottom": BOTTOM_OVERRIDES}))
    z.write(ROOT / "results" / "oof_baselines.csv", "oof_baselines.csv")
    for f in ("eval_utils.py", "lr_cv.py", "phase2_models.py"):
        z.write(ROOT / "src" / f, f)


def main():
    s = pd.read_csv(ROOT / "results" / "splits.csv")
    dev = s[s.split == "dev"]
    v = pd.read_csv(ROOT / "data" / "interim" / "visit_fdd.csv")
    small = PROC / "colab_phase2_small.zip"
    with zipfile.ZipFile(small, "w", compression=zipfile.ZIP_DEFLATED) as z:
        write_common(z, dev, v)
    print(f"{small}: {small.stat().st_size / 1e3:.0f} KB")
    big = PROC / "colab_phase2.zip"
    missing = 0
    with zipfile.ZipFile(big, "w", compression=zipfile.ZIP_STORED) as z:
        write_common(z, dev, v)
        for k in dev.image_key:
            p = CROP / k
            if p.exists():
                z.write(p, "images/" + k)
            else:
                missing += 1
    print(f"{big}: {len(dev)} dev images ({missing} missing), {big.stat().st_size / 1e6:.0f} MB; "
          f"test gages excluded: {s[s.split == 'test'].site.nunique()}")
    return 0 if missing == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
