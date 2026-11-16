# AI-assisted (Claude), 2026-11-16, see ai_log.md
"""Step 7: quality checks + overlay crop.

For each manifest image: crop the top CROP_PX rows (burned-in date/site text and logo),
save the crop to data/processed/images_crop/<same key>, then measure on the CROPPED image:
  mean grey < 40         -> dark/night
  Laplacian variance < 100 -> blur / fog / lens drops
  grey std < 15          -> blank
  file size < 15 KB      -> broken/empty
Starting thresholds from docs/plan.md. Pilot finding (2026-11-16): low Laplacian variance mostly
marks smooth snow-covered ICE, not blur; fogged frames scored 245-463. Raising the blur threshold
would remove ice frames preferentially, so it stays at 100 and fog is a known limitation.
Writes <manifest>_qc.csv next to the manifest (never overwrites the manifest itself).

Usage: python qc_images.py --manifest manifest_MN_2024-25.csv
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"
IMG_DIR = ROOT / "data" / "raw" / "images"
# 2026-11-16: measured on 10 MN cameras, the overlay is 2-4 text lines reaching ~42 px,
# so the plan's "~25 px" left text visible. Then MN_Pomme_de_Terre_River_at_Appleton showed
# text down to ~50 px, so 55 px. Check every camera with check_overlay_crop.py.
CROP_PX = 55
CROP_DIR = PROCESSED / f"images_crop{CROP_PX}"
TH = {"mean_min": 40, "lapvar_min": 100, "std_min": 15, "kb_min": 15}


def measure(path):
    """Return (crop_bgr, metrics dict) for one image file, or (None, {...error}) if unreadable."""
    kb = path.stat().st_size / 1024
    img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)  # unicode-safe
    if img is None:
        return None, {"kb": kb, "read_ok": False}
    crop = img[CROP_PX:, :, :]
    grey = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    return crop, {
        "kb": round(kb, 1), "read_ok": True,
        "height": img.shape[0], "width": img.shape[1],
        "mean_grey": round(float(grey.mean()), 1),
        "std_grey": round(float(grey.std()), 1),
        "lap_var": round(float(cv2.Laplacian(grey, cv2.CV_64F).var()), 1),
    }


def flag(m):
    reasons = []
    if not m.get("read_ok"):
        return "unreadable"
    if m["mean_grey"] < TH["mean_min"]:
        reasons.append("dark")
    if m["lap_var"] < TH["lapvar_min"]:
        reasons.append("blur")
    if m["std_grey"] < TH["std_min"]:
        reasons.append("blank")
    if m["kb"] < TH["kb_min"]:
        reasons.append("small")
    return ";".join(reasons)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="manifest.csv")
    a = ap.parse_args()
    mpath = PROCESSED / a.manifest
    m = pd.read_csv(mpath)
    rows = []
    for key in tqdm(m["image_key"], desc="qc"):
        src = IMG_DIR / key
        if not src.exists():
            rows.append({"qc_fail": "missing"})
            continue
        crop, met = measure(src)
        if crop is not None:
            dest = CROP_DIR / key
            if not dest.exists():
                dest.parent.mkdir(parents=True, exist_ok=True)
                ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
                buf.tofile(str(dest))
        met["qc_fail"] = flag(met)
        rows.append(met)
    q = pd.concat([m.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    q["qc_pass"] = q["qc_fail"].fillna("") == ""
    out = mpath.with_name(mpath.stem + "_qc.csv")
    q.to_csv(out, index=False)
    print(f"QC pass: {q.qc_pass.sum()}/{len(q)}")
    print("Fail reasons:", q.loc[~q.qc_pass, "qc_fail"].value_counts().to_dict())
    print("Passing by label:", q[q.qc_pass]["label"].value_counts().to_dict())
    print(q[["mean_grey", "std_grey", "lap_var", "kb"]].describe().round(1).to_string())
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
