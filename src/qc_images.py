# AI-assisted (Claude), 2026-11-16, see ai_log.md
"""Step 7: quality checks + overlay crop.

For each manifest image: crop the top CROP_PX rows (burned-in date/site text and logo),
save the crop to data/processed/images_crop100/<same key>, then measure on the CROPPED image:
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
# 2026-11-16 crop history: plan said ~25 px -> 45 px (10 MN cameras) -> 55 px (Pomme de Terre)
# -> checking ALL 324 cameras (check_overlay_crop.py) found 25 with text down to ~90 px (long
# WI/MI site names, 4-line overlays, AK cameras), and overlays change format over time.
# Decision: uniform 100 px (robust to format changes; top quarter is mostly sky),
# plus a larger crop for the one camera whose large text reaches ~110 px.
CROP_PX = 100
CROP_OVERRIDES = {"AK_Red_Cloud_River_at_Anton_Larsen_Bay_near_Kodiak": 120,
                  "AK_Glacier_Creek_at_Alyeska_Highway_at_Girdwood": 120}
CROP_DIR = PROCESSED / f"images_crop{CROP_PX}"


# Refinement round 1: some cameras burn the date/site/logo into the BOTTOM of the frame. Pixels to cut
# from the bottom, per camera, found by checking every camera with check_overlay_crop.py --where bottom.
# 23 cameras found by two text-contrast scores + visual check of every flagged band (2026-11-16);
# 70 px where the bottom overlay has 3-4 lines, 50 px for one-two lines or a logo.
BOTTOM_OVERRIDES = {
    "AK_Matanuska_River_at_Palmer": 70,
    "AK_Phelan_Creek_near_Paxson": 70,
    "AK_WILLOW_C_NR_WILLOW_AK": 50,   # small bottom-left text, found in the round-2 blind check
    "ME_Kennebec_River_at_Calumet_Bridge_at_Augusta": 50,
    "ME_Penobscot_River_at_Bangor": 50,
    "MT_Yellowstone_River_Fish_Bypass_Channel_near_Intake": 50,
    "MT_Yellowstone_River_at_Miles_City": 50,
    "NE_Missouri_River_at_Decatur": 50,
    "NE_Niobrara_River_bl_Soldier_Cr_nr_Niobrara_Nebr": 50,
    "NY_MOHAWK_RIVER_AT_LOCK_9_AT_ROTTERDAM_JUNCTION_HOME_VIEW": 50,
    "NY_Mohawk_River_at_Freemans_Bridge_in_Schenectady": 50,
    "NY_Mohawk_River_at_Lock_8_near_Schenectady": 50,
    "NY_Mohawk_River_at_Rexford": 50,
    "NY_Mohawk_River_at_Stockade_at_Schenectady": 50,
    "NY_Mohawk_River_at_Vischer_Ferry_Dam": 50,
    "OR_Breitenbush_River_above_French_Creek_near_Detroit": 50,
    "WA_Columbia_River_at_Vancouver": 50,
    "WA_Cowlitz_River_at_Castle_Rock": 50,
    "WI_Clam_River_above_Clam_Dam_near_Siren": 50,
    "WI_JUMP_RIVER_AT_SHELDON": 70,
    "WI_KK11th": 50,
    "WI_Menomonee_River_at_Wauwatosa_ABOVE_WATER_FISH_CAMERA": 50,
    "WI_Oconto_River_near_Gillett": 50,
    "WI_Yellow_River_at_Babcock": 70,
}


# single frames found by eye (camera_overview.py) that do not show the river, e.g. camera knocked skyward
EXCLUDE_IMAGES = {
    "720/WI_Yahara_River_at_Forton_Street_Bridge_at_Stoughton/"
    "WI_Yahara_River_at_Forton_Street_Bridge_at_Stoughton___2023-11-06T23-01-00Z.jpg",  # sky and wires only
}


def crop_px_for(key):
    """Top crop depth for an image key '720/<camId>/<file>.jpg'."""
    cam = key.split("/")[1] if "/" in key else ""
    return CROP_OVERRIDES.get(cam, CROP_PX)


def bottom_px_for(key):
    cam = key.split("/")[1] if "/" in key else ""
    return BOTTOM_OVERRIDES.get(cam, 0)


TH ={"mean_min": 40, "lapvar_min": 100, "std_min": 15, "kb_min": 15}


def measure(path, crop_px=CROP_PX, bottom_px=0):
    """Return (crop_bgr, metrics dict) for one image file, or (None, {...error}) if unreadable."""
    kb = path.stat().st_size / 1024
    img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)  # unicode-safe
    if img is None:
        return None, {"kb": kb, "read_ok": False}
    crop = img[crop_px:img.shape[0] - bottom_px, :, :]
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
        crop, met = measure(src, crop_px_for(key), bottom_px_for(key))
        met["crop_px"], met["crop_bottom_px"] = crop_px_for(key), bottom_px_for(key)
        if crop is not None:
            # crops are derived files: always rewrite so they match the current crop rule
            dest = CROP_DIR / key
            dest.parent.mkdir(parents=True, exist_ok=True)
            ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
            buf.tofile(str(dest))
        met["qc_fail"] = "not_river" if key in EXCLUDE_IMAGES else flag(met)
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
