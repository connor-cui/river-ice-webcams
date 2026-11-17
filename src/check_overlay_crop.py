# AI-assisted (Claude), 2026-11-16, see ai_log.md
"""Check that the overlay crop removes ALL burned-in text, on every camera.

--where top    : band just BELOW the top crop line (rows crop .. crop+30)
--where bottom : the bottom 40 rows that remain after any bottom crop (refinement round 1: some
                 cameras burn the date or logo into the bottom of the frame)
Two images per camera (first and last in the manifest), because overlay formats change over time.
If text is visible in a band, that camera needs a (bigger) crop. 25 bands per page.
Usage: python check_overlay_crop.py --manifest manifest.csv --where bottom
"""
import argparse
import sys
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))   # works with python -I too (2026-11-17)
from qc_images import CROP_PX, IMG_DIR, PROCESSED, bottom_px_for, crop_px_for

PER_PAGE, LABEL_W = 25, 60


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="manifest.csv")
    ap.add_argument("--where", choices=["top", "bottom"], default="top")
    a = ap.parse_args()
    m = pd.read_csv(PROCESSED / a.manifest).sort_values(["camera", "image_time_utc"])
    picks = pd.concat([m.drop_duplicates("camera", keep="first"), m.drop_duplicates("camera", keep="last")])
    picks = picks.drop_duplicates("image_key").sort_values("camera").reset_index(drop=True)
    band = 30 if a.where == "top" else 40
    out_dir = PROCESSED / f"crop_check_{a.where}_{CROP_PX}px"
    out_dir.mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default(size=16)
    cams = {c: i + 1 for i, c in enumerate(picks.camera.unique())}
    index, page = [], 0
    for page, start in enumerate(range(0, len(picks), PER_PAGE), 1):
        chunk = picks.iloc[start:start + PER_PAGE]
        sheet = Image.new("RGB", (LABEL_W + 720, len(chunk) * (band + 4)), "white")
        d = ImageDraw.Draw(sheet)
        for i, r in enumerate(chunk.itertuples()):
            im = Image.open(IMG_DIR / r.image_key).convert("RGB")
            if a.where == "top":
                c = crop_px_for(r.image_key)
                box = (0, c, im.width, c + band)
            else:
                b = im.height - bottom_px_for(r.image_key)
                box = (0, b - band, im.width, b)
            sheet.paste(im.crop(box).resize((720, band)), (LABEL_W, i * (band + 4)))
            d.text((4, i * (band + 4) + 8), str(cams[r.camera]), fill="black", font=font)
            index.append({"n": cams[r.camera], "camera": r.camera, "image_key": r.image_key, "page": page})
        sheet.save(out_dir / f"page_{page:02d}.png")
    pd.DataFrame(index).to_csv(out_dir / "index.csv", index=False)
    print(f"{len(cams)} cameras, {len(picks)} images on {page} pages in {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
