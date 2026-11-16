# AI-assisted (Claude), 2026-11-16, see ai_log.md
"""Check that the overlay crop removes ALL burned-in text, on every camera.

For one image per camera, show the band just BELOW the crop line (rows CROP_PX .. CROP_PX+30).
If any text is visible in a band, that camera needs a bigger crop. 25 cameras per page.
Usage: python check_overlay_crop.py --manifest manifest.csv
"""
import argparse
import sys
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from qc_images import CROP_PX, IMG_DIR, PROCESSED, crop_px_for

BAND, PER_PAGE, LABEL_W = 30, 25, 60


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="manifest.csv")
    a = ap.parse_args()
    m = pd.read_csv(PROCESSED / a.manifest).drop_duplicates("camera").reset_index(drop=True)
    out_dir = PROCESSED / f"crop_check_{CROP_PX}px"
    out_dir.mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default(size=16)
    index = []
    for page, start in enumerate(range(0, len(m), PER_PAGE), 1):
        chunk = m.iloc[start:start + PER_PAGE]
        sheet = Image.new("RGB", (LABEL_W + 720, len(chunk) * (BAND + 4)), "white")
        d = ImageDraw.Draw(sheet)
        for i, r in enumerate(chunk.itertuples()):
            n = start + i + 1
            im = Image.open(IMG_DIR / r.image_key).convert("RGB")
            c = crop_px_for(r.image_key)
            sheet.paste(im.crop((0, c, 720, c + BAND)), (LABEL_W, i * (BAND + 4)))
            d.text((4, i * (BAND + 4) + 6), str(n), fill="black", font=font)
            index.append({"n": n, "camera": r.camera, "page": page})
        sheet.save(out_dir / f"page_{page:02d}.png")
    pd.DataFrame(index).to_csv(out_dir / "index.csv", index=False)
    print(f"{len(m)} cameras on {page} pages in {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
