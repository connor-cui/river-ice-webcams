# AI-assisted (Claude), 2026-11-16, see ai_log.md
"""One small photo per camera (40 per page) to check by eye that every camera actually shows the river.
Refinement round 2 found 'STANDPIPE' cameras filming an instrument; this sheet catches unnamed ones.
Usage: python camera_overview.py --manifest manifest.csv
"""
import argparse
import sys
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))   # works with python -I too (2026-11-17)
from qc_images import IMG_DIR, PROCESSED

TW, TH, COLS, PER = 240, 135, 8, 40


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="manifest.csv")
    a = ap.parse_args()
    m = pd.read_csv(PROCESSED / a.manifest).drop_duplicates("camera").sort_values("camera").reset_index(drop=True)
    out = PROCESSED / "camera_overview"
    out.mkdir(exist_ok=True)
    font = ImageFont.load_default(size=14)
    for p, start in enumerate(range(0, len(m), PER), 1):
        chunk = m.iloc[start:start + PER]
        rows = -(-len(chunk) // COLS)
        sheet = Image.new("RGB", (COLS * TW, rows * TH), "white")
        d = ImageDraw.Draw(sheet)
        for i, r in enumerate(chunk.itertuples()):
            x, y = (i % COLS) * TW, (i // COLS) * TH
            sheet.paste(Image.open(IMG_DIR / r.image_key).convert("RGB").resize((TW - 4, TH - 4)), (x + 2, y + 2))
            d.rectangle([x + 2, y + 2, x + 40, y + 20], fill="black")
            d.text((x + 5, y + 3), str(start + i + 1), fill="yellow", font=font)
        sheet.save(out / f"page_{p:02d}.jpg", quality=80)
    m[["camera"]].assign(n=range(1, len(m) + 1)).to_csv(out / "index.csv", index=False)
    print(f"{len(m)} cameras on {p} pages in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
