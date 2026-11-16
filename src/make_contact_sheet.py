# AI-assisted (Claude), 2026-11-16, see ai_log.md
"""Blind contact sheets for the G1b label check.

Samples N ice + N open pairs from a manifest (fixed seed), draws them 8 per sheet with ONLY
an index number (no label), and writes a key CSV with a blank `verdict` column.
The checker fills verdict = ice / open / unclear for each index, then compare_check.py scores it.

Usage: python make_contact_sheet.py --manifest manifest_MN_2024-25.csv --n 25 --seed 2026
"""
import argparse
import sys
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"
# Use the CROPPED images: the raw overlay shows the date, and month predicts the label,
# so raw tiles would let the checker guess (finding from refinement pass 2).
IMG_DIR = PROCESSED / "images_crop100"  # updated after the all-camera crop check
TILE_W, TILE_H, COLS, PER_SHEET = 480, 271, 4, 8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="manifest_MN_2024-25.csv")
    ap.add_argument("--n", type=int, default=25)
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()

    OUT_DIR = PROCESSED / f"g1b_check_{Path(a.manifest).stem}_seed{a.seed}"
    if (OUT_DIR / "g1b_key.csv").exists():
        print(f"{OUT_DIR} already has a key: refusing to redraw sheets (they could mismatch it)")
        return 1
    m = pd.read_csv(PROCESSED / a.manifest)
    parts = [m[m.label == lab].sample(min(a.n, (m.label == lab).sum()), random_state=a.seed)
             for lab in ("ice", "open")]
    s = pd.concat(parts).sample(frac=1, random_state=a.seed).reset_index(drop=True)  # shuffle
    s.insert(0, "idx", range(1, len(s) + 1))
    s["verdict"] = ""
    s["note"] = ""

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default(size=28)
    for sheet_no, start in enumerate(range(0, len(s), PER_SHEET), 1):
        chunk = s.iloc[start:start + PER_SHEET]
        rows = -(-len(chunk) // COLS)
        sheet = Image.new("RGB", (COLS * TILE_W, rows * TILE_H), "white")
        for i, r in enumerate(chunk.itertuples()):
            im = Image.open(IMG_DIR / r.image_key).convert("RGB").resize((TILE_W - 6, TILE_H - 6))
            x, y = (i % COLS) * TILE_W + 3, (i // COLS) * TILE_H + 3
            sheet.paste(im, (x, y))
            d = ImageDraw.Draw(sheet)
            d.rectangle([x, y + TILE_H - 50, x + 70, y + TILE_H - 8], fill="black")
            d.text((x + 8, y + TILE_H - 48), f"#{r.idx}", fill="yellow", font=font)
        sheet.save(OUT_DIR / f"sheet_{sheet_no:02d}.jpg", quality=85)

    s.to_csv(OUT_DIR / "g1b_key.csv", index=False)
    print(f"{len(s)} pairs on {sheet_no} sheets in {OUT_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
