# AI-assisted (Claude), 2026-11-22, see ai_log.md
"""A blind review page for the dev errors nobody has looked at yet (reports/Next experiment after temporal null.md).

v2 makes 70 out-of-fold errors on the 1,350 dev photos; 19 of them have no photo verdict. They decide how much a model
that "sees better" could still gain (+0.005 if they look like the reviewed errors, up to +0.020 if all are genuine).
The page mixes those 19 with 19 decoys: correct dev photos without a verdict, matched on label and on v2's margin, so the
reviewer cannot tell which photos are errors. The page shows only the photo: no label, no model output, no AI verdict.

  python src/make_error_review.py     -> checks/error_review.html (open in a browser; works offline)
                                         checks/error_review_key.csv (answer key: do NOT open before finishing)
  python src/compare_error_review.py checks/error_review_connor.csv   (after the review)
"""
import base64
import io
import json
import sys
from pathlib import Path

import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_label_check as mlc  # noqa: E402  (same page, same I/O/P/U rules)

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "checks"
SEED = 20261122


def pick():
    p = pd.read_csv(ROOT / "results" / "temporal_dev_predictions.csv")      # p_S = v2 out of fold (main folds)
    lab = pd.read_csv(ROOT / "results" / "splits.csv").set_index("image_key").label
    v = set(pd.read_csv(ROOT / "results" / "photo_verdicts.csv").image_key)
    p["label"], p["wrong"], p["has_verdict"] = p.image_key.map(lab), (p.p_S >= .5).astype(int) != p.y, p.image_key.isin(v)
    err = p[p.wrong & ~p.has_verdict].assign(group="error")
    pool = p[~p.wrong & ~p.has_verdict]
    # decoys: for each error, the correct photo with the same label and the closest v2 margin |p - 0.5| (no reuse),
    # so errors cannot be spotted by looking harder or easier than the rest
    pool = pool.assign(m=(pool.p_S - .5).abs())
    taken, dec = set(), []
    for r in err.assign(m=(err.p_S - .5).abs()).sort_values("m").itertuples():
        c = pool[(pool.label == r.label) & ~pool.image_key.isin(taken)]
        j = (c.m - r.m).abs().idxmin()
        taken.add(c.image_key[j])
        dec.append(c.loc[[j]])
    dec = pd.concat(dec).drop(columns="m").assign(group="decoy")
    out = pd.concat([err, dec]).sample(frac=1, random_state=SEED).reset_index(drop=True)
    out["photo"] = range(1, len(out) + 1)
    return out


def main():
    if (OUT / "error_review_key.csv").exists() and "--force" not in sys.argv:
        sys.exit("checks/error_review_key.csv exists: rebuilding could re-number the photos and mismatch answers "
                 "already given. Use --force only if no answers were collected yet.")
    d = pick()
    assert (d.group == "error").sum() == 19, "expected the 19 unreviewed dev errors"
    OUT.mkdir(exist_ok=True)
    items = []
    for r in d.itertuples():
        src = next(dd / r.image_key for dd in mlc.DIRS if (dd / r.image_key).exists())
        im = Image.open(src).convert("RGB")
        im.thumbnail((900, 900))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=82)
        items.append({"n": int(r.photo), "src": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()})
    page = (mlc.PAGE.replace("__ITEMS__", json.dumps(items))
            .replace("(blind label check)", "(blind review)").replace("River ice label check", "River ice blind review")
            .replace("checks/label_check_connor.csv", "checks/error_review_connor.csv")
            .replace('a.download = "label_check_connor.csv"', 'a.download = "error_review_connor.csv"')
            .replace('"labelcheck"', '"errorreview"')
            .replace("public domain. 80 photos.", f"public domain. {len(d)} photos."))
    (OUT / "error_review.html").write_text(page, encoding="utf-8")
    d[["photo", "image_key", "label", "p_S", "group"]].rename(columns={"p_S": "p_v2"}).to_csv(
        OUT / "error_review_key.csv", index=False)
    print(f"{len(d)} photos ({(d.group == 'error').sum()} errors + {(d.group == 'decoy').sum()} decoys) -> "
          f"{OUT / 'error_review.html'} ({(OUT / 'error_review.html').stat().st_size // 1_000_000} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
