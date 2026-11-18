# AI-assisted (Claude), 2026-11-17, see ai_log.md
"""The ONE look at held-out data for the adopted improvement (docs/improvement_protocol.md).

Reads results/improve_dev_decision.txt. If a candidate was adopted, trains it on all dev images exactly as the
frozen model was trained (lr_cv: grouped C search, class weights, threshold 0.5) and scores it once on
  - the locked test set (209 images; already scored once by the frozen model) and
  - winter 2022-23 (256 images; already scored once by the frozen model),
labelled as a NON-CONFIRMATORY SECOND LOOK, next to the frozen model's first-look numbers on the same images.
Writes results/improve_confirm_*.csv and results/improve_confirm_SCORED.txt; refuses to run twice.
"""
import datetime as dt
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_utils as ev  # noqa: E402
import improve_dev as idv  # noqa: E402
import improve_lib as il  # noqa: E402
import lr_cv  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
STAMP = RES / "improve_confirm_SCORED.txt"
FILES = {"C1 DINOv2-S CLS+mean": "vits14_clsmean", "C2 DINOv2-B CLS": "vitb14_cls",
         "C3 DINOv2-B CLS+mean": "vitb14_clsmean", "C4 DINOv2-L CLS": "vitl14_cls",
         "C5 DINOv2-L CLS+mean": "vitl14_clsmean", "C6 SigLIP So400m": "siglip"}


def fit_predict(dev, f, rows):
    Xd = idv.emb(f, dev.image_key)
    C = lr_cv.choose_C(Xd, dev.y.to_numpy(), dev.group.to_numpy())
    feat = lr_cv.Features().fit(Xd)
    clf = lr_cv._fit(feat.transform(Xd), dev.y.to_numpy(), C)
    return lambda keys: clf.predict_proba(feat.transform(idv.emb(f, keys)))[:, 1]


def main():
    if STAMP.exists():
        sys.exit(f"REFUSING: already scored ({STAMP.read_text().splitlines()[0]})")
    decision = (RES / "improve_dev_decision.txt").read_text(encoding="utf-8").split(": ", 1)[1].strip()
    if decision.startswith("B0"):
        sys.exit("No candidate was adopted on dev; nothing to confirm (the frozen model stays).")
    dev = il.dev_table()
    frames = pd.read_csv(ROOT / "data" / "extra_frames" / "frames.csv")
    frames = frames[frames.qc_pass]
    base = next(n for n in FILES if decision.startswith(n) or n in decision)
    pred = fit_predict(dev, FILES[base], None)
    flip = "flip TTA" in decision
    multi = "multi-frame" in decision
    if flip:
        pred = fit_predict(dev, FILES[base] + "_flip", None)

    def score_set(name, df, p_frozen):
        p = pred(df.image_key)
        if multi:
            p = np.array([np.median(pred([k] + frames[frames.image_key == k].extra_key.tolist()))
                          for k in df.image_key])
        rows = []
        for model, q in (("frozen DINOv2-S CLS (first look)", p_frozen), (f"{decision} (SECOND LOOK)", p)):
            g = df.assign(pred=(q >= 0.5).astype(int))
            s = ev.summary(g.y, g.pred, q)
            lo, hi = ev.site_bootstrap_ci(g, "bal_acc", n_boot=2000, seed=1)
            rows.append({"set": name, "model": model, "n": len(g), "n_ice": int(g.y.sum()), "bal_acc": s["bal_acc"],
                         "ci": f"[{lo:.3f}, {hi:.3f}]", "roc_auc": s["roc_auc"]})
        g = df.assign(A=(p >= 0.5).astype(int), B=(p_frozen >= 0.5).astype(int))
        obs, lo, hi = ev.paired_site_bootstrap_diff(g, "A", "B", n_boot=2000, seed=1)
        rows.append({"set": name, "model": "difference (adopted - frozen)", "n": len(g), "bal_acc": obs,
                     "ci": f"[{lo:+.3f}, {hi:+.3f}]"})
        return rows

    t = pd.read_csv(RES / "phase3_test_predictions_all.csv")
    e = pd.read_csv(RES / "external_2022_23_predictions.csv")
    rows = score_set("locked test (reused)", t, t.p_probe_dinov2_vits14.to_numpy())
    rows += score_set("winter 2022-23 (reused)", e, e.p_probe_dinov2_vits14.to_numpy())
    out = pd.DataFrame(rows)
    out.to_csv(RES / "improve_confirm_results.csv", index=False)
    STAMP.write_text(f"scored {dt.datetime.now().isoformat(timespec='seconds')} model: {decision}\n", encoding="utf-8")
    pd.set_option("display.width", 200)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    sys.exit(main())
