# AI-assisted (Claude), 2026-11-18, see ai_log.md
"""Fresh validation set from recovered visits (docs/fresh_visits_protocol.md).

  python score_fresh.py sheets   blind contact sheets of every recovered photo (no label, no prediction)
                                 -> data/recovered/check/sheet_*.jpg + key.csv
                                 (then write data/recovered/check/verdicts_claude.csv: tile, verdict, crew_visible)
  python score_fresh.py score    ONCE: v1, v2, v3 on the recovered photos -> results/fresh_*.csv, results/fresh_SCORED.txt
"""
import datetime as dt
import sys
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_utils as ev  # noqa: E402
import make_splits as ms  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
REC = ROOT / "data" / "recovered"
CHK = REC / "check"
RES = ROOT / "results"
STAMP = RES / "fresh_SCORED.txt"


def sheets(seed=7):
    d = pd.read_csv(REC / "table.csv").sample(frac=1, random_state=seed).reset_index(drop=True)
    d["tile"] = range(2000, 2000 + len(d))
    CHK.mkdir(parents=True, exist_ok=True)
    for i in range(0, len(d), 20):
        sheet = np.full((4 * 250, 5 * 420, 3), 255, np.uint8)
        for j, r in enumerate(d.iloc[i:i + 20].itertuples()):
            im = cv2.imdecode(np.fromfile(str(REC / "crops" / r.image_key), np.uint8), cv2.IMREAD_COLOR)
            t = cv2.resize(im, (410, 220))
            cv2.putText(t, str(r.tile), (4, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            y, x = (j // 5) * 250, (j % 5) * 420
            sheet[y:y + 220, x:x + 410] = t
        cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tofile(str(CHK / f"sheet_{i // 20:02d}.jpg"))
    d[["tile", "image_key"]].to_csv(CHK / "key.csv", index=False)
    print(f"{len(d)} photos, {int(np.ceil(len(d) / 20))} sheets -> {CHK}")


def embed(keys, version):
    import torch
    import phase2_models as pm
    from PIL import Image
    torch.set_num_threads(4)
    name = "dinov2_vits14" if version == "v1" else "dinov2_vitb14"
    m = (pm.backbone(name) if version == "v1" else torch.hub.load("facebookresearch/dinov2", name)).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(keys), 8):
            x = torch.stack([pm.EVAL_TF(Image.open(REC / "crops" / k).convert("RGB")) for k in keys[i:i + 8]])
            if version == "v1":
                out.append(m(x).numpy())
            else:
                o = m.forward_features(x)
                out.append(torch.cat([o["x_norm_clstoken"], o["x_norm_patchtokens"].mean(1)], 1).numpy())
    return np.concatenate(out)


def score():
    if STAMP.exists():
        sys.exit(f"REFUSING: already scored ({STAMP.read_text().splitlines()[0]})")
    d = pd.read_csv(REC / "table.csv")
    v = pd.read_csv(CHK / "key.csv").merge(pd.read_csv(CHK / "verdicts_claude.csv"), on="tile")
    d = d.merge(v[["image_key", "verdict", "crew_visible"]], on="image_key", validate="1:1")
    cams = pd.read_csv(ROOT / "data" / "interim" / "cameras_cold.csv").rename(columns={"monitoring_location_id": "site"})
    xy = cams.drop_duplicates("site").set_index("site")[["lat", "lng"]]
    d["group"] = d.site.map(ms.gage_groups(xy.loc[sorted(d.site.unique())].reset_index()))
    models = {"v1": ROOT / "models" / "dinov2_probe.joblib", "v2": ROOT / "models" / "dinov2b_clsmean_probe.joblib",
              "v3": ROOT / "models" / "v3_dinov2b_clsmean_all.joblib"}
    X1 = embed(d.image_key.tolist(), "v1")
    Xb = embed(d.image_key.tolist(), "v2")
    for k, path in models.items():
        m = joblib.load(path)
        X = X1 if k == "v1" else Xb
        d[f"p_{k}"] = m["clf"].predict_proba(m["features"].transform(X))[:, 1]
    d["y_photo"] = np.where(d.verdict == "I", 1, np.where(d.verdict == "O", 0, -1))
    rows = []
    sets = {"clear photos, photo truth": (d[d.y_photo >= 0], "y_photo"),
            "clear photos, USGS label": (d[d.y_photo >= 0], "y"),
            "all photos, USGS label": (d, "y")}
    for river in ("locked-test river", "dev river", "river new to the project"):
        sets[f"clear photos, photo truth, {river}"] = (d[(d.y_photo >= 0) & (d.river == river)], "y_photo")
    for name, (g, truth) in sets.items():
        if len(g) == 0 or g[truth].nunique() < 2:
            rows.append({"photos": name, "n": len(g), "note": "one class only"})
            continue
        for k in models:
            gg = g.assign(y=g[truth], pred=(g[f"p_{k}"] >= 0.5).astype(int))
            s = ev.summary(gg.y, gg.pred, gg[f"p_{k}"])
            lo, hi = ev.site_bootstrap_ci(gg, "bal_acc", n_boot=2000, seed=1)
            rows.append({"photos": name, "model": k, "n": len(g), "n_ice": int(gg.y.sum()), "bal_acc": s["bal_acc"],
                         "ci": f"[{lo:.3f}, {hi:.3f}]", "roc_auc": s["roc_auc"]})
    res = pd.DataFrame(rows)
    g = d[d.y_photo >= 0].assign(y=lambda x: x.y_photo)
    g = g.assign(A=(g.p_v2 >= 0.5).astype(int), B=(g.p_v1 >= 0.5).astype(int))
    obs, lo, hi = ev.paired_site_bootstrap_diff(g, "A", "B", n_boot=2000, seed=1)
    prim = pd.DataFrame([{"comparison": "v2 - v1, clear recovered photos, photo verdict as truth", "n": len(g),
                          "n_ice": int(g.y.sum()), "diff": obs, "ci": f"[{lo:+.3f}, {hi:+.3f}]", "holds": bool(lo > 0),
                          "too_small": bool(g.y.sum() < 20)}])
    agree = pd.crosstab(d.label, d.verdict)
    res.to_csv(RES / "fresh_results.csv", index=False)
    prim.to_csv(RES / "fresh_primary.csv", index=False)
    agree.to_csv(RES / "fresh_label_vs_photo.csv")
    d.drop(columns=[c for c in d.columns if c in ("mean_grey", "std_grey", "lap_var", "kb", "read_ok")]).to_csv(
        RES / "fresh_predictions.csv", index=False)
    STAMP.write_text(f"scored {dt.datetime.now().isoformat(timespec='seconds')}\n", encoding="utf-8")
    pd.set_option("display.width", 200)
    print(res.round(3).to_string(index=False))
    print(prim.round(3).to_string(index=False))
    print(agree)


if __name__ == "__main__":
    {"sheets": sheets, "score": score}.get(sys.argv[1] if len(sys.argv) > 1 else "", lambda: sys.exit(__doc__))()
