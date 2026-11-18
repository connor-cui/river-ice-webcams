# AI-assisted (Claude), 2026-11-18, see ai_log.md
"""Error analysis (read-only on existing predictions; no model is chosen or tuned here).

Collects every prediction already made:
  dev out-of-fold  v1 (DINOv2-S CLS, results/oof_probe_local.csv) and C3 (DINOv2-B CLS+mean, recomputed with lr_cv on the
                   locked folds, exactly as improve_dev.py did)
  locked test      v1 (results/phase3_test_predictions_all.csv)
  winter 2022-23   v1 (results/external_2022_23_predictions.csv)
and looks for bugs / methodology flaws: error rates by photo-to-reading gap, before vs after the crew, month,
local hour, image-quality metrics, camera, and how concentrated errors are on a few sites.

  python error_analysis.py tables   -> results/error_analysis_*.csv
  python error_analysis.py sheets   -> data/error_check/sheet_*.jpg: ALL v1 errors + an equal random sample of correct
                                       photos, shuffled, with NO label / prediction shown (blind visual check);
                                       data/error_check/key.csv (hidden key, not shown during the check)
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import improve_lib as il  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
CHK = ROOT / "data" / "error_check"


def collect():
    s = pd.read_csv(RES / "splits.csv")
    q = pd.read_csv(ROOT / "data" / "processed" / "manifest_qc.csv")[["image_key", "control_condition", "mean_grey",
                                                                      "std_grey", "lap_var", "kb", "image_time_utc"]]
    q = q.drop_duplicates("image_key")
    meta = s.merge(q, on="image_key", how="left")
    dev = il.dev_table()
    oof = pd.read_csv(RES / "oof_probe_local.csv")[["image_key", "p_probe_dinov2_vits14"]]
    p_c3 = il.oof(dev, il.load_emb(ROOT / "data" / "improve" / "emb_vitb14_clsmean.npz", dev.image_key).astype(np.float32))
    dv = dev[["image_key"]].assign(p_c3=p_c3).merge(oof, on="image_key").rename(columns={"p_probe_dinov2_vits14": "p_v1"})
    dv["set"] = "dev (out-of-fold)"
    t = pd.read_csv(RES / "phase3_test_predictions_all.csv")[["image_key", "p_probe_dinov2_vits14"]]
    t = t.rename(columns={"p_probe_dinov2_vits14": "p_v1"}).assign(set="locked test")
    rows = pd.concat([dv, t]).merge(meta, on="image_key", how="left")
    e = pd.read_csv(ROOT / "data" / "external_2022_23" / "table.csv")
    ep = pd.read_csv(RES / "external_2022_23_predictions.csv")[["image_key", "p_probe_dinov2_vits14"]]
    e = e.merge(ep.rename(columns={"p_probe_dinov2_vits14": "p_v1"}), on="image_key").assign(set="winter 2022-23")
    e = e[[c for c in rows.columns if c in e.columns]]
    d = pd.concat([rows, e], ignore_index=True)
    d["y"] = (d.label == "ice").astype(int)
    d["pred_v1"] = (d.p_v1 >= 0.5).astype(int)
    d["err_v1"] = d.pred_v1 != d.y
    d["err_type"] = np.where(~d.err_v1, "correct", np.where(d.y == 1, "missed ice", "false ice"))
    cams = pd.read_csv(ROOT / "data" / "interim" / "cameras_cold.csv").set_index("camId").tz.to_dict()
    t_img = pd.to_datetime(d.image_key.str.extract(r"___(.+)Z\.jpg")[0], format="%Y-%m-%dT%H-%M-%S", utc=True)
    d["local_hour"] = [ti.tz_convert(cams.get(c, "America/Chicago")).hour for ti, c in zip(t_img, d.camera)]
    d["when"] = np.where(d.gap_min < 0, "before crew", "after crew")
    return d


def rate(d, by):
    g = d.groupby(by, observed=True)
    return pd.DataFrame({"n": g.size(), "n_ice": g.y.sum(),
                         "missed_ice_rate": g.apply(lambda x: (x.err_v1 & (x.y == 1)).sum() / max((x.y == 1).sum(), 1)),
                         "false_ice_rate": g.apply(lambda x: (x.err_v1 & (x.y == 0)).sum() / max((x.y == 0).sum(), 1))}
                        ).round(3)


def tables():
    d = collect()
    d.to_csv(RES / "error_analysis_predictions.csv", index=False)
    out = []
    for name, col in [("gap |min|", pd.cut(d.gap_min.abs(), [0, 30, 50, 80.1])), ("before/after crew", "when"),
                      ("month", "month"), ("local hour", pd.cut(d.local_hour, [0, 9, 12, 15, 24], right=False)),
                      ("mean grey", pd.qcut(d.mean_grey, 4)), ("sharpness (lap var)", pd.qcut(d.lap_var, 4)),
                      ("set", "set")]:
        t = rate(d, col if isinstance(col, str) else col.rename(name)).reset_index()
        t.insert(0, "factor", name)
        t = t.rename(columns={t.columns[1]: "level"})
        t["level"] = t["level"].astype(str)
        out.append(t)
    tab = pd.concat(out)
    tab.to_csv(RES / "error_analysis_factors.csv", index=False)
    pd.set_option("display.width", 200)
    print(tab.to_string(index=False))
    # concentration on sites
    e = d[d.err_v1]
    per = e.groupby("camera").size().sort_values(ascending=False)
    tot = d.groupby("camera").size()
    top = pd.DataFrame({"errors": per, "photos": tot.reindex(per.index)}).head(12)
    top.to_csv(RES / "error_analysis_top_cameras.csv")
    print(f"\n{len(e)} v1 errors over {len(d)} photos; on {per.size} cameras; top 10 cameras hold "
          f"{per.head(10).sum()} ({per.head(10).sum() / len(e):.0%})")
    print(top.to_string())
    dev = d[d.set == "dev (out-of-fold)"]
    both = pd.crosstab((dev.p_v1 >= .5) != dev.y, (dev.p_c3 >= .5) != dev.y, rownames=["v1 wrong"], colnames=["C3 wrong"])
    print("\ndev errors v1 vs C3:\n", both)


def sheets(seed=5):
    d = pd.read_csv(RES / "error_analysis_predictions.csv")
    err = d[d.err_v1]
    ok = d[~d.err_v1].sample(len(err), random_state=seed)
    pick = pd.concat([err, ok]).sample(frac=1, random_state=seed).reset_index(drop=True)
    pick["tile"] = range(len(pick))
    CHK.mkdir(parents=True, exist_ok=True)
    dirs = [ROOT / "data" / "processed" / "images_crop100", ROOT / "data" / "external_2022_23" / "crops"]
    for i in range(0, len(pick), 20):
        sheet = np.full((4 * 250, 5 * 420, 3), 255, np.uint8)
        for j, r in enumerate(pick.iloc[i:i + 20].itertuples()):
            src = next(dd / r.image_key for dd in dirs if (dd / r.image_key).exists())
            im = cv2.imdecode(np.fromfile(str(src), np.uint8), cv2.IMREAD_COLOR)
            t = cv2.resize(im, (410, 220))
            cv2.putText(t, str(r.tile), (4, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            y, x = (j // 5) * 250, (j % 5) * 420
            sheet[y:y + 220, x:x + 410] = t
        cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tofile(str(CHK / f"sheet_{i // 20:02d}.jpg"))
    pick[["tile", "image_key", "set", "label", "p_v1", "err_type"]].to_csv(CHK / "key.csv", index=False)
    print(f"{len(pick)} tiles ({len(err)} errors + {len(ok)} correct), {int(np.ceil(len(pick) / 20))} sheets -> {CHK}")


if __name__ == "__main__":
    {"tables": tables, "sheets": sheets}.get(sys.argv[1] if len(sys.argv) > 1 else "", lambda: sys.exit(__doc__))()
