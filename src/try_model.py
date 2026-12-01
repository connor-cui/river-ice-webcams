# AI-assisted (Claude), 2026-11-17, see ai_log.md
"""Try the model yourself: ice or open water?

Default model v3: frozen DINOv2-base [CLS + mean patch] + logistic regression trained on all 1,815 labelled photos
(models/v3_dinov2b_clsmean_all.joblib). --model v1 is the frozen DINOv2-small model scored in the results
(models/dinov2_probe.joblib, trained on the 1,350 dev images); --model v2 is v3's recipe trained on dev only.

Examples (run from the project folder; the first run downloads DINOv2 if it is not cached yet):
  .venv\\Scripts\\python.exe src\\try_model.py --list-cameras WI
  .venv\\Scripts\\python.exe src\\try_model.py --camera WI_Wolf_River_at_New_London --date 2025-01-15
  .venv\\Scripts\\python.exe src\\try_model.py --camera WI_Wolf_River_at_New_London --date 2025-01-10 --days 10
  .venv\\Scripts\\python.exe src\\try_model.py --camera MN_Red_Lake_River_at_Crookston --latest
  .venv\\Scripts\\python.exe src\\try_model.py --image C:\\path\\photo.jpg  (or a folder of .jpg files)
Results open as a web page: tryit/index.html (photo, P(ice), call, and whether the model ever saw that river).
Models: --model v3 (default: DINOv2-base, all 1,815 labelled photos), v1 (the frozen model scored in the
results), v2 (v3's recipe trained on dev only).

Notes:
- USGS photos are cropped with the project's overlay rules (top text bar, camera-specific bottom bars).
  Your own photos are not cropped unless you pass --crop-top N.
- REVIEW marks photos with P(ice) within 0.194 of 0.5 (the review flag's frozen dev threshold, set for v2; added
  2026-11-19, AI-assisted (Claude)): a person should look at these.
- With --model v1 (the only model whose uncertainty was tested, depth round 2026-11-30, AI-assisted (Claude)):
  each photo also gets a calibrated P(ice), a 95% answer set ("ice", "open" or "ice or open"), and REVIEW uses the
  Learn-then-Test threshold 0.19 (held-out error 3.5% on the photos it accepts). See src/v1_uncertainty.py.
- --season (v1 only): with --camera, --date and --days, also gives a daily ice state per day from a sticky HMM and
  the ice-on / ice-off dates (7-day runs). The daily state is as accurate as a plain threshold against USGS records
  but switches far less (about 1 ice period per winter instead of 5); the dates were no more accurate than a plain threshold (about 11 days from USGS on average).
- P(ice) >= 0.5 is called ice. The model was tested on rivers it never saw (balanced accuracy 0.94 on the locked
  test), but only on northern-US USGS cameras in daylight, Nov-Apr, with full ice cover vs clear water. Shore ice,
  night photos, fog, snow on the lens, or other kinds of cameras are outside what it was tested on.
"""
import argparse
import base64
import html
import io
import sys
import webbrowser
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
REVIEW_MARGIN = 0.19411730766296387   # review flag threshold, results/review_flag_threshold.txt
ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "models" / "dinov2_probe.joblib"              # v1: frozen model, scored on the locked test
MODEL_V2 = ROOT / "models" / "dinov2b_clsmean_probe.joblib"   # v2: adopted by the improvement experiments
MODEL_V3 = ROOT / "models" / "v3_dinov2b_clsmean_all.joblib"  # v3: v2 recipe trained on ALL 1,815 labelled photos
TRY = ROOT / "tryit"
BUCKET = "https://usgs-nims-images.s3.amazonaws.com/"


# ------------------------------------------------------------------ model
def build_model():
    """Fit the final DINOv2 probe on all dev images (same code path as score_test.fit_predict)."""
    import joblib
    import lr_cv
    import score_test as st
    dev, _ = st.tables(with_test_labels=False)
    z = np.load(st.DEV_EMB / "emb_dinov2_vits14.npz", allow_pickle=True)
    lk = dict(zip(z["keys"], z["emb"]))
    X = np.stack([lk[k] for k in dev.image_key])
    y, g = dev.y.to_numpy(), dev.group.to_numpy()
    C = lr_cv.choose_C(X, y, g)
    f = lr_cv.Features().fit(X)
    clf = lr_cv._fit(f.transform(X), y, C)
    MODEL.parent.mkdir(exist_ok=True)
    joblib.dump({"features": f, "clf": clf, "C": C, "n_train": len(dev), "splits_md5": st.md5(st.RES / "splits.csv"),
                 "backbone": "facebookresearch/dinov2 dinov2_vits14 (CLS token)", "input": "224x448"}, MODEL)
    print(f"saved {MODEL} (C={C}, trained on {len(dev)} dev images)")


def build_model_v2():
    """v2 = DINOv2-B/14, [CLS, mean patch token], logistic regression on all dev images
    (docs/improvement_protocol.md; dev 0.931 vs 0.903; held-out second look: no measurable difference)."""
    import joblib
    import improve_lib as il
    import lr_cv
    dev = il.dev_table()
    X = il.load_emb(ROOT / "data" / "improve" / "emb_vitb14_clsmean.npz", dev.image_key).astype(np.float32)
    y, g = dev.y.to_numpy(), dev.group.to_numpy()
    C = lr_cv.choose_C(X, y, g)
    f = lr_cv.Features().fit(X)
    clf = lr_cv._fit(f.transform(X), y, C)
    joblib.dump({"features": f, "clf": clf, "C": C, "n_train": len(dev),
                 "backbone": "facebookresearch/dinov2 dinov2_vitb14 ([CLS, mean patch])", "input": "224x448"}, MODEL_V2)
    print(f"saved {MODEL_V2} (C={C})")


def load_model(version="v1"):
    import joblib
    if version == "v3":
        if not MODEL_V3.exists():
            import build_v3
            build_v3.save_model_only()          # fits and saves the model; does not rewrite results/
        return joblib.load(MODEL_V3)
    path, build = (MODEL, build_model) if version == "v1" else (MODEL_V2, build_model_v2)
    if not path.exists():
        build()
    return joblib.load(path)


_BACKBONES = {}


def embed(images, version="v1"):
    import torch
    import phase2_models as pm
    torch.set_num_threads(4)
    name = "dinov2_vits14" if version == "v1" else "dinov2_vitb14"
    if name not in _BACKBONES:
        _BACKBONES[name] = (pm.backbone(name) if version == "v1"
                            else torch.hub.load("facebookresearch/dinov2", name)).eval()
    m = _BACKBONES[name]
    with torch.no_grad():
        x = torch.stack([pm.EVAL_TF(im.convert("RGB")) for im in images])
        if version == "v1":
            return m(x).numpy()
        o = m.forward_features(x)
        return torch.cat([o["x_norm_clstoken"], o["x_norm_patchtokens"].mean(1)], 1).numpy()


# ------------------------------------------------------------------ inputs
def crop_usgs(im, key):
    from qc_images import bottom_px_for, crop_px_for
    top, bottom = crop_px_for(key), bottom_px_for(key)
    return im.crop((0, top, im.width, im.height - bottom))


def camera_frames(cam, date, days, per_day, latest):
    import http_cache as h
    import pair_images as pi
    now = pd.Timestamp.now(tz="UTC")
    if latest:                                   # the last 2 days, listed fresh (not from the download cache)
        start, end = now - pd.Timedelta(days=2), now
    else:
        start = pd.Timestamp(date, tz="UTC")
        end = start + pd.Timedelta(days=days)
    keys = pi.list_window(cam, start, end, 60, use_cache=end < now - pd.Timedelta(days=1))
    if not keys:
        sys.exit(f"No photos found for {cam} between {start:%Y-%m-%d} and {end:%Y-%m-%d}. "
                 "Check the name with --list-cameras.")
    df = pd.DataFrame(keys, columns=["key", "time", "size"])
    cams = pd.read_csv(ROOT / "data" / "interim" / "cameras_cold.csv")
    tz = cams.set_index("camId").tz.get(cam, "America/Chicago")
    local_hour = df.time.dt.tz_convert(tz).dt.hour
    df = df[(local_hour >= 9) & (local_hour <= 15)]                       # daylight at the camera (local time)
    if df.empty:
        sys.exit("No daylight photos in that window.")
    if latest:
        df = df.tail(per_day)
    else:
        df = df.groupby(df.time.dt.date, group_keys=False).apply(
            lambda g: g.iloc[np.linspace(0, len(g) - 1, min(per_day, len(g))).astype(int)])
    out = []
    for k in df.key:
        im = Image.open(io.BytesIO(h.get(BUCKET + k, pause=0.2, use_cache=False))).convert("RGB")
        out.append((k.split("/")[-1], crop_usgs(im, k)))
    return out


def local_frames(paths, crop_top):
    files = []
    for p in map(Path, paths):
        files += sorted(p.glob("*.jp*g")) if p.is_dir() else [p]
    out = []
    for f in files:
        im = Image.open(f).convert("RGB")
        if crop_top:
            im = im.crop((0, crop_top, im.width, im.height))
        out.append((f.name, im))
    return out


def seen_status(cam, version="v3"):
    """Judged per GAGE (a new camera at a gage the model trained on is not a new river)."""
    s = pd.read_csv(ROOT / "results" / "splits.csv")
    cams = pd.read_csv(ROOT / "data" / "interim" / "cameras_cold.csv")
    site = cams.set_index("camId").monitoring_location_id.get(cam)
    hit = s[(s.camera == cam) | (s.site == site)]
    ext = pd.read_csv(ROOT / "results" / "external_2022_23_predictions.csv")   # tracked; the photos v3 trained on
    in_2223 = cam in set(ext.camera) or site in set(ext.site)
    if version == "v3":
        return ("a river the model trained on (v3 uses every labelled photo)" if (not hit.empty or in_2223)
                else "never used in the project (new camera: a real test of the model)")
    if hit.empty:
        return "never used in training (new camera)"
    return {"dev": "a training (dev) river", "test": "a locked-test river (never trained on)"}[hit.split.iloc[0]]


# ------------------------------------------------------------------ output
def write_page(rows, title, note, season_html=""):
    (TRY / "images").mkdir(parents=True, exist_ok=True)
    cards = []
    for i, (name, im, p, extra) in enumerate(rows):
        fn = f"images/{i:03d}.jpg"
        im.save(TRY / fn, quality=90)                    # a copy to keep; the page embeds its own
        buf = io.BytesIO()
        small = im.copy()
        small.thumbnail((900, 900))
        small.save(buf, format="JPEG", quality=85)
        fn = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
        call = "ICE" if p >= 0.5 else "open water"
        col = "#2a78d6" if p >= 0.5 else "#1baf7a"
        if (extra is None and abs(p - 0.5) <= REVIEW_MARGIN) or (extra and extra[1]):   # doubtful: a person should look
            call += " · REVIEW"
        cards.append(f'<figure><img src="{fn}" alt="{html.escape(name)}"><figcaption><b style="color:{col}">{call}</b>'
                     f' &nbsp;P(ice) = {p:.2f}{html.escape(extra[0]) if extra else ""}<div class="bar"><span style="width:{p * 100:.0f}%;background:{col}">'
                     f'</span></div><small>{html.escape(name)}</small></figcaption></figure>')
    page = f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Ice or open water</title><style>
body{{font-family:system-ui,sans-serif;margin:16px;background:#fcfcfb;color:#0b0b0b}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:14px}}
figure{{margin:0;background:#fff;border:1px solid #e4e3df;border-radius:8px;overflow:hidden}}
img{{width:100%;display:block}} figcaption{{padding:8px 10px}} small{{color:#52514e}}
.bar{{height:6px;background:#eee;border-radius:3px;margin:6px 0}} .bar span{{display:block;height:6px;border-radius:3px}}
p{{color:#52514e;max-width:70ch}}</style></head><body><h2>{html.escape(title)}</h2><p>{html.escape(note)}</p>
{season_html}<div class="grid">{''.join(cards)}</div><p>Threshold 0.5. REVIEW = P(ice) within {REVIEW_MARGIN:.3f} of 0.5: on development
data the 8% most doubtful photos held 44% of the model's errors (set for v2; a guide only for v1 and v3). Images: USGS
NIMS webcams, public domain.</p></body></html>"""
    (TRY / "index.html").write_text(page, encoding="utf-8")
    return TRY / "index.html"


def run_season(cam, frames, p):
    """Daily ice state for the camera (v1_uncertainty.season); prints it, saves tryit/season.csv, returns HTML."""
    import v1_uncertainty as vu
    cams = pd.read_csv(ROOT / "data" / "interim" / "cameras_cold.csv")
    tz = cams.set_index("camId").tz.get(cam, "America/Chicago")
    times = [pd.to_datetime(n.split("___")[-1].rsplit(".", 1)[0], format="%Y-%m-%dT%H-%M-%SZ", utc=True)
             for n, _ in frames]
    tab, ev = vu.season(times, p, tz)
    if len(tab) and tab.ice.iloc[0] == 1 and ev["ice_on"] == tab.day.iloc[0]:
        ev["ice_on"] = f"before {ev['ice_on']} (already ice on the first day)"
    if len(tab) and tab.ice.iloc[-1] == 1 and ev["ice_off"] is None and ev["ice_on"] is not None:
        ev["ice_off"] = f"after {tab.day.iloc[-1]} (still ice on the last day)"
    TRY.mkdir(exist_ok=True)
    tab.to_csv(TRY / "season.csv", index=False)
    print(f"season: ice-on {ev['ice_on']}, ice-off {ev['ice_off']}, ice days {ev['ice_days']}, "
          f"ice runs {ev['ice_runs']} -> {TRY / 'season.csv'}")
    strip = "".join(f'<span title="{d} P(ice) {q:.2f}" style="display:inline-block;width:6px;height:22px;'
                    f'background:{"#2a78d6" if s else "#1baf7a"};opacity:{0.35 if n == 0 else 1}"></span>'
                    for d, q, s, n in zip(tab.day, tab.p_hmm, tab.ice, tab.n_photos))
    return (f'<h3>Daily ice state (sticky HMM, model v1)</h3><div>{strip}</div><p>Blue = ice, green = open, faded = no '
            f'photo that day. Ice-on {ev["ice_on"]}, ice-off {ev["ice_off"]} (runs of 7+ days). Dates were about 11 '
            f'days from USGS records on average, no better than a plain threshold; the day-by-day state is as accurate as '
            f'a plain threshold but switches far less (depth rounds D and G).</p>')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", nargs="+", help="photo files or folders")
    ap.add_argument("--crop-top", type=int, default=0, help="pixels to cut from the top of your own photos")
    ap.add_argument("--camera", help="USGS NIMS camera id (see --list-cameras)")
    ap.add_argument("--date", help="first day, YYYY-MM-DD (UTC)")
    ap.add_argument("--days", type=int, default=1)
    ap.add_argument("--per-day", type=int, default=3, help="photos per day (spread over daylight hours)")
    ap.add_argument("--latest", action="store_true", help="the camera's newest photos")
    ap.add_argument("--list-cameras", nargs="?", const="", metavar="STATE")
    ap.add_argument("--rebuild-model", action="store_true")
    ap.add_argument("--model", choices=["v1", "v2", "v3"], default="v3",
                    help="v3 = DINOv2-B CLS+mean trained on all 1,815 labelled photos (default, best for use); "
                         "v1 = frozen DINOv2-S model (the one scored in the results); v2 = v3's recipe on dev only")
    ap.add_argument("--season", action="store_true",
                    help="v1 only: daily ice state (sticky HMM) and ice-on/off dates over --days from --date")
    ap.add_argument("--no-open", action="store_true", help="don't open the page in a browser")
    a = ap.parse_args()

    if a.list_cameras is not None:
        c = pd.read_csv(ROOT / "data" / "interim" / "cameras_cold.csv")
        c = c[c.stateAbrv == a.list_cameras.upper()] if a.list_cameras else c
        s = pd.read_csv(ROOT / "results" / "splits.csv").drop_duplicates("camera").set_index("camera").split
        c["in_project"] = c.camId.map(s).fillna("not used")
        print(c[["camId", "stateAbrv", "newestImageDT", "in_project"]].sort_values("camId").to_string(index=False))
        return 0
    if a.season:
        if not (a.camera and a.date) or a.days < 14:
            sys.exit("--season needs --camera, --date and --days 14 or more.")
        if a.model != "v1":
            print("--season uses model v1 (the only model it was tested with).")
            a.model = "v1"
    if a.rebuild_model:
        {"v1": build_model, "v2": build_model_v2, "v3": lambda: __import__("build_v3").save_model_only()}[a.model]()
    if a.camera:
        if not (a.date or a.latest):
            sys.exit("Give --date YYYY-MM-DD or --latest with --camera.")
        frames = camera_frames(a.camera, a.date, a.days, a.per_day, a.latest)
        title, note = f"{a.camera}", f"This camera is {seen_status(a.camera, a.model)}. Times in file names are UTC."
    elif a.image:
        frames = local_frames(a.image, a.crop_top)
        title, note = "Your photos", "Not cropped" if not a.crop_top else f"Top {a.crop_top} px cropped."
    else:
        ap.print_help()
        return 1
    if not frames:
        sys.exit("No images found.")
    m = load_model(a.model)
    X = embed([im for _, im in frames], a.model)
    p = m["clf"].predict_proba(m["features"].transform(X))[:, 1]
    extras = [None] * len(p)
    if a.model == "v1":
        import v1_uncertainty as vu
        pk = vu.load()
        extras = [(f" · calibrated {float(vu.calibrate(q, pk)):.2f} · 95% set: {vu.answer_set(q, pk)}", vu.review(q, pk))
                  for q in p]
    for (name, _), pi_, ex in zip(frames, p, extras):
        rv = ex[1] if ex else abs(pi_ - 0.5) <= REVIEW_MARGIN
        print(f"{pi_:5.2f}  {'ICE ' if pi_ >= 0.5 else 'open'}  {'REVIEW' if rv else '      '}  {name}{ex[0] if ex else ''}")
    season_html = ""
    if a.season:
        season_html = run_season(a.camera, frames, p)
    note += {"v1": " Model v1: frozen DINOv2-small probe (the one scored in the results).",
             "v2": " Model v2: DINOv2-base [CLS + mean patch] probe on dev data (better on dev; no measurable "
                   "difference on held-out data).",
             "v3": " Model v3: DINOv2-base [CLS + mean patch] trained on all 1,815 labelled photos (river-grouped "
                   "cross-validation estimate 0.93; no untouched test data is left for it)."}[a.model]
    page = write_page([(n, im, float(q), ex) for (n, im), q, ex in zip(frames, p, extras)], title, note, season_html)
    print(f"-> {page}")
    if not a.no_open:
        webbrowser.open(page.as_uri())
    return 0


if __name__ == "__main__":
    sys.exit(main())
