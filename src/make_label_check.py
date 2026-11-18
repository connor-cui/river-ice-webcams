# AI-assisted (Claude), 2026-11-18, see ai_log.md
"""A blind label-check page for Connor: is the photo ice cover or open water?

80 photos, shuffled: all 40 photos where Claude's blind visual check DISAGREED with the USGS label, plus 40 where it
agreed (20 ice, 20 open). The page shows only the photo; no label, no model, no AI verdict. Connor clicks
I (ice cover) / O (open water) / P (partial or shore ice) / U (cannot tell) and downloads his answers as a CSV.

  python make_label_check.py      -> checks/label_check.html (open it in a browser; works offline)
                                     checks/label_check_key.csv (the answer key: do NOT open before finishing)
  python compare_label_check.py checks/label_check_connor.csv   (after the check)
"""
import base64
import io
import json
import sys
from pathlib import Path

import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "checks"
DIRS = [ROOT / "data" / "processed" / "images_crop100", ROOT / "data" / "external_2022_23" / "crops",
        ROOT / "data" / "recovered" / "crops"]
SEED = 20261118


def labels():
    s = pd.read_csv(ROOT / "results" / "splits.csv")[["image_key", "label"]]
    e = pd.read_csv(ROOT / "data" / "external_2022_23" / "table.csv")[["image_key", "label"]]
    r = pd.read_csv(ROOT / "data" / "recovered" / "table.csv")[["image_key", "label"]]
    return pd.concat([s, e, r]).drop_duplicates("image_key")


def main():
    if (OUT / "label_check_key.csv").exists() and "--force" not in sys.argv:
        sys.exit("checks/label_check_key.csv exists: rebuilding could re-number the photos and mismatch answers "
                 "already given. Use --force only if no answers were collected yet.")
    v = pd.read_csv(ROOT / "results" / "photo_verdicts.csv").drop_duplicates("image_key")
    d = v.merge(labels(), on="image_key")
    dis = d[((d.label == "ice") & (d.verdict == "O")) | ((d.label == "open") & (d.verdict == "I"))]
    agr = d[((d.label == "ice") & (d.verdict == "I")) | ((d.label == "open") & (d.verdict == "O"))]
    pick = pd.concat([dis.assign(group="disputed"),
                      agr[agr.label == "ice"].sample(20, random_state=SEED).assign(group="agreed"),
                      agr[agr.label == "open"].sample(20, random_state=SEED).assign(group="agreed")])
    pick = pick.sample(frac=1, random_state=SEED).reset_index(drop=True)
    pick["photo"] = range(1, len(pick) + 1)
    OUT.mkdir(exist_ok=True)
    items = []
    for r in pick.itertuples():
        src = next(dd / r.image_key for dd in DIRS if (dd / r.image_key).exists())
        im = Image.open(src).convert("RGB")
        im.thumbnail((900, 900))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=82)
        items.append({"n": int(r.photo), "src": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()})
    page = PAGE.replace("__ITEMS__", json.dumps(items))
    (OUT / "label_check.html").write_text(page, encoding="utf-8")
    pick[["photo", "image_key", "label", "verdict", "group"]].rename(columns={"verdict": "ai_verdict"}).to_csv(
        OUT / "label_check_key.csv", index=False)
    print(f"{len(pick)} photos -> {OUT / 'label_check.html'} ({(OUT / 'label_check.html').stat().st_size // 1_000_000} MB)")
    return 0


PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>River ice label check</title><style>
:root{--bg:#fcfcfb;--ink:#0b0b0b;--ink2:#52514e;--line:#e4e3df;--ice:#2a78d6;--open:#1baf7a;--part:#eda100;--unk:#8a8986}
@media (prefers-color-scheme: dark){:root{--bg:#1a1a19;--ink:#f0efec;--ink2:#c3c2b7;--line:#3a3a38}}
body{margin:0;background:var(--bg);color:var(--ink);font-family:system-ui,sans-serif}
main{max-width:980px;margin:0 auto;padding:16px}
h1{font-size:1.25rem;margin:0 0 4px} p{color:var(--ink2);margin:4px 0 12px;max-width:75ch}
img{width:100%;border-radius:8px;border:1px solid var(--line);display:block;background:#000}
.bar{display:flex;gap:8px;flex-wrap:wrap;margin:12px 0}
button{font:inherit;padding:10px 16px;border-radius:8px;border:1px solid var(--line);background:transparent;color:var(--ink);cursor:pointer}
button.v{min-width:130px;font-weight:600} button.sel{color:#fff;border-color:transparent}
#I.sel{background:var(--ice)} #O.sel{background:var(--open)} #P.sel{background:var(--part)} #U.sel{background:var(--unk)}
.meta{display:flex;justify-content:space-between;color:var(--ink2);font-size:.9rem}
input{font:inherit;padding:8px;border-radius:8px;border:1px solid var(--line);background:transparent;color:var(--ink)}
</style></head><body><main>
<h1>Ice or open water? (blind label check)</h1>
<p>Judge only the photo. <b>I</b> = ice cover over most of the visible river; <b>O</b> = open water;
<b>P</b> = partial or shore ice; <b>U</b> = can't tell (river hidden, fog, dark, lens problem). Keys: i, o, p, u;
arrows to move. Your answers are kept in this browser while you work; press <b>Download my answers</b> at the end and
save the file as <code>checks/label_check_connor.csv</code>.</p>
<div class="meta"><span id="pos"></span><span id="done"></span></div>
<img id="photo" alt="river webcam photo">
<div class="bar">
<button class="v" id="I">I · ice cover</button><button class="v" id="O">O · open water</button>
<button class="v" id="P">P · partial</button><button class="v" id="U">U · can't tell</button></div>
<div class="bar"><button id="prev">&larr; Previous</button><button id="next">Next &rarr;</button>
<input id="who" placeholder="your name" size="14"><button id="dl">Download my answers</button></div>
<p style="font-size:.85rem">Photos: USGS NIMS webcams, public domain. 80 photos.</p>
</main><script>
const items = __ITEMS__;
let ans = {}; let i = 0;
try { ans = JSON.parse(localStorage.getItem("labelcheck") || "{}"); } catch (e) { ans = {}; }
function save(){ try { localStorage.setItem("labelcheck", JSON.stringify(ans)); } catch (e) {} }
function show(){
  const it = items[i]; document.getElementById("photo").src = it.src;
  document.getElementById("pos").textContent = "Photo " + it.n + " of " + items.length;
  document.getElementById("done").textContent = Object.keys(ans).length + " answered";
  for (const k of ["I","O","P","U"]) document.getElementById(k).classList.toggle("sel", ans[it.n] === k);
}
function pick(k){ ans[items[i].n] = k; save(); if (i < items.length - 1) i++; show(); }
for (const k of ["I","O","P","U"]) document.getElementById(k).onclick = () => pick(k);
document.getElementById("prev").onclick = () => { if (i > 0) i--; show(); };
document.getElementById("next").onclick = () => { if (i < items.length - 1) i++; show(); };
document.addEventListener("keydown", e => {
  const k = e.key.toUpperCase();
  if (["I","O","P","U"].includes(k) && document.activeElement.id !== "who") pick(k);
  if (e.key === "ArrowRight") document.getElementById("next").click();
  if (e.key === "ArrowLeft") document.getElementById("prev").click();
});
document.getElementById("dl").onclick = () => {
  const who = document.getElementById("who").value || "connor";
  let csv = "photo,verdict,checked_by\\n";
  for (const it of items) csv += it.n + "," + (ans[it.n] || "") + "," + who + "\\n";
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([csv], {type: "text/csv"})); a.download = "label_check_connor.csv"; a.click();
};
show();
</script></body></html>"""

if __name__ == "__main__":
    sys.exit(main())
