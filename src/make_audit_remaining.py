# AI-assisted (Claude), 2026-12-02, see ai_log.md
"""Split the 311-photo noise audit at Connor's request (2026-12-02): photos Claude labelled with full certainty
(blind: photos only, no labels, scores or earlier verdicts) go to checks/noise_audit_claude.csv; Connor's page keeps
the rest plus a random blind check set of Claude's certain photos, so Claude's certainty can be measured against him.
Same browser storage key as the original page, so answers already given are kept and exported.
  python make_audit_remaining.py LABELS.csv [LABELS.csv ...]   (tile,label,certain,note)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
N_CHECK = 30


def main(paths):
    k = pd.read_csv(ROOT / "checks" / "noise_audit_key.csv")
    lab = pd.concat([pd.read_csv(p) for p in paths]).drop_duplicates("tile")
    lab["certain"] = lab.certain.astype(str).str.strip().str.lower().isin(["yes", "true", "1"])
    lab["label"] = lab.label.astype(str).str.strip().str.upper()
    missing = sorted(set(k.tile) - set(lab.tile))
    if missing:
        sys.exit(f"labels missing for tiles {missing[:10]}")
    sure = lab[lab.certain & lab.label.isin(list("IOPU"))]
    out = ROOT / "checks" / "noise_audit_claude.csv"
    sure.assign(verdict=sure.label, checked_by="Claude (certain, blind)")[["tile", "verdict", "checked_by"]] \
        .sort_values("tile").to_csv(out, index=False)
    check = set(sure.tile.sample(min(N_CHECK, len(sure)), random_state=20261202))
    keep = k[~k.tile.isin(sure.tile) | k.tile.isin(check)]
    pd.DataFrame({"tile": sorted(check)}).to_csv(ROOT / "checks" / "noise_audit_checkset.csv", index=False)

    def src(key):
        for base in ("data/processed/images_crop100", "data/external_2022_23/crops"):
            if (ROOT / base / key).exists():
                return "../" + base + "/" + key
        return ""
    cards = "\n".join(
        f'<figure data-t="{r.tile}"><img loading="lazy" src="{src(r.image_key)}"><figcaption>#{r.tile} '
        + "".join(f'<label><input type="radio" name="t{r.tile}" value="{v}">{v}</label>' for v in "IOPU")
        + "</figcaption></figure>" for r in keep.itertuples())
    html = f"""<!doctype html><meta charset="utf-8"><title>Noise audit, {len(keep)} photos left</title>
<style>body{{font:14px system-ui;margin:16px;background:#111;color:#eee}}main{{display:grid;grid-template-columns:repeat(auto-fill,minmax(360px,1fr));gap:12px}}
figure{{margin:0;background:#1c1c1c;padding:6px;border-radius:8px}}figure.done{{opacity:.45}}img{{width:100%;display:block;border-radius:4px}}label{{margin-right:10px}}
button{{position:sticky;top:8px;padding:8px 14px;font-size:15px}}</style>
<h1>Noise audit: {len(keep)} photos left for you</h1>
<p>Judge only what you can see on the river surface: <b>I</b> = ice covers the channel, <b>O</b> = open water,
<b>P</b> = partial or shore ice, <b>U</b> = can't tell. Answers you already gave are kept (faded = done).
When finished, press Save and put <code>noise_audit_connor.csv</code> in the DO_THIS folder.</p>
<button onclick="save()">Save answers (<span id=n>0</span> answered)</button><main>{cards}</main>
<script>
const K='noise_audit_v1',st=JSON.parse(localStorage.getItem(K)||'{{}}');
function mark(){{document.querySelectorAll('figure').forEach(f=>f.classList.toggle('done',st[f.dataset.t]!==undefined))}}
document.querySelectorAll('input').forEach(i=>{{const t=i.name.slice(1);if(st[t]===i.value)i.checked=true;
 i.onchange=()=>{{st[t]=i.value;localStorage.setItem(K,JSON.stringify(st));cnt();mark()}}}});
function cnt(){{document.getElementById('n').textContent=Object.keys(st).length}}cnt();mark();
function save(){{const rows=['tile,verdict,checked_by',...Object.entries(st).map(([t,v])=>t+','+v+',Connor')].join('\\n');
 const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([rows],{{type:'text/csv'}}));a.download='noise_audit_connor.csv';a.click()}}
</script>"""
    (ROOT / "DO_THIS" / "1 - label photos.html").write_text(html, encoding="utf-8")
    print(f"Claude certain: {len(sure)} of {len(k)} ({sure.label.value_counts().to_dict()}); "
          f"page for Connor: {len(keep)} photos ({len(keep) - len(check)} uncertain + {len(check)} blind check)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
