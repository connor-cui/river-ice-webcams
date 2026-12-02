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

    build_page(keep)
    print(f"Claude certain: {len(sure)} of {len(k)} ({sure.label.value_counts().to_dict()}); "
          f"page for Connor: {len(keep)} photos ({len(keep) - len(check)} uncertain + {len(check)} blind check)")
    return 0


def build_page(keep):
    import json
    pre = {}
    for f in sorted((ROOT / "DO_THIS").glob("noise_audit_connor*.csv")):     # answers Connor already saved
        for r in pd.read_csv(f).itertuples():
            pre[str(r.tile)] = r.verdict
    pre = json.dumps(pre)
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
const PRE={pre};for(const t in PRE)if(!(t in st))st[t]=PRE[t];localStorage.setItem(K,JSON.stringify(st));
function mark(){{document.querySelectorAll('figure').forEach(f=>f.classList.toggle('done',st[f.dataset.t]!==undefined))}}
document.querySelectorAll('input').forEach(i=>{{const t=i.name.slice(1);if(st[t]===i.value)i.checked=true;
 i.onchange=()=>{{st[t]=i.value;localStorage.setItem(K,JSON.stringify(st));cnt();mark()}}}});
function cnt(){{document.getElementById('n').textContent=Object.keys(st).length}}cnt();mark();
function save(){{const rows=['tile,verdict,checked_by',...Object.entries(st).map(([t,v])=>t+','+v+',Connor')].join('\\n');
 const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([rows],{{type:'text/csv'}}));a.download='noise_audit_connor.csv';a.click()}}
</script>"""
    (ROOT / "DO_THIS" / "1 - label photos.html").write_text(html, encoding="utf-8")


def tier85(paths, n_check=20):
    """Second pass (2026-12-02, Connor: '85 percent sure is good enough'): photos left after the certain pass,
    labelled blind with a confidence; >= 85 go to checks/noise_audit_claude_85.csv, with a blind check set of n_check."""
    k = pd.read_csv(ROOT / "checks" / "noise_audit_key.csv")
    sure = set(pd.read_csv(ROOT / "checks" / "noise_audit_claude.csv").tile)
    chk1 = set(pd.read_csv(ROOT / "checks" / "noise_audit_checkset.csv").tile)
    lab = pd.concat([pd.read_csv(p) for p in paths]).drop_duplicates("tile")
    lab["label"] = lab.label.astype(str).str.strip().str.upper()
    lab = lab.merge(k[["tile", "verdict"]], on="tile", how="left")
    ok = (lab.confidence >= 85) & lab.label.isin(list("IOPU"))
    clash = ok & lab.verdict.notna() & (lab.label != lab.verdict)      # disagrees with Claude's earlier verdict
    t2 = lab[ok & ~clash]
    t2.assign(verdict=t2.label, checked_by="Claude (>=85%, blind)")[["tile", "verdict", "confidence", "checked_by"]]         .sort_values("tile").to_csv(ROOT / "checks" / "noise_audit_claude_85.csv", index=False)
    lab.drop(columns="verdict").to_csv(ROOT / "checks" / "noise_audit_claude_85_all.csv", index=False)
    n_check = min(n_check, int(np.ceil(0.25 * len(t2))))        # about a quarter, at most n_check
    chk2 = set(t2.tile.sample(n_check, random_state=202612022))
    pd.DataFrame({"tile": sorted(chk2)}).to_csv(ROOT / "checks" / "noise_audit_checkset_85.csv", index=False)
    done = sure | set(t2.tile)
    keep = k[~k.tile.isin(done) | k.tile.isin(chk1 | chk2)]
    build_page(keep)
    print(f"pass 2: {len(lab)} photos, {int(ok.sum())} at >= 85%, {int(clash.sum())} dropped for clashing with the earlier "
          f"verdict -> {len(t2)} kept ({t2.label.value_counts().to_dict()}). Page for Connor: {len(keep)} photos "
          f"({len(keep) - len(chk1) - len(chk2)} left + {len(chk1)} + {len(chk2)} blind checks)")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--tier85"]:
        tier85(sys.argv[2:])
    else:
        sys.exit(main(sys.argv[1:]))
