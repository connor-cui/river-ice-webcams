# AI-assisted (Claude), 2026-12-02, see ai_log.md
"""M5, Witness-cleaned attention network (docs/methods_plan.md amendment 2).
Per training fold: fit the 3-state temporal witness model (M2, TWM-f) -> cleaned P(visible ice) for each labelled
training photo -> train the attention network on frozen ViT patches (M4-b) on those soft targets.
  python method_combo.py dev -> results/methods_combo_dev.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import method_acan as ma  # noqa: E402
import method_twm as mt  # noqa: E402
import methods_base as mb  # noqa: E402
import methods_eval as me  # noqa: E402


class WCAN:
    def fit(self, tr, ctx):
        self.tw = mt.TWM("f").fit(tr, ctx)
        self.net = ma.ACAN("b").fit(tr, ctx, targets=self.tw.soft_targets)
        return self

    def predict(self, rows, ctx):
        return self.net.predict(rows, ctx)


def dev_run():
    dev, _ = me.table()
    ctx = me.Ctx()
    ctx._twm_seq = mt.seq_data(ctx)
    ma.load_patches(ctx, anchors=False)
    rows = []
    base_row, base = me.dev_report("v1", mb.V1, dev, ctx)
    rows.append(base_row)
    r, ps = me.dev_report("M5 witness-cleaned attention network", WCAN, dev, ctx, base=base)
    rows.append(r)
    print(f"M5 BA {r['ba']:.4f} dBA {r['d_ba']:+.4f} (min {r['d_ba_min']:+.4f}) [{r['d_ba_lo']:+.4f}, {r['d_ba_hi']:+.4f}] "
          f"AUROC {r['auroc']:.4f} [{r['d_auroc_lo']:+.4f}, {r['d_auroc_hi']:+.4f}] precision {r['precision']:.3f} "
          f"MCC {r['mcc']:.3f} Brier {r['brier']:.4f} ECE {r['ece']:.3f}", flush=True)
    np.save(me.U / "combo_oof.npy", np.stack([ps[k] for k in ps]))
    pd.DataFrame(rows).to_csv(me.RES / "methods_combo_dev.csv", index=False)


if __name__ == "__main__":
    {"dev": dev_run}[sys.argv[1]]()
