# AI-assisted (Claude), 2026-12-08, see ai_log.md
"""Freeze the two 2026-27 candidates (docs/winter_2026_27_protocol.md amendment 5) before any 2026-27 data exists.
Both are trained on all 1,350 development photos with the settings in docs/methods_plan.md, then saved with SHA-256
hashes written to results/frozen_candidates.txt. Nothing is retrained after this commit.

  M4-a calibrated  anchored attention network on frozen DINOv2-S patch tokens + each camera-winter's October anchor;
                   inner-fold class-balanced Platt calibration; v1 fallback for photos without an anchor
                   -> models/cand_m4a_calibrated.pt (plain tensors and numbers) + models/cand_m4a_fallback_v1.joblib
  M2-f             3-state temporal witness model; the scored model is its image head
                   -> models/cand_m2f_head.joblib
  python freeze_candidates.py
"""
import hashlib
import sys
from pathlib import Path

import joblib
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import method_acan as ma  # noqa: E402
import method_twm as mt  # noqa: E402
import methods_eval as me  # noqa: E402

MODELS = me.ROOT / "models"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    dev, _ = me.table()
    ctx = me.Ctx()
    ma.load_patches(ctx, True)
    ctx._twm_seq = mt.seq_data(ctx)
    out = []

    m4 = ma.ACAN("a", calibrate=True).fit(dev, ctx)
    p4 = MODELS / "cand_m4a_calibrated.pt"
    torch.save({"nets": [n.state_dict() for n in m4.nets], "mu": m4.mu, "sd": m4.sd,
                "platt_coef": float(m4.platt.coef_[0][0]), "platt_intercept": float(m4.platt.intercept_[0]),
                "settings": {"hid": ma.HID, "epochs": ma.EPOCHS, "seeds": ma.SEEDS, "lr": ma.LR, "wd": ma.WD,
                             "batch": ma.BATCH, "min_anchor_frames": ma.MIN_FRAMES, "input": "2x2-pooled DINOv2-S "
                             "patch tokens (128 x 384), features [x, x - a, x * a]"},
                "trained_on": f"{len(dev)} development photos"}, p4)
    pf = MODELS / "cand_m4a_fallback_v1.joblib"
    joblib.dump({"features": m4.fb.f, "clf": m4.fb.clf, "C": m4.fb.C}, pf)
    out += [f"M4-a calibrated: {p4.name} sha256 {sha(p4)}", f"  fallback v1: {pf.name} sha256 {sha(pf)}"]

    m2 = mt.TWM("f").fit(dev, ctx)
    p2 = MODELS / "cand_m2f_head.joblib"
    joblib.dump({"features": m2.f, "head": m2.head, "C": m2.C,
                 "learned_flip_rates": {k: v.tolist() for k, v in m2.flip.items()},
                 "n_unlabelled_frames_used": m2.n_unlab, "trained_on": f"{len(dev)} development photos"}, p2)
    out += [f"M2-f image head: {p2.name} sha256 {sha(p2)}",
            f"  learned crew-note flip rates (open->says ice, ice->says open): {np.round(m2.flip['crew'], 4).tolist()}"]

    # sanity: the frozen models reproduce their own predictions on dev photos
    z4 = m4.predict(dev.head(20), ctx)
    z2 = m2.predict(dev.head(20), ctx)
    out.append(f"sanity: first 20 dev photos, M4-a mean P {z4.mean():.3f}, M2-f mean P {z2.mean():.3f}")
    txt = "\n".join(out) + "\n"
    (me.RES / "frozen_candidates.txt").write_text(txt, encoding="utf-8")
    print(txt)
    return 0


if __name__ == "__main__":
    sys.exit(main())
