# AI-assisted (Claude), 2026-12-08, see ai_log.md
"""Comparison with RIce-Net (Ayyad et al. 2025), docs/methods_plan.md amendment 5 (frozen before the files were opened).

R1  RIce-Net's released classifier (ResNet-50, 2 classes: index 1 = "Ice Presence") on our labelled photos. Their
    preprocessing (utils/Dataset.py, utils/config.py): mask to a hand-drawn river outline, crop, resize to 1152x640
    (cubic), RGB, ImageNet normalisation. Our cameras have no outlines, so photos are used unmasked (disclosed
    handicap); our photos are already cropped of the overlay bar.
R3  Our frozen v1 (DINOv2-S CLS + logistic regression, trained on dev) on RIce-Net's 1,942 labelled photos (one camera,
    WI_Milwaukee_River_near_Cedarburg, 2023-01 to 2024-02; labels ice_affected / ice_free). Seven of our dev photos come
    from that camera, so v1 is also refit without them ("camera held out").
Files: data/rice_net/ (git-ignored). The weight pickle was checked first (only torch / torchvision / collections /
builtins globals) and is loaded with weights_only=True plus an explicit allow-list.
  python rice_net_compare.py r1 | r3   -> results/rice_net_r1.csv, results/rice_net_r3.csv, results/rice_net_summary.txt
"""
import io
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import methods_eval as me  # noqa: E402

ROOT = me.ROOT
RN = ROOT / "data" / "rice_net"
MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])


def load_rice():
    import collections
    import torch
    import torchvision
    from torch import nn
    from torch.serialization import add_safe_globals
    from torchvision.models.resnet import Bottleneck, ResNet
    add_safe_globals([set, collections.OrderedDict, ResNet, Bottleneck, nn.Conv2d, nn.BatchNorm2d, nn.ReLU, nn.MaxPool2d,
                      nn.Sequential, nn.AdaptiveAvgPool2d, nn.Linear, torch._utils._rebuild_parameter,
                      torch._utils._rebuild_tensor_v2, torch.FloatStorage, torch.LongStorage])
    obj = torch.load(RN / "classification_model.pth", map_location="cpu", weights_only=True)
    m = torchvision.models.resnet50()
    m.fc = nn.Linear(m.fc.in_features, 2)
    m.load_state_dict(obj.state_dict())
    return m.eval()


def rice_input(bgr):
    im = cv2.resize(bgr, (1152, 640), interpolation=cv2.INTER_CUBIC)
    im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB) / 255.0
    return ((im - MEAN) / STD).transpose(2, 0, 1).astype("float32")


def our_photo_path(key):
    for base in ("data/processed/images_crop100", "data/external_2022_23/crops"):
        if (ROOT / base / key).exists():
            return ROOT / base / key
    raise FileNotFoundError(key)


def r1():
    import torch
    torch.set_num_threads(8)
    m = load_rice()
    dev, ho = me.table()
    rows = pd.concat([dev.assign(part="dev"), ho[ho.set == "locked test"].assign(part="locked test")], ignore_index=True)
    p = np.zeros(len(rows))
    with torch.no_grad():
        for i in range(0, len(rows), 8):
            b = rows.image_key.iloc[i:i + 8]
            x = torch.from_numpy(np.stack([rice_input(cv2.imdecode(np.fromfile(str(our_photo_path(k)), np.uint8),
                                                                  cv2.IMREAD_COLOR)) for k in b]))
            p[i:i + len(b)] = torch.softmax(m(x), 1)[:, 1].numpy()
            if i % 400 == 0:
                print(f"  {i}/{len(rows)}", flush=True)
    rows["p_rice"] = p
    rows[["image_key", "part", "group", "y", "p_v1", "p_rice"]].to_csv(me.RES / "rice_net_r1.csv", index=False)
    out = []
    for part, g in rows.groupby("part"):
        mr, mv = me.metrics(g.y, g.p_rice), me.metrics(g.y, g.p_v1)
        lo, hi = me.paired_boot(g.reset_index(drop=True), g.p_rice.to_numpy(), g.p_v1.to_numpy(), "ba")
        out.append(f"R1 {part} (n {len(g)}): RIce-Net BA {mr['ba']:.3f} AUROC {mr['auroc']:.3f} precision "
                   f"{mr['precision']:.3f} recall {mr['recall']:.3f} | v1 BA {mv['ba']:.3f} AUROC {mv['auroc']:.3f} | "
                   f"RIce-Net - v1 BA {mr['ba'] - mv['ba']:+.3f} [{lo:+.3f}, {hi:+.3f}]; RIce-Net calls ice on "
                   f"{(g.p_rice >= .5).mean():.0%} (true {g.y.mean():.0%})")
    return out


def r3():
    import torch
    import lr_cv
    import methods_base as mb
    import phase2_models as pm
    import qc_images as qc
    from PIL import Image
    torch.set_num_threads(8)
    z = zipfile.ZipFile(RN / "Classification.zip")
    lab = pd.read_csv(io.BytesIO(z.read("classes.csv")), header=None, names=["file", "label"])
    lab["label"] = lab.label.str.strip()
    lab["y"] = (lab.label == "ice_affected").astype(int)
    files = {n.split("/")[-1]: n for n in z.namelist() if n.endswith(".jpg")}
    lab = lab[lab.file.isin(files)].reset_index(drop=True)
    dev, _ = me.table()
    ctx = me.Ctx(unlabelled=False)
    cam = "WI_Milwaukee_River_near_Cedarburg"
    full = mb.V1().fit(dev, ctx)
    held = mb.V1().fit(dev[dev.camera != cam].reset_index(drop=True), ctx)
    bb = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14").eval()
    key = f"720/{cam}/x.jpg"
    top, bottom = qc.crop_px_for(key), qc.bottom_px_for(key)
    emb = []
    with torch.no_grad():
        for i in range(0, len(lab), 16):
            ims = []
            for f in lab.file.iloc[i:i + 16]:
                im = Image.open(io.BytesIO(z.read(files[f]))).convert("RGB")
                ims.append(pm.EVAL_TF(im.crop((0, top, im.width, im.height - bottom))))
            emb.append(bb(torch.stack(ims)).numpy())
            if i % 320 == 0:
                print(f"  {i}/{len(lab)}", flush=True)
    E = np.concatenate(emb)
    lab["p_v1"] = full.clf.predict_proba(full.f.transform(E))[:, 1]
    lab["p_v1_camheld"] = held.clf.predict_proba(held.f.transform(E))[:, 1]
    lab["month"] = pd.to_datetime(lab.file.str.split("___").str[1].str[:10]).dt.month
    lab.to_csv(me.RES / "rice_net_r3.csv", index=False)
    out = []
    for col, nm in (("p_v1", "v1 (dev incl. 7 photos of this camera)"), ("p_v1_camheld", "v1 (this camera held out)")):
        mm = me.metrics(lab.y, lab[col])
        out.append(f"R3 {nm} on RIce-Net's {len(lab)} photos (their labels, {lab.y.mean():.0%} ice_affected): BA "
                   f"{mm['ba']:.3f} AUROC {mm['auroc']:.3f} precision {mm['precision']:.3f} recall {mm['recall']:.3f} "
                   f"specificity {mm['specificity']:.3f}")
    return out


if __name__ == "__main__":
    lines = {"r1": r1, "r3": r3}[sys.argv[1]]()
    print("\n".join(lines))
    with open(me.RES / "rice_net_summary.txt", "a", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
