# AI-assisted (Claude), 2026-11-17, see ai_log.md
"""Colab (T4): embeddings for the improvement experiments. No labels are in the package; this only writes features.

Upload data/processed/improve_pkg.zip (image keys + crop rules + code) to /content, then:
    exec(open('/content/improve_embed_run.py').read()); run_all()
Writes /content/improve_out/emb_<name>.npz (keys, emb) for every image in keys.csv (dev + test + 2022-23 originals and
their extra crew-free frames), then zips them to /content/improve_embeddings.zip (one download).

Feature variants per backbone (all at the project's 224x448 input unless the name says otherwise):
  cls        CLS token (what the current model uses)
  clsmean    [CLS, mean of patch tokens]  (DINOv2 paper's linear-eval recipe)
  *_flip     average of the image and its left-right mirror (test-time augmentation)
  *_hr       448x896 input (position embeddings interpolated by DINOv2 itself)
"""
import hashlib, io, json, os, sys, time, zipfile
import numpy as np, pandas as pd, torch

PKG = '/content/improve_pkg'
zipfile.ZipFile('/content/improve_pkg.zip').extractall(PKG)
sys.path.insert(0, PKG)
import phase2_models as pm  # noqa: E402
from torchvision import transforms  # noqa: E402
from PIL import Image  # noqa: E402

DEV = 'cuda'
OUT = '/content/improve_out'
os.makedirs(OUT, exist_ok=True)
IMG = '/content/improve_imgs'
keys = pd.read_csv(f'{PKG}/keys.csv')
crop_cfg = json.load(open(f'{PKG}/crop_config.json'))
print(len(keys), 'images; fetching from the USGS bucket ...', flush=True)
pm.fetch_images(keys, IMG, crop_cfg, pause=0.0)
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
CLIP_MEAN, CLIP_STD = [0.4815, 0.4578, 0.4082], [0.2686, 0.2613, 0.2758]


def tf(h, w, mean=MEAN, std=STD):
    return transforms.Compose([transforms.Resize((h, w)), transforms.ToTensor(), transforms.Normalize(mean, std)])


class Ds(torch.utils.data.Dataset):
    def __init__(self, t): self.t = t
    def __len__(self): return len(keys)
    def __getitem__(self, i): return self.t(Image.open(f'{IMG}/{keys.image_key[i]}').convert('RGB'))


@torch.no_grad()
def run_dinov2(hub_name, h=224, w=448, bs=32):
    m = torch.hub.load('facebookresearch/dinov2', hub_name).to(DEV).eval()          # fp32, like the laptop
    feats = {'cls': [], 'clsmean': [], 'cls_flip': [], 'clsmean_flip': []}
    for x in torch.utils.data.DataLoader(Ds(tf(h, w)), batch_size=bs, num_workers=2):
        x = x.to(DEV)
        outs = []
        for xx in (x, torch.flip(x, dims=[3])):
            o = m.forward_features(xx)
            cls, pt = o['x_norm_clstoken'].float(), o['x_norm_patchtokens'].float().mean(1)
            outs.append((cls, torch.cat([cls, pt], 1)))
        feats['cls'].append(outs[0][0].cpu()); feats['clsmean'].append(outs[0][1].cpu())
        feats['cls_flip'].append(((outs[0][0] + outs[1][0]) / 2).cpu())
        feats['clsmean_flip'].append(((outs[0][1] + outs[1][1]) / 2).cpu())
    tag = hub_name.replace('dinov2_', '') + ('' if (h, w) == (224, 448) else '_hr')
    for k, v in feats.items():
        np.savez(f'{OUT}/emb_{tag}_{k}.npz', keys=keys.image_key.values, emb=torch.cat(v).numpy().astype(np.float16))
    del m; torch.cuda.empty_cache()
    print('done', tag, flush=True)


@torch.no_grad()
def run_hf_vision(model_id, tag, bs=32):
    """CLIP / SigLIP image towers from Hugging Face (preinstalled transformers on Colab)."""
    from transformers import AutoModel, AutoProcessor
    proc = AutoProcessor.from_pretrained(model_id)
    m = AutoModel.from_pretrained(model_id).to(DEV).eval()
    out = []
    for i in range(0, len(keys), bs):
        ims = [Image.open(f'{IMG}/{k}').convert('RGB') for k in keys.image_key[i:i + bs]]
        x = proc(images=ims, return_tensors='pt')['pixel_values'].to(DEV)
        f = m.get_image_features(pixel_values=x)
        f = f.pooler_output if hasattr(f, 'pooler_output') else f   # newer transformers return an output object
        out.append(f.float().cpu())
    np.savez(f'{OUT}/emb_{tag}.npz', keys=keys.image_key.values, emb=torch.cat(out).numpy().astype(np.float16))
    del m; torch.cuda.empty_cache()
    print('done', tag, flush=True)


def run_siglip():
    try:
        run_hf_vision('google/siglip2-so400m-patch14-384', 'siglip')          # C6 (protocol)
    except Exception as e:
        print('SigLIP2 failed, pre-set fallback to SigLIP:', repr(e)[:200], flush=True)
        run_hf_vision('google/siglip-so400m-patch14-384', 'siglip')


# Frozen candidate list (docs/improvement_protocol.md): S (B0, C1, M1), B (C2, C3), L (C4, C5), SigLIP (C6)
JOBS = [(run_dinov2, ('dinov2_vits14',)), (run_dinov2, ('dinov2_vitb14',)), (run_dinov2, ('dinov2_vitl14',)),
        (lambda: run_siglip(), ())]


def run_all():
    t0 = time.time()
    for fn, args in JOBS:
        try:
            fn(*args)
        except Exception as e:                     # one failing backbone must not lose the others
            print('FAILED', args, repr(e)[:300], flush=True)
    zp = '/content/improve_embeddings.zip'
    with zipfile.ZipFile(zp, 'w', zipfile.ZIP_STORED) as z:
        for f in sorted(os.listdir(OUT)):
            z.write(f'{OUT}/{f}', f)
    print('saved', zp, os.path.getsize(zp) // 1_000_000, 'MB', 'md5', hashlib.md5(open(zp, 'rb').read()).hexdigest(),
          f'{time.time() - t0:.0f}s', flush=True)


def run_siglip_only():
    """Re-run C6 alone (after the 2026-11-17 output-object bug) and zip just its file."""
    run_siglip()
    zp = '/content/improve_siglip.zip'
    with zipfile.ZipFile(zp, 'w', zipfile.ZIP_STORED) as z:
        z.write(f'{OUT}/emb_siglip.npz', 'emb_siglip.npz')
    print('saved', zp, os.path.getsize(zp) // 1_000_000, 'MB', 'md5', hashlib.md5(open(zp, 'rb').read()).hexdigest(), flush=True)
