"""Extract frozen features from foundation models (no fine-tuning).

Backbones (all loaded with open weights):
  dinov2   timm vit_small_patch14_dinov2.lvd142m   (self-supervised, Meta)
  clip     timm vit_base_patch16_clip_224.openai   (image-text, OpenAI)
  bioclip  open_clip hf-hub:imageomics/bioclip     (image-text, tree of life)
  imagenet timm efficientnet_b0.ra_in1k            (supervised baseline)
For each backbone and each image view (raw / leaf / bg) saves an .npy of L2-normalised
features in the same row order as images.csv.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset


def build(name, pretrained=True):
    import timm
    if name == "bioclip":
        import open_clip
        model, _, pre = open_clip.create_model_and_transforms("hf-hub:imageomics/bioclip")
        return model.visual, pre
    tid = {"dinov2": "vit_small_patch14_dinov2.lvd142m",
           "clip": "vit_base_patch16_clip_224.openai",
           "imagenet": "efficientnet_b0.ra_in1k"}[name]
    kw = {"img_size": 224} if name == "dinov2" else {}
    model = timm.create_model(tid, pretrained=pretrained, num_classes=0, **kw)
    cfg = timm.data.resolve_data_config({"input_size": (3, 224, 224)}, model=model)
    return model, timm.data.create_transform(**cfg)


class DS(Dataset):
    def __init__(self, paths, tf):
        self.p, self.tf = list(paths), tf

    def __len__(self):
        return len(self.p)

    def __getitem__(self, i):
        return self.tf(Image.open(self.p[i]).convert("RGB"))


@torch.no_grad()
def extract(model, paths, tf, dev, bs=64, workers=4):
    model.eval().to(dev)
    out = []
    for x in DataLoader(DS(paths, tf), batch_size=bs, num_workers=workers):
        with torch.autocast("cuda", enabled=dev == "cuda"):
            f = model(x.to(dev)).float()
        out.append(torch.nn.functional.normalize(f, dim=-1).cpu())
    return torch.cat(out).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default="data/images.csv")
    ap.add_argument("--out", default="data/features")
    ap.add_argument("--backbones", default="dinov2,clip,bioclip,imagenet")
    ap.add_argument("--views", default="raw,leaf,bg")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no_pretrained", action="store_true", help="offline testing only")
    a = ap.parse_args()
    df = pd.read_csv(a.images)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    Path(a.out).mkdir(parents=True, exist_ok=True)
    for b in a.backbones.split(","):
        try:
            model, tf = build(b, pretrained=not a.no_pretrained)
        except Exception as e:  # e.g. open_clip missing for bioclip
            print(f"skip {b}: {e}")
            continue
        for v in a.views.split(","):
            try:
                f = extract(model, df[v], tf, dev, workers=a.workers)
            except Exception as e:
                print(f"FAILED {b}/{v}: {e}")
                continue
            np.save(Path(a.out) / f"{b}_{v}.npy", f.astype(np.float16))
            print(f"{b}/{v}: {f.shape}")


if __name__ == "__main__":
    main()
