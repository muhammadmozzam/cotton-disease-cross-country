"""Fine-tuned CNN baseline (EfficientNet-B0) trained on one country, tested on the others.

One model per (source, view, seed) on all of the source's classes; for each target the
prediction is restricted to the classes both datasets share (argmax over shared logits).
Checkpoint chosen on the source validation split only.
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from common import group_split, metrics

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def tfm(train, size=224):
    if not train:
        return T.Compose([T.Resize(size), T.CenterCrop(size), T.ToTensor(), T.Normalize(MEAN, STD)])
    return T.Compose([T.RandomResizedCrop(size, scale=(0.6, 1)), T.RandomHorizontalFlip(),
                      T.RandomVerticalFlip(), T.RandomRotation(30), T.ColorJitter(0.2, 0.2, 0.2, 0.02),
                      T.ToTensor(), T.Normalize(MEAN, STD)])


class DS(Dataset):
    def __init__(self, d, col, classes, tf):
        self.p, self.y, self.tf = d[col].tolist(), [classes.index(c) for c in d.label], tf

    def __len__(self):
        return len(self.p)

    def __getitem__(self, i):
        return self.tf(Image.open(self.p[i]).convert("RGB")), self.y[i]


@torch.no_grad()
def logits(model, d, col, classes, dev, bs=64):
    model.eval()
    out = []
    for x, _ in DataLoader(DS(d, col, classes, tfm(False)), batch_size=bs, num_workers=2):
        with torch.autocast("cuda", enabled=dev == "cuda"):
            out.append(model(x.to(dev)).float().cpu())
    return torch.cat(out).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default="data/images.csv")
    ap.add_argument("--source", required=True)
    ap.add_argument("--view", default="raw", choices=["raw", "leaf"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--no_pretrained", action="store_true")
    ap.add_argument("--out", default="results/finetune")
    a = ap.parse_args()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    df = pd.read_csv(a.images)
    S = df[df.source == a.source].copy()
    S["split"] = group_split(S.group.values, seed=0)
    classes = sorted(S.label.unique())
    tr, va, te = (S[S.split == s] for s in ("train", "val", "test"))
    run = Path(a.out) / f"{a.source}_{a.view}_s{a.seed}"
    run.mkdir(parents=True, exist_ok=True)

    model = timm.create_model("efficientnet_b0.ra_in1k", pretrained=not a.no_pretrained,
                              num_classes=len(classes)).to(dev)
    counts = tr.label.value_counts().reindex(classes).values
    w = torch.tensor(counts.sum() / (len(classes) * counts), dtype=torch.float32, device=dev)
    crit = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.05)
    dl = DataLoader(DS(tr, a.view, classes, tfm(True)), batch_size=a.bs, shuffle=True,
                    num_workers=2, drop_last=len(tr) > a.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * len(dl))
    best = -1
    for ep in range(a.epochs):
        model.train()
        for x, y in dl:
            with torch.autocast("cuda", enabled=dev == "cuda"):
                loss = crit(model(x.to(dev)), y.to(dev))
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        m = metrics(va.label, np.array(classes)[logits(model, va, a.view, classes, dev).argmax(1)])
        print(f"[{run.name}] ep{ep} val macro-F1 {m['macro_f1']:.3f}", flush=True)
        if m["macro_f1"] > best:
            best = m["macro_f1"]
            torch.save(model.state_dict(), run / "best.pt")
    model.load_state_dict(torch.load(run / "best.pt", map_location=dev))

    rows = []
    for tgt in sorted(df.source.unique()):
        T_ = te if tgt == a.source else df[df.source == tgt]
        shared = sorted(set(classes) & set(T_.label))
        if len(shared) < 2:
            continue
        T_ = T_[T_.label.isin(shared)]
        L = logits(model, T_, a.view, classes, dev)[:, [classes.index(c) for c in shared]]
        pred = np.array(shared)[L.argmax(1)]
        rows.append({"model": "efficientnet_b0_finetune", "source": a.source, "target": tgt,
                     "view": a.view, "seed": a.seed, "classes": "|".join(shared),
                     "mode": "in-domain" if tgt == a.source else "cross", **metrics(T_.label, pred)})
    pd.DataFrame(rows).to_csv(run / "metrics.csv", index=False)
    json.dump({**vars(a), "classes": classes}, open(run / "args.json", "w"), indent=2)
    print(pd.DataFrame(rows)[["target", "mode", "macro_f1", "bal_acc"]].round(3))


if __name__ == "__main__":
    main()
