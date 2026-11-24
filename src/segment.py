"""Leaf / background separation with classic image processing (no training).

1. Excess-green index ExG = 2g - r - b on chromaticity-normalised RGB.
2. Otsu threshold -> vegetation mask.
3. Morphological closing + hole filling (so brown/yellow lesions inside the leaf stay),
   keep the largest connected component (the main leaf).
Saves, at short side 256: raw image, leaf-only (background set to grey) and
background-only (leaf set to grey). Background-only images let us measure how much a
model can "cheat" from the background alone.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage
from skimage.filters import threshold_otsu

GREY = np.array([128, 128, 128], dtype=np.uint8)


def resize_short(img, short=256):
    w, h = img.size
    s = short / min(w, h)
    return img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BICUBIC)


def leaf_mask(rgb):
    x = rgb.astype(np.float32) + 1e-6
    s = x.sum(-1, keepdims=True)
    r, g, b = np.moveaxis(x / s, -1, 0)
    exg = 2 * g - r - b
    try:
        m = exg > threshold_otsu(exg)
    except ValueError:  # flat image
        return np.ones(exg.shape, bool), 1.0
    m = ndimage.binary_closing(m, iterations=3)
    m = ndimage.binary_fill_holes(m)
    lab, n = ndimage.label(m)
    if n > 0:
        sizes = ndimage.sum(m, lab, range(1, n + 1))
        m = lab == (np.argmax(sizes) + 1)
        m = ndimage.binary_fill_holes(ndimage.binary_dilation(m, iterations=2))
    frac = float(m.mean())
    if frac < 0.05 or frac > 0.98:  # segmentation failed: keep whole image
        return np.ones(m.shape, bool), frac
    return m, frac


def work(args):
    path, out_raw, out_leaf, out_bg = args
    img = resize_short(Image.open(path).convert("RGB"))
    rgb = np.asarray(img)
    m, frac = leaf_mask(rgb)
    img.save(out_raw, quality=95)
    leaf = np.where(m[..., None], rgb, GREY)
    bg = np.where(m[..., None], GREY, rgb)
    Image.fromarray(leaf.astype(np.uint8)).save(out_leaf, quality=95)
    Image.fromarray(bg.astype(np.uint8)).save(out_bg, quality=95)
    return frac


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default="data/images.csv")
    ap.add_argument("--out", default="data/cache")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    df = pd.read_csv(a.images)
    dirs = {k: Path(a.out) / k for k in ("raw", "leaf", "bg")}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    jobs = [(p, str(dirs["raw"] / f"{i}.jpg"), str(dirs["leaf"] / f"{i}.jpg"), str(dirs["bg"] / f"{i}.jpg"))
            for p, i in zip(df.path, df.id)]
    with ProcessPoolExecutor(a.workers) as ex:
        fracs = list(ex.map(work, jobs, chunksize=16))
    df["raw"], df["leaf"], df["bg"] = [j[1] for j in jobs], [j[2] for j in jobs], [j[3] for j in jobs]
    df["leaf_frac"] = fracs
    df.to_csv(a.images, index=False)
    bad = ((df.leaf_frac < 0.05) | (df.leaf_frac > 0.98)).mean()
    print(f"segmented {len(df)} images; {bad:.1%} fell back to the whole image")
    print(df.groupby("source").leaf_frac.describe().round(3))


if __name__ == "__main__":
    main()
