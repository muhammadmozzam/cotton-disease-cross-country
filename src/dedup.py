"""Duplicate audit with perceptual hashing.

For every image we compute a 256-bit difference hash (dHash, 16x16) of the image and of its
8 flips/rotations. Two images are near-duplicates if any pair of hashes differs in at
most --max_bits bits (default 12 of 256, i.e. under 5%), so flipped or rotated copies are caught too. Near-duplicates
are merged into one group (union-find); splits are then made by group, so copies
never sit on both sides of a train/test split.

Outputs: group id per image, and a report of duplicate pairs within and across datasets.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from PIL import Image

POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def dhash_bits(img, size=16):
    g = np.asarray(img.convert("L").resize((size + 1, size), Image.BILINEAR), dtype=np.int16)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return np.packbits(bits)  # 32 bytes


def all_hashes(path):
    img = Image.open(path)
    img.draft("RGB", (256, 256))  # fast JPEG decode at reduced size
    img = img.convert("RGB")
    views = []
    for flip in (False, True):
        im = img.transpose(Image.FLIP_LEFT_RIGHT) if flip else img
        for k in range(4):
            views.append(dhash_bits(im.rotate(90 * k, expand=True)))
    return np.stack(views)  # 8 views x 32 bytes


def hamming_min(h, others):
    """Min Hamming distance between hash h and every view of every other image."""
    x = np.bitwise_xor(others, h[None, None, :])  # n x 8 x 32
    return POP[x].sum(-1).min(-1)


class UF:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, i):
        while self.p[i] != i:
            self.p[i] = self.p[self.p[i]]
            i = self.p[i]
        return i

    def union(self, a, b):
        self.p[self.find(a)] = self.find(b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default="data/images.csv")
    ap.add_argument("--max_bits", type=int, default=12)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--report", default="results/duplicates.csv")
    a = ap.parse_args()
    df = pd.read_csv(a.images)
    with ProcessPoolExecutor(a.workers) as ex:
        H = np.stack(list(ex.map(all_hashes, df.path, chunksize=32)))  # n x 8 x 32
    base = H[:, 0, :]
    uf, pairs = UF(len(df)), []
    for i in range(len(df) - 1):
        d = hamming_min(base[i], H[i + 1:])
        for j in np.nonzero(d <= a.max_bits)[0] + i + 1:
            uf.union(i, j)
            pairs.append((df.id[i], df.id[j], df.source[i], df.source[j],
                          df.label[i], df.label[j], int(d[j - i - 1])))
    df["group"] = [f"g{uf.find(i)}" for i in range(len(df))]
    df.to_csv(a.images, index=False)
    rep = pd.DataFrame(pairs, columns=["id_a", "id_b", "source_a", "source_b",
                                       "label_a", "label_b", "bits"])
    from pathlib import Path
    Path(a.report).parent.mkdir(parents=True, exist_ok=True)
    rep.to_csv(a.report, index=False)
    print(f"{len(rep)} near-duplicate pairs; {df.group.nunique()} unique groups from {len(df)} images")
    if len(rep):
        rep["kind"] = np.where(rep.source_a == rep.source_b, "within " + rep.source_a,
                               "across " + rep.source_a + "-" + rep.source_b)
        rep["label_conflict"] = rep.label_a != rep.label_b
        print(rep.groupby("kind").agg(pairs=("bits", "size"), label_conflicts=("label_conflict", "sum")))


if __name__ == "__main__":
    main()
