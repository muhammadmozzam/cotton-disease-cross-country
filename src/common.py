"""Shared helpers: label mapping, splits, metrics."""
import os
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score, accuracy_score

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# folder-name keyword -> canonical class (checked in this order)
KEYWORDS = [
    ("blight", "bacterial_blight"),
    ("curl", "curl_virus"),
    ("fus", "fusarium_wilt"),
    ("vertic", "verticillium_wilt"),
    ("alter", "alternaria_leaf_spot"),
    ("healthy", "healthy"),
    ("fresh", "healthy"),
]

SOURCES = {"PK": "Pakistan (Noon et al. 2021)",
           "BDA": "Bangladesh-Gazipur (SAR-CLD-2024)",
           "BDB": "Bangladesh-Dhaka (Ripon et al. 2025)"}


def canonical(folder_name):
    n = folder_name.lower()
    for key, label in KEYWORDS:
        if key in n:
            return label
    return None


def is_augmented(path):
    """True if any folder in the path marks augmented copies (we use originals only)."""
    return any("aug" in part.lower() for part in Path(path).parts[:-1]) or \
        Path(path).name.lower().startswith("aug")


def list_images(root):
    for d, _, files in os.walk(root):
        for f in files:
            if Path(f).suffix.lower() in IMG_EXT:
                yield os.path.join(d, f)


def group_split(groups, fracs=(0.7, 0.15, 0.15), seed=0):
    """Assign train/val/test by group so near-duplicates never cross splits."""
    rng = np.random.default_rng(seed)
    uniq = np.array(sorted(set(groups)), dtype=object)
    rng.shuffle(uniq)
    n = len(uniq)
    a, b = int(n * fracs[0]), int(n * (fracs[0] + fracs[1]))
    lut = {g: ("train" if i < a else "val" if i < b else "test") for i, g in enumerate(uniq)}
    return np.array([lut[g] for g in groups])


def metrics(y, pred):
    return {"n": int(len(y)), "acc": accuracy_score(y, pred),
            "bal_acc": balanced_accuracy_score(y, pred),
            "macro_f1": f1_score(y, pred, average="macro", zero_division=0)}
