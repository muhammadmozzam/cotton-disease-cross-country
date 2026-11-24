"""Build one table of ORIGINAL images from the three cotton datasets.

Each image's class comes from its parent folder name, mapped to a shared label set
(see common.KEYWORDS). Folders that do not map (pests, herbicide damage, ...) are
kept as label None and dropped. Augmented copies shipped with the datasets are
excluded, because they would leak near-identical images into the test sets.
"""
import argparse
from pathlib import Path

import pandas as pd

from common import canonical, is_augmented, list_images


def load(root, source):
    rows, skipped_aug, skipped_cls = [], 0, {}
    for p in list_images(root):
        if is_augmented(p):
            skipped_aug += 1
            continue
        folder = Path(p).parent.name
        label = canonical(folder)
        if label is None:
            skipped_cls[folder] = skipped_cls.get(folder, 0) + 1
            continue
        rows.append({"path": p, "source": source, "label": label, "folder": folder})
    print(f"{source}: kept {len(rows)}, skipped {skipped_aug} augmented, "
          f"skipped unmapped folders {skipped_cls}")
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pk", required=True)
    ap.add_argument("--bda", required=True)
    ap.add_argument("--bdb", required=True)
    ap.add_argument("--out", default="data/images.csv")
    a = ap.parse_args()
    df = pd.concat([load(a.pk, "PK"), load(a.bda, "BDA"), load(a.bdb, "BDB")], ignore_index=True)
    df["id"] = df.source + "_" + df.index.astype(str)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    print(df.groupby(["source", "label"]).size().unstack(fill_value=0))


if __name__ == "__main__":
    main()
