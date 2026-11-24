"""Cross-country experiments with frozen features + logistic regression (fast, CPU).

For every ordered pair source -> target (classes restricted to those both share):
  * in-domain:  train on source-train, test on source-test (split by duplicate group)
  * cross:      train on source-train (+ k local target photos per class), test on the
                rest of the target. k in {0, 5, 10, 25}, 5 random draws each. Target
                photos in the same duplicate group as a drawn photo are removed from the
                target test set, so no copy is ever trained on and tested on.
  * local-only: train on the same k target photos only (is the source data even helping?)
Views: raw, leaf (background removed). Background-only images measure the shortcut:
  * bg:         train AND test on background-only images (in-domain). Accuracy well
                above chance means the dataset can be "solved" without looking at the leaf.
"""
import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from common import group_split, metrics


def fit_predict(Xtr, ytr, Xte):
    clf = LogisticRegression(max_iter=3000, C=1.0, class_weight="balanced")
    clf.fit(Xtr, ytr)
    return clf.predict(Xte)


def draw_k(tgt, k, rng):
    """k images per class from the target; returns (shot index, remaining test index)."""
    shots = []
    for _, d in tgt.groupby("label"):
        kk = min(k, max(0, len(d) - 5))
        if kk:
            shots += list(rng.choice(d.index.values, kk, replace=False))
    used = set(tgt.loc[shots, "group"])
    rest = tgt.index[~tgt.group.isin(used)]
    return np.array(shots, dtype=int), rest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default="data/images.csv")
    ap.add_argument("--features", default="data/features")
    ap.add_argument("--ks", default="0,5,10,25")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--out", default="results/probe.csv")
    a = ap.parse_args()
    df = pd.read_csv(a.images)
    df["split"] = ""
    for s, d in df.groupby("source"):
        df.loc[d.index, "split"] = group_split(d.group.values, seed=0)
    ks = [int(k) for k in a.ks.split(",")]
    rows = []
    for f in sorted(Path(a.features).glob("*_raw.npy")):
        bb = f.name[:-len("_raw.npy")]
        feats = {v: np.load(Path(a.features) / f"{bb}_{v}.npy").astype(np.float32)
                 for v in ("raw", "leaf", "bg") if (Path(a.features) / f"{bb}_{v}.npy").exists()}
        for src, tgt in itertools.permutations(sorted(df.source.unique()), 2):
            shared = sorted(set(df[df.source == src].label) & set(df[df.source == tgt].label))
            if len(shared) < 2:
                continue
            S = df[(df.source == src) & df.label.isin(shared)]
            T = df[(df.source == tgt) & df.label.isin(shared)]
            tr, te = S[S.split == "train"], S[S.split == "test"]
            base = {"backbone": bb, "source": src, "target": tgt, "classes": "|".join(shared)}
            for view, X in feats.items():
                pred = fit_predict(X[tr.index], tr.label, X[te.index])
                rows.append({**base, "view": view, "mode": "in-domain", "k": 0, "rep": 0,
                             **metrics(te.label, pred)})
                if view == "bg":
                    continue
                for k in ks:
                    for r in range(a.reps if k else 1):
                        rng = np.random.default_rng(1000 * k + r)
                        shots, rest = draw_k(T, k, rng)
                        Xtr = np.concatenate([X[tr.index], X[shots]])
                        ytr = np.concatenate([tr.label.values, T.loc[shots, "label"].values])
                        pred = fit_predict(Xtr, ytr, X[rest])
                        rows.append({**base, "view": view, "mode": "source+local", "k": k, "rep": r,
                                     **metrics(T.loc[rest, "label"], pred)})
                        if k and len(set(T.loc[shots, "label"])) > 1:
                            pred = fit_predict(X[shots], T.loc[shots, "label"], X[rest])
                            rows.append({**base, "view": view, "mode": "local-only", "k": k, "rep": r,
                                         **metrics(T.loc[rest, "label"], pred)})
        print("done", bb)
    out = pd.DataFrame(rows)
    if out.empty:
        raise SystemExit("no features found - run the features stage first")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out, index=False)
    g = out.groupby(["backbone", "view", "source", "target", "mode", "k"]).macro_f1.agg(["mean", "std"])
    print(g.round(3).to_string())


if __name__ == "__main__":
    main()
