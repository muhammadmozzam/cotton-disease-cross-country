"""Tables for the paper: mean ± std over random draws / seeds."""
import argparse
from pathlib import Path

import pandas as pd


def fmt(g):
    return g.mean().round(3).astype(str) + " ± " + g.std().fillna(0).round(3).astype(str)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    R = Path(a.results)
    if (R / "probe.csv").exists() and (R / "probe.csv").stat().st_size > 10:
        p = pd.read_csv(R / "probe.csv")
        t = fmt(p.groupby(["backbone", "view", "source", "target", "mode", "k"]).macro_f1).unstack("k")
        t.to_csv(R / "probe_summary.csv")
        bg = p[(p.view == "bg") & (p["mode"] == "in-domain")]
        bg.groupby(["backbone", "source", "target"]).macro_f1.mean().round(3).to_csv(R / "background_shortcut.csv")
        print(t.to_string())
    ft = list((R / "finetune").glob("*/metrics.csv"))
    if ft:
        f = pd.concat([pd.read_csv(x) for x in ft], ignore_index=True)
        f.to_csv(R / "finetune_all.csv", index=False)
        t = fmt(f.groupby(["source", "target", "view"]).macro_f1)
        t.to_csv(R / "finetune_summary.csv")
        print(t.to_string())


if __name__ == "__main__":
    main()
