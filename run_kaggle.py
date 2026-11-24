"""One-command runner for Kaggle.

  python run_kaggle.py --stage prep       # find datasets, build table, duplicate audit, segmentation
  python run_kaggle.py --stage features   # frozen DINOv2 / CLIP / BioCLIP / ImageNet features
  python run_kaggle.py --stage probe      # cross-country + few-local-photo experiments (CPU, fast)
  python run_kaggle.py --stage finetune --seeds 0,1,2
  python run_kaggle.py --stage gradcam  # heatmaps for every seed-0 fine-tuned model
  python run_kaggle.py --stage summary
  python run_kaggle.py --stage pack
"""
import argparse
import os
import subprocess
import sys

W = "/kaggle/working"
SRC = os.path.join(W, "cotton-disease-cross-country", "src")
IMAGES = os.path.join(W, "data", "images.csv")
RES = os.path.join(W, "results")


def sh(*args):
    print(">>", " ".join(args), flush=True)
    subprocess.run([sys.executable, *args], cwd=SRC, check=True)


def find_dataset(slug_part):
    for base in ("/kaggle/input", "/kaggle/input/datasets"):
        if os.path.isdir(base):
            for d, dirs, _ in os.walk(base):
                if slug_part in d.lower():
                    return d
                if d.count("/") > 6:
                    dirs[:] = []
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True,
                    choices=["prep", "features", "probe", "finetune", "gradcam", "summary", "pack"])
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--epochs", default="15")
    a = ap.parse_args()
    if a.stage == "prep":
        pk = find_dataset("cotton-leaf-disease-dataset")
        bda = find_dataset("dataset-for-cotton-leaf-disease-detection")
        bdb = find_dataset("cotton-leaf-diseases-dataset")
        print("PK:", pk, "\nBDA:", bda, "\nBDB:", bdb)
        assert pk and bda and bdb, "Attach the three cotton datasets with Add Input"
        sh("data.py", "--pk", pk, "--bda", bda, "--bdb", bdb, "--out", IMAGES)
        sh("dedup.py", "--images", IMAGES, "--report", os.path.join(RES, "duplicates.csv"))
        sh("segment.py", "--images", IMAGES, "--out", os.path.join(W, "data", "cache"))
    elif a.stage == "features":
        sh("features.py", "--images", IMAGES, "--out", os.path.join(W, "data", "features"))
    elif a.stage == "probe":
        sh("probe.py", "--images", IMAGES, "--features", os.path.join(W, "data", "features"),
           "--out", os.path.join(RES, "probe.csv"))
    elif a.stage == "finetune":
        for s in a.seeds.split(","):
            for src in ("PK", "BDA", "BDB"):
                for view in ("raw", "leaf"):
                    if not os.path.exists(os.path.join(RES, "finetune", f"{src}_{view}_s{s}", "metrics.csv")):
                        sh("finetune.py", "--images", IMAGES, "--source", src, "--view", view,
                           "--seed", s, "--epochs", a.epochs, "--out", os.path.join(RES, "finetune"))
    elif a.stage == "gradcam":
        for src in ("PK", "BDA", "BDB"):
            for view in ("raw", "leaf"):
                run = os.path.join(RES, "finetune", f"{src}_{view}_s0")
                if os.path.exists(os.path.join(run, "best.pt")):
                    sh("gradcam.py", "--run", run, "--images", IMAGES)
    elif a.stage == "summary":
        sh("summarize.py", "--results", RES)
    elif a.stage == "pack":
        subprocess.run(f'cd {W} && zip -qr results.zip results -x "*.pt" && ls -lh results.zip',
                       shell=True, check=True)


if __name__ == "__main__":
    main()
