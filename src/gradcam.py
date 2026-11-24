"""Grad-CAM heatmaps for a fine-tuned run: does the model look at the lesions or the background?"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from finetune import tfm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="results/finetune/<source>_<view>_s<seed>")
    ap.add_argument("--images", default="data/images.csv")
    ap.add_argument("--n", type=int, default=3, help="images per (dataset, class)")
    a = ap.parse_args()
    run = Path(a.run)
    args = json.load(open(run / "args.json"))
    classes = args["classes"]
    model = timm.create_model("efficientnet_b0.ra_in1k", pretrained=False, num_classes=len(classes))
    model.load_state_dict(torch.load(run / "best.pt", map_location="cpu"))
    model.eval()
    cam = GradCAM(model=model, target_layers=[model.conv_head])
    df = pd.read_csv(a.images)
    out = run / "gradcam"
    out.mkdir(exist_ok=True)
    tf = tfm(False)
    for (src, lab), d in df[df.label.isin(classes)].groupby(["source", "label"]):
        for _, r in d.sample(min(a.n, len(d)), random_state=0).iterrows():
            img = Image.open(r[args["view"]]).convert("RGB")
            x = tf(img).unsqueeze(0)
            pred = int(model(x).argmax(1))
            g = cam(input_tensor=x, targets=[ClassifierOutputTarget(pred)])[0]
            rgb = np.asarray(img.resize((224, 224))).astype(np.float32) / 255
            vis = show_cam_on_image(rgb, g, use_rgb=True)
            Image.fromarray(np.hstack([(rgb * 255).astype(np.uint8), vis])).save(
                out / f"{src}_{lab}_pred-{classes[pred]}_{r.id}.jpg")
    print("saved to", out)


if __name__ == "__main__":
    main()
