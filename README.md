# Cotton leaf disease across countries: does a model trained in one country work in another?

> **Work in progress.** Code is complete and tested; results will be added after the runs.
> **Research prototype, not an agronomic diagnosis tool.**

Cotton disease classifiers in published papers often report 98–99% accuracy, but almost
always on a test set from the **same** dataset they were trained on. This project asks
what happens when a model trained on cotton photos from one country is used on photos
from another, why it fails, and how few local photos are needed to fix it.

## Questions
1. **Cross-country drop:** how much does accuracy fall from Pakistan to Bangladesh (and back), compared with between two sites in Bangladesh?
2. **Duplicates:** how many near-identical images (including flipped/rotated copies) exist within and across the public datasets, and how much would they inflate results?
3. **Background shortcut:** can the class be predicted from the background alone? Does removing the background help across countries?
4. **Foundation models and local data:** do frozen DINOv2 / CLIP / BioCLIP features transfer better than a fine-tuned CNN, and how many local photos per class (0, 5, 10, 25) close the gap?

## Data (original images only)
| Code | Dataset | Place | Classes used |
|---|---|---|---|
| PK | Noon et al., 2021 (Kaggle `seroshkarim/cotton-leaf-disease-dataset`) | Pakistan | bacterial blight, curl virus, fusarium wilt, healthy |
| BDA | SAR-CLD-2024, Bishshash et al. (Kaggle `sabuktagin/dataset-for-cotton-leaf-disease-detection`, CC BY 4.0) | Gazipur, Bangladesh | bacterial blight, curl virus, healthy |
| BDB | Ripon et al., 2025 (Kaggle `nguynphancminh/cotton-leaf-diseases-dataset`) | Dhaka, Bangladesh | bacterial blight, fusarium wilt, Alternaria leaf spot, Verticillium wilt, healthy |

Shared classes per pair: PK–BDA = bacterial blight, curl virus, healthy; PK–BDB = bacterial blight, fusarium wilt, healthy; BDA–BDB = bacterial blight, healthy.
The augmented copies shipped with BDA and BDB are **excluded**. Images are not redistributed here; please download them from the original sources and cite the dataset papers.

## Method
| Step | What | Script |
|---|---|---|
| 1 | Map folder names to one shared label set, keep originals only | `src/data.py` |
| 2 | Duplicate audit: 256-bit difference hash of each image and its 8 flips/rotations; near-duplicates merged into groups so they never cross a split | `src/dedup.py` |
| 3 | Leaf / background separation: excess-green index, Otsu threshold, morphology, largest component → raw, leaf-only and background-only images | `src/segment.py` |
| 4 | Frozen features: DINOv2-S, CLIP ViT-B/16, BioCLIP, ImageNet EfficientNet-B0 | `src/features.py` |
| 5 | Logistic-regression probes: in-domain, cross-country with 0/5/10/25 local photos per class (5 random draws), local-only baseline, background-only shortcut test | `src/probe.py` |
| 6 | Fine-tuned EfficientNet-B0 per country on raw and leaf-only images (3 seeds) | `src/finetune.py` |
| 7 | Grad-CAM heatmaps | `src/gradcam.py` |
| 8 | Tables (mean ± std) | `src/summarize.py` |

Metrics: macro-F1 (main), balanced accuracy, accuracy. Splits are 70/15/15 by duplicate group; checkpoints are chosen on the source validation split only.

## Results
_Coming after the Kaggle runs: `results/probe_summary.csv`, `results/finetune_summary.csv`, `results/duplicates.csv`, `results/background_shortcut.csv`._

## How to run (Kaggle, free GPU)
Attach the three datasets above, turn on GPU and Internet, then:
~~~bash
!git clone https://github.com/muhammadmozzam/cotton-disease-cross-country /kaggle/working/cotton-disease-cross-country
!pip install -q timm open_clip_torch grad-cam
!python /kaggle/working/cotton-disease-cross-country/run_kaggle.py --stage prep
!python /kaggle/working/cotton-disease-cross-country/run_kaggle.py --stage features
!python /kaggle/working/cotton-disease-cross-country/run_kaggle.py --stage probe
!python /kaggle/working/cotton-disease-cross-country/run_kaggle.py --stage finetune --seeds 0,1,2
!python /kaggle/working/cotton-disease-cross-country/run_kaggle.py --stage gradcam
!python /kaggle/working/cotton-disease-cross-country/run_kaggle.py --stage summary
~~~

## Citation
_Added once the preprint is online._

## Licence
Code: MIT. Datasets keep their own licences.
