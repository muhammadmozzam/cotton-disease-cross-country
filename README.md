# Cotton leaf disease across countries: does a model trained in one country work in another?

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24772324.svg)](https://doi.org/10.5281/zenodo.24772324)

> **Preprint published (Dec 2026):** [doi.org/10.5281/zenodo.24772324](https://doi.org/10.5281/zenodo.24772324). Not yet peer reviewed.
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

## Results (Kaggle runs, 29–30 Nov 2026)
Frozen-feature results come from the CPU run; fine-tuned EfficientNet-B0 results (section 5) from the GPU run.
All numbers are **macro-F1**; few-shot numbers are the mean of 5 random draws.

### Data actually used (originals only)
| | Pakistan (PK) | Bangladesh A (BDA, Gazipur) | Bangladesh B (BDB, Dhaka) |
|---|---|---|---|
| Original photos kept | 1,710 | 938 | 1,373 |
| Augmented copies excluded | 0 | 7,000 | 4,963 |
| Classes not shared with any other set (dropped) | – | herbicide damage, jassids, leaf redding, variegation | – |

### 1. Duplicates: 40% of the photos are near-copies
A 256-bit difference hash on each image and its 8 flips/rotations found **5,453 near-duplicate pairs**.
The 4,021 photos collapse to **2,401 unique groups**.

| Where | Near-duplicate pairs | Pairs with **different** labels |
|---|---|---|
| Within PK | 5,173 | 0 |
| Within BDB | 275 | 25 |
| Within BDA | 5 | 5 |
| Across countries | 0 | 0 |

A random image-level split would put copies of the same leaf in both training and test sets, which inflates
the 98–99% accuracies usually reported on these datasets. Every split here is made by duplicate group.
The 30 conflicting pairs are label noise inside the Bangladesh datasets.

### 2. Cross-country drop
Logistic regression on frozen features, trained on one dataset and tested on another (k = 0 local photos),
compared with testing on the source dataset's own held-out groups. Full photos ("raw").

| Backbone | Same dataset (mean of 6) | PK → BDA | PK → BDB | BDA → PK | BDB → PK | BDA → BDB | BDB → BDA |
|---|---|---|---|---|---|---|---|
| DINOv2-S | 0.977 | 0.701 | 0.644 | 0.801 | 0.496 | 0.892 | 0.887 |
| CLIP ViT-B/16 | 0.953 | 0.684 | 0.667 | 0.901 | 0.467 | 0.935 | 0.834 |
| BioCLIP | 0.966 | 0.710 | 0.475 | 0.821 | 0.291 | 0.796 | 0.817 |
| ImageNet EfficientNet-B0 | 0.964 | 0.743 | 0.634 | 0.793 | 0.227 | 0.763 | 0.517 |

- Every model scores 0.95–0.98 on its own dataset and falls to **0.23–0.94** on another one.
- The worst direction is **Bangladesh B → Pakistan** (0.23–0.50), even though both share the same three classes.
- The two Bangladesh datasets transfer to each other better than to Pakistan, but they share only two classes
  (bacterial blight, healthy), so the task is easier and the numbers are not directly comparable.
- General-purpose self-supervised features (DINOv2, CLIP) transfer better on average than the plant-specific BioCLIP or ImageNet features.

### 3. Background shortcut
Train and test on **background-only** images (leaf masked out), same dataset.

| Dataset (classes) | Chance | DINOv2 | CLIP | BioCLIP | ImageNet |
|---|---|---|---|---|---|
| BDB (blight vs healthy) | 0.50 | 0.988 | 0.965 | 0.988 | 0.988 |
| BDA (blight vs healthy) | 0.50 | 0.870 | 0.882 | 0.909 | 0.817 |
| BDB (blight, wilt, healthy) | 0.33 | 0.932 | 0.794 | 0.885 | 0.884 |
| PK (blight, curl virus, healthy) | 0.33 | 0.683 | 0.669 | 0.685 | 0.668 |

In Bangladesh B, the background alone separates diseased from healthy leaves **almost perfectly** (0.99).
The datasets can be partly "solved" without looking at the leaf, which helps explain the cross-country collapse.
Removing the background, however, did **not** fix it: on leaf-only images, cross-country macro-F1 went down for
every backbone (e.g. DINOv2 mean 0.737 → 0.681), probably because the simple segmentation also removes some leaf.

### 4. How many local photos close the gap?
Mean over the 6 source → target pairs, full photos.

| Backbone | Same dataset | Other country, 0 local | + 5 local / class | + 10 | + 25 | **Only 5 local / class** | Only 10 | Only 25 |
|---|---|---|---|---|---|---|---|---|
| DINOv2-S | 0.977 | 0.737 | 0.786 | 0.816 | 0.866 | **0.860** | 0.888 | 0.925 |
| CLIP ViT-B/16 | 0.953 | 0.748 | 0.796 | 0.822 | 0.871 | **0.865** | 0.897 | 0.922 |
| BioCLIP | 0.966 | 0.652 | 0.695 | 0.724 | 0.800 | **0.832** | 0.876 | 0.910 |
| ImageNet EfficientNet-B0 | 0.964 | 0.613 | 0.719 | 0.763 | 0.848 | **0.843** | 0.867 | 0.917 |

The clearest result: **5 local photos per class on their own beat hundreds of photos from another country plus the same 5 local ones**
(DINOv2: 0.860 vs 0.786). With frozen features, the foreign data actively gets in the way. For a new region, a handful of
labelled local photos is worth more than a large dataset from elsewhere.

### 5. Fine-tuning a CNN does not fix it, and transfers worse
EfficientNet-B0 fine-tuned end to end on each source (15 epochs, class-weighted loss, checkpoint chosen on the
source validation split), 3 seeds, mean ± std. Cross-country predictions are restricted to the shared classes.

| Source → target | Full photo | Leaf only | Frozen DINOv2 (full photo, for comparison) |
|---|---|---|---|
| PK → PK (own test set) | 0.930 ± 0.022 | 0.855 ± 0.036 | – |
| BDA → BDA (own test set) | 0.980 ± 0.009 | 0.967 ± 0.015 | – |
| BDB → BDB (own test set) | 0.963 ± 0.010 | 0.955 ± 0.012 | – |
| PK → BDA | 0.607 ± 0.042 | 0.571 ± 0.049 | 0.701 |
| PK → BDB | 0.510 ± 0.110 | 0.547 ± 0.027 | 0.644 |
| BDA → PK | 0.602 ± 0.088 | 0.569 ± 0.029 | 0.801 |
| BDB → PK | 0.368 ± 0.055 | 0.415 ± 0.026 | 0.496 |
| BDA → BDB | 0.745 ± 0.062 | 0.673 ± 0.016 | 0.892 |
| BDB → BDA | 0.634 ± 0.038 | 0.634 ± 0.041 | 0.887 |
| **Mean of the 6 cross pairs** | **0.578** | **0.568** | **0.737** |

- The fine-tuned CNN scores 0.93–0.98 on its own dataset but only **0.58 on average across countries**,
  lower than every frozen backbone, including plain ImageNet features (0.613).
- Fine-tuning fits each dataset more tightly, shortcuts included, and that makes it transfer worse.
- Training on leaf-only images did not help on average (0.568 vs 0.578).
- Seeds vary a lot across countries (up to ± 0.11), another sign that cross-country performance is fragile.
- Grad-CAM heatmaps for the seed-0 models are saved to `results/finetune/*/gradcam/`.

### Result files
[`results/duplicates_summary.csv`](results/duplicates_summary.csv) · [`results/cross_country_k0.csv`](results/cross_country_k0.csv) · [`results/background_shortcut.csv`](results/background_shortcut.csv) · [`results/few_shot_means.csv`](results/few_shot_means.csv) · [`results/finetune_summary.csv`](results/finetune_summary.csv) (copied from the Kaggle run logs of 29 and 30 Nov 2026).

### Limitations
- One architecture was fine-tuned (EfficientNet-B0); larger fine-tuned models may behave differently.
- One random split per dataset (by duplicate group); few-shot results use 5 draws.
- The Pakistan dataset's licence is not stated on its page; it is used for research only and not redistributed.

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

## Paper
**Five local photos beat a foreign dataset: duplicates, background shortcuts and cross-country transfer in cotton leaf disease classification.**
M. Mozzam, 2026. Preprint (not peer reviewed), Zenodo. DOI: [10.5281/zenodo.24772324](https://doi.org/10.5281/zenodo.24772324)

## Updates
| Date | What changed |
|---|---|
| Nov 2026 | Code written: duplicate audit, segmentation, frozen features, probes, fine-tuning, Grad-CAM. |
| 29 Nov 2026 | Kaggle CPU run: duplicates, cross-country probes, background test, few-shot results. |
| 30 Nov 2026 | Kaggle GPU run: fine-tuned EfficientNet-B0 (3 seeds). Result tables, citation file and paper added. |
| 3 Dec 2026 | Preprint published on Zenodo: [10.5281/zenodo.24772324](https://doi.org/10.5281/zenodo.24772324). |

## Citation
If you use this work, please cite the preprint:

```bibtex
@misc{mozzam2026cotton,
  author    = {Mozzam, Muhammad},
  title     = {Five local photos beat a foreign dataset: duplicates, background shortcuts and cross-country transfer in cotton leaf disease classification},
  year      = {2026},
  publisher = {Zenodo},
  note      = {Preprint},
  doi       = {10.5281/zenodo.24772324},
  url       = {https://doi.org/10.5281/zenodo.24772324}
}
```

See also [`CITATION.cff`](CITATION.cff).

## Licence
Code: MIT. Datasets keep their own licences.
