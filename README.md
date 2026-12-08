# ArganSet_V1 🌿

**A very-high-resolution satellite dataset and benchmark for argan canopy semantic segmentation**

![License](https://img.shields.io/badge/License-CC%20BY%204.0-lightgrey.svg)
![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-orange)

---

## Overview

ArganSet is a benchmark dataset for semantic segmentation of argan tree (Argania spinosa (L.) Skeels) canopy in very-high-resolution (VHR) satellite imagery. It contains 2000 annotated patches of 0.5 m four-band (red, green, blue, near-infrared) imagery over the Admine argan forest, southwestern Morocco, acquired by the Moroccan Mohammed VI satellite in September 2020.

Argan woodland is an open-canopy dryland forest: crowns are sparse and scattered, and their weak vegetation signal is easily confused with the surrounding soil and crops. ArganSet provides reference masks for these conditions and baseline results for seven convolutional, transformer and hybrid architectures.
<p align="center">
  <img src="/sample_grid.png" alt="Sample image patches and masks" width="800">
</p>
<p align="center"><em>Figure: Example image patches from ArganSet_V1 (top row) with corresponding ground truth argan tree crown masks (bottom row).</em></p>

---

## Data availability
 
| What | Where |
|---|---|
| Sample of the dataset (16 patches per split) | this repository (`train/`, `val/`, `test/`) |
| Complete dataset (2000 patches, masks, split files) | Zenodo, DOI: **https://doi.org/10.5281/zenodo.24840183** |
| Code of all baseline models | this repository |
 
The complete dataset is available to editors and reviewers through a private link during peer review and will be made public upon publication of the article. The Mohammed VI imagery was provided by the National Centre for Scientific and Technical Research (CNRST), Morocco; only image patches covering argan areas are distributed.
 
---
## Dataset
 
| Property | Value |
|---|---|
| Patches | 2000 (train 1500 / validation 300 / test 200) |
| Patch size | 128 × 128 pixels (64 × 64 m) |
| Pixel size | 0.5 m (pan-sharpened) |
| Bands | 4: band 1 = red, band 2 = green, band 3 = blue, band 4 = near-infrared |
| Labels | binary mask: 255 = argan canopy, 0 = background |
| Sensor | Mohammed VI, acquisition in September 2020 |
| Area covered | about 820 ha of the Admine forest |
| Annotated tree objects | more than 13,500 |
| Region | Southwestern Morocco |

---

### Statistics per split
 
| Statistic | Train | Validation | Test |
|---|---|---|---|
| Patches | 1500 | 300 | 200 |
| Tree pixels (%) | 7.7 | 7.7 | 11.0 |
| Canopy cover per patch, median [IQR] (%) | 5.0 [1.0–11.8] | 6.9 [3.8–10.8] | 10.3 [6.1–15.0] |
| Tree objects | 9675 | 2230 | 1625 |
| Equivalent crown diameter, median (m) | 6.6 | 6.3 | 7.4 |


---
## Repository structure
 
```
ArganSetV1/
├── train/ val/ test/      # dataset sample: images/ (4-band GeoTIFF) and masks/
├── models/                # the seven architectures and a model factory
├── utils/                 # losses, metrics, object matching, transforms, training engine,
│                          # ImageNet initialization, visualization
├── notebooks/              training notebooks (one per architecture) and
│                          # arganset-analysis-A1-A2.ipynb (code for Tables A1 and A2)
├── config.py              # band order, default paths and sizes
├── dataset.py             # dataset class and data loaders
├── train.py               # training script
├── evaluate.py            # evaluation script
└── requirements.txt
```


---

## Annotation Pipeline

Annotations were produced using a semi-automatic OBIA approach in eCognition:

1. **Input layers:** the four spectral bands, NDVI and, where reliable, a digital height model (DHM = DSM − DTM, computed from the Mohammed VI stereo pair with CARS and Bulldozer).
2. **Multiresolution segmentation:** scale 45, shape 0.3, compactness 0.9.
3. **Rule-based classification:** NDVI between 0.15 and 0.50, an NIR reflectance threshold and, only where the DHM was judged reliable, a height of 5–10 m.
4. **Geometric filtering:** segments smaller than 30 pixels (7.5 m²) or with a roundness index above 1 were removed.
5. **Visual correction** of every patch.

---

## Models

ArganSet_V1 was benchmarked against 7 segmentation architectures across 3 loss functions:

| Model | Type | Configuration | Params (M) | Epochs |
|---|---|---|---|---|
| U-Net | CNN | original U-Net, 64–1024 filters | 31.0 | 200 |
| U-Net++ | CNN | nested U-Net, VGG blocks, 32–512 filters | 9.2 | 200 |
| DeepLabV3+ | CNN | ResNet-50 encoder, ASPP rates 6/12/18 | 40.4 | 200 |
| CS-TransED | Hybrid | convolutional encoder–decoder with MobileViT blocks | 3.2 | 200 |
| TransUNet | Hybrid | TransUNet-style: CNN encoder + 6 transformer blocks (dim 512) | 17.2 | 200 |
| Swin-UNet | Transformer | Swin-T depths [2, 2, 6, 2], window 8, 128 × 128 input | 41.3 | 200 |
| SegFormer | Transformer | MiT-B1 encoder | 13.7 | 200 |

All models take the four bands (RGB + NIR) as input and were trained from scratch. ImageNet-pretrained versions of SegFormer-B1 and Swin-UNet were also trained to measure the effect of pretraining (`--pretrained`).
 
### Training protocol
 
- Inputs: the four bands, each standardized with the mean and standard deviation of the training set.
- Augmentation: horizontal and vertical flips and random 90° rotations (p = 0.5 each), transposition (p = 0.2–0.3).
- Optimizer: AdamW, constant learning rate 1e-4, weight decay 0.01, batch size 32, **200 epochs** for every model, no scheduler and no early stopping.
- The checkpoint with the best validation IoU (pooled over all validation pixels) is kept and evaluated once on the test set.
- Losses: Dice, Dice + BCE and Dice + Focal. The loss of each architecture was selected on the validation set, and that configuration was trained with three seeds (42, 1 and 2).

---

### Evaluation
 
- Pooled metrics (canopy IoU, F1, precision, recall, mIoU) over all test pixels, and per-image canopy IoU and F1 averaged over the test patches (patches without canopy in both the reference and the prediction are excluded).
- Object-level metrics: connected components (8-connectivity, at least 4 pixels) matched one-to-one at IoU ≥ 0.5.
- Paired comparisons between models: spatial block bootstrap on per-image metrics (4 × 4-patch blocks, 26 blocks, 10,000 resamples, seed-42 runs), Holm correction over all 110 tests. 
 
Results will be added after publication of the article.

## Installation

```bash
git clone https://github.com/SouadSaidi25/ArganSetV1.git
cd ArganSetV1
pip install -r requirements.txt
```

---

## Usage

### Load the dataset

```python
from dataset import load_split_dataframes, build_dataloaders
from utils.transforms import calculate_tiff_statistics

train_df, val_df, test_df = load_split_dataframes('path/to/ArganSet_V1')
mean, std = calculate_tiff_statistics(train_df, band_config=[1, 2, 3, 4])
train_dl, val_dl, test_dl = build_dataloaders(train_df, val_df, test_df,
                                              band_config=[1, 2, 3, 4], mean=mean, std=std)
```

### Train a model

```python
python train.py --model unet --loss dice --seed 42 --data-dir path/to/ArganSet_V1
```

### Evaluate

```python
python evaluate.py --model unet --loss dice --checkpoint path/to/checkpoint.pth --data-dir path/to/ArganSet_V1
```

---

## Citation
 
If you use ArganSet, please cite:
 
```bibtex
@article{saidi2026arganset,
  title   = {{ArganSet}: A Very-High-Resolution Satellite Dataset and Benchmark for Argan Canopy Semantic Segmentation},
  author  = {Saidi, Souad and Idbraim, Soufiane and Bentaher, Noura and Arbelo, Manuel},
  note    = {Manuscript submitted for publication},
  year    = {2026}
}
```
---

## License
 
- **Dataset:** [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)
- **Code:** [MIT License](LICENSE)
## Acknowledgments
 
The Mohammed VI satellite imagery was provided by the National Center for Scientific and Technical Research (CNRST), Morocco.
 
## Contact
 
Souad Saidi, IRF-SIC Laboratory, Ibnou Zohr University, Agadir, Morocco: souad.saidi@edu.uiz.ac.ma. 
