"""Shared configuration constants.

Defaults used by ``train.py`` and ``evaluate.py`` (all can be overridden on the
command line). ``EPOCHS`` and ``TRANSPOSE_P`` give the per-model settings used in the paper.
"""

from __future__ import annotations

import torch

DEVICE: str = "cuda" if torch.cuda.is_available() else "cpu"

# Default random seed for Python / NumPy / PyTorch RNGs.
RANDOM_SEED: int = 42

# 1-indexed rasterio band order of the ArganSet GeoTIFFs: 1 = Red, 2 = Green, 3 = Blue, 4 = NIR.
BAND_CONFIG = [1, 2, 3, 4]

# Default dataset root (folder containing train/, val/, test/). "." = the sample shipped with this repository.
DEFAULT_DATA_DIR = "."

# Input tile size in pixels (height == width).
IMAGE_SIZE: int = 128

# Number of input bands / output classes for binary tree-canopy segmentation.
IN_CHANNELS: int = 4
NUM_CLASSES: int = 1

# Number of training epochs per model (fixed, no early stopping), as in the paper.
EPOCHS = {
    "unet": 150,
    "unet_nested": 250,
    "deeplabv3plus": 200,
    "cs_transed": 200,
    "trans_unet": 200,
    "segformer": 300,
    "swin_unet": 300,
}

# Probability of the transpose augmentation per model, as in the paper.
TRANSPOSE_P = {"unet": 0.3, "unet_nested": 0.3, "deeplabv3plus": 0.3}  # 0.2 for the other models

# Seeds used in the paper (42 for all losses; 1 and 2 for the validation-selected loss).
PAPER_SEEDS = (42, 1, 2)
