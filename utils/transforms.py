"""Augmentation (geometric only) and per-band z-score normalisation with training-set statistics."""

from __future__ import annotations

from typing import Sequence, Tuple

import albumentations as A
import numpy as np
import pandas as pd
import rasterio as rio
from torchvision import transforms


def get_training_transformation(transpose_p: float = 0.2) -> A.Compose:
    """Build the Albumentations pipeline used for training-set augmentation.

    Applies only geometric transforms (safe for multi-band, non-RGB
    satellite imagery): horizontal/vertical flip, 90-degree rotations, and
    diagonal transpose (p = 0.3 for U-Net, U-Net++ and DeepLabV3+,
    0.2 for the other models). ``is_check_shapes=False`` allows the (C, H, W)
    multi-band arrays used by :class:`dataset.ArganiaDataSet`.
    """
    train_transform = [
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.Transpose(p=transpose_p),
    ]
    return A.Compose(train_transform, is_check_shapes=False)


def normalize_image(mean: Sequence[float], std: Sequence[float]) -> transforms.Compose:
    """Build a per-channel z-score normalization transform.

    Args:
        mean: Per-band mean, typically from :func:`calculate_tiff_statistics`.
        std: Per-band standard deviation.
    """
    return transforms.Compose([transforms.Normalize(mean=mean, std=std)])


def normalize_2(array: np.ndarray, min_val: float, max_val: float) -> np.ndarray:
    """Min-max rescale ``array`` into the range ``[min_val, max_val]``."""
    array_min, array_max = array.min(), array.max()
    return ((array - array_min) / (array_max - array_min)) * (max_val - min_val) + min_val


def calculate_tiff_statistics(
    df: pd.DataFrame, band_config: Sequence[int]
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute per-band mean/std over every training image.

    Used to derive the normalization statistics fed into
    :func:`normalize_image`. Statistics should always be computed on the
    training split only and reused (not recomputed) for val/test.

    Args:
        df: DataFrame with an ``image_path`` column.
        band_config: 1-indexed list of raster bands to read (rasterio
            convention), e.g. ``[1, 2, 3, 4]``.

    Returns:
        Tuple of ``(mean, std)`` arrays, one value per band, rounded to 1
        decimal place to match the original notebooks.
    """
    if not isinstance(df, pd.DataFrame):
        df = pd.DataFrame(df)

    image_paths = df["image_path"]
    total_mean = 0
    total_std = 0

    for path in image_paths:
        img = rio.open(path).read(band_config)
        total_mean += img.reshape((img.shape[0], -1)).mean(axis=1)
        total_std += img.reshape((img.shape[0], -1)).std(axis=1)

    average_mean = total_mean / len(image_paths)
    average_std = total_std / len(image_paths)

    return np.round(average_mean, 1), np.round(average_std, 1)
