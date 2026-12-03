"""ArganSet dataset, image/mask pairing and DataLoaders.

Expected layout (the full dataset or the sample shipped with this repository)::

    train/images/*.tif   train/masks/*.tif
    val/images/*.tif     val/masks/*.tif
    test/images/*.tif    test/masks/*.tif

Images are 128 x 128 GeoTIFFs with 4 bands (1 = R, 2 = G, 3 = B, 4 = NIR); masks are binary
(1 = argan canopy). Images and masks are paired by their file number (image_0001 <-> mask_0001).
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import rasterio as rio
import torch
from torch.utils.data import DataLoader, Dataset


def _natural_sort_key(filename: str):
    """Sort key that orders filenames numerically (e.g. ``img2`` before ``img10``)."""
    return [int(token) if token.isdigit() else token for token in re.split(r"(\d+)", filename)]


def make_df(img_dir: Union[str, Path], mask_dir: Union[str, Path]) -> pd.DataFrame:
    """Pair every image in ``img_dir`` with its mask in ``mask_dir`` by sorted filename order.

    Args:
        img_dir: Directory of ``.tif`` images.
        mask_dir: Directory of ``.tif`` masks.

    Returns:
        DataFrame with ``image_path`` and ``mask_path`` columns.

    Raises:
        AssertionError: If the number of images and masks differ.
    """
    imgs = sorted([f for f in os.listdir(img_dir) if f.endswith(".tif")], key=_natural_sort_key)
    masks = sorted([f for f in os.listdir(mask_dir) if f.endswith(".tif")], key=_natural_sort_key)
    assert len(imgs) == len(masks), f"Mismatch: {len(imgs)} images vs {len(masks)} masks in {img_dir}"
    return pd.DataFrame(
        {
            "image_path": [os.path.join(img_dir, f) for f in imgs],
            "mask_path": [os.path.join(mask_dir, f) for f in masks],
        }
    )


class ArganiaDataSet(Dataset):
    """Loads a multi-band GeoTIFF image and its binary mask as tensors.

    Args:
        df: DataFrame with ``image_path`` and ``mask_path`` columns.
        band_config: 1-indexed raster bands to read, e.g. ``[1, 2, 3, 4]``.
        transform: Optional Albumentations pipeline applied jointly to the
            image and mask (e.g. from
            :func:`utils.transforms.get_training_transformation`).
        normalize: Optional torchvision transform applied to the image
            tensor after augmentation (e.g. from
            :func:`utils.transforms.normalize_image`).
    """

    def __init__(
        self,
        df: pd.DataFrame,
        band_config: Sequence[int],
        transform=None,
        normalize=None,
    ) -> None:
        self.df = df
        self.band_config = band_config
        self.transform = transform
        self.normalize = normalize

    def __len__(self) -> int:
        return len(self.df)

    def __str__(self) -> str:
        return "<ArganiaDataSet class>"

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        with rio.open(self.df["image_path"].iloc[index]) as src:
            image = src.read(self.band_config, out_dtype="float32")  # (C, H, W)

        with rio.open(self.df["mask_path"].iloc[index]) as src:
            mask = src.read(1).astype(np.float32)  # (H, W)
            mask = np.expand_dims(mask, axis=0)  # (1, H, W)

        if mask.max() > 1:
            mask = mask / 255.0  # handles 0/255-encoded masks
        mask = np.round(mask)  # ensure clean binary labels

        if self.transform:
            augmented = self.transform(
                image=image.transpose(1, 2, 0),  # (H, W, C) for Albumentations
                mask=mask.transpose(1, 2, 0),  # (H, W, 1)
            )
            image = augmented["image"].transpose(2, 0, 1).astype(np.float32)
            mask = augmented["mask"].transpose(2, 0, 1).astype(np.float32)

        image = torch.from_numpy(image).float()
        mask = torch.from_numpy(mask).float()

        if self.normalize:
            image = self.normalize(image)

        return image, mask


def load_split_dataframes(base_dir: Union[str, Path]) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build train/val/test dataframes from the standard ArganSet_V1 layout.

    Args:
        base_dir: Path to the dataset root (containing ``train/``, ``val/``,
            ``test/`` subdirectories).

    Returns:
        Tuple of ``(train_df, val_df, test_df)``.
    """
    base_dir = Path(base_dir)
    train_df = make_df(base_dir / "train" / "images", base_dir / "train" / "masks")
    val_df = make_df(base_dir / "val" / "images", base_dir / "val" / "masks")
    test_df = make_df(base_dir / "test" / "images", base_dir / "test" / "masks")
    return train_df, val_df, test_df


def build_dataloaders(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    band_config: Sequence[int],
    mean: Sequence[float],
    std: Sequence[float],
    train_batch_size: int = 32,
    eval_batch_size: int = 64,
    num_workers: int = 2,
    train_transform=None,
    transpose_p: float = 0.2,
    seed: Optional[int] = None,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    
    from utils.transforms import get_training_transformation, normalize_image

    if train_transform is None:
        train_transform = get_training_transformation(transpose_p=transpose_p)
    normalize = normalize_image(mean=mean, std=std)

    train_dataset = ArganiaDataSet(df=train_df, band_config=band_config, transform=train_transform, normalize=normalize)
    val_dataset = ArganiaDataSet(df=val_df, band_config=band_config, normalize=normalize)
    test_dataset = ArganiaDataSet(df=test_df, band_config=band_config, normalize=normalize)

    generator = torch.Generator()
    if seed is not None:
        generator.manual_seed(seed)
    train_dataloader = DataLoader(
        train_dataset, batch_size=train_batch_size, shuffle=True, num_workers=num_workers, drop_last=True,
        generator=generator,
    )
    val_dataloader = DataLoader(
        val_dataset, batch_size=eval_batch_size, shuffle=False, num_workers=num_workers, drop_last=False
    )
    test_dataloader = DataLoader(
        test_dataset, batch_size=eval_batch_size, shuffle=False, num_workers=num_workers, drop_last=False
    )

    return train_dataloader, val_dataloader, test_dataloader
