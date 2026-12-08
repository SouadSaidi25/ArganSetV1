"""Plotting helpers: dataset previews (bands 1-3 = RGB), training curves and prediction overlays."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Optional, Sequence, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio as rio
import torch
import torch.nn as nn


def _save_or_show(save_path: Optional[Union[str, Path]]) -> None:
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, bbox_inches="tight", dpi=150)
        plt.close()
    else:
        plt.show()


def display_images_and_masks(
    df: pd.DataFrame, n_samples: int = 10, save_path: Optional[Union[str, Path]] = None
) -> None:
    """Display RGB previews (bands 1-3) next to their ground-truth masks.

    Args:
        df: DataFrame with ``image_path`` and ``mask_path`` columns.
        n_samples: Number of rows to preview.
        save_path: If given, save the last figure instead of showing it.
    """
    for _, row in df.head(n_samples).iterrows():
        image_path, mask_path = row["image_path"], row["mask_path"]

        with rio.open(image_path) as src:
            image = src.read([1, 2, 3])
            image = np.moveaxis(image, 0, -1)

        with rio.open(mask_path) as src:
            mask = src.read(1)

        if image.dtype != np.uint8:
            image = (255 * (image - np.min(image)) / (np.max(image) - np.min(image))).astype(
                np.uint8
            )

        fig, axes = plt.subplots(1, 2, figsize=(7, 6))
        axes[0].imshow(image)
        axes[0].set_title("RGB Image")
        axes[0].axis("off")

        axes[1].imshow(mask, cmap="gray")
        axes[1].set_title("Mask")
        axes[1].axis("off")

        _save_or_show(save_path)


def _normalize_band(band: np.ndarray) -> np.ndarray:
    """Percentile-stretch a single band into ``[0, 1]`` for display."""
    lo, hi = np.percentile(band[band > 0], (2, 98)) if band.max() > 0 else (0, 1)
    return np.clip((band - lo) / (hi - lo + 1e-8), 0, 1)


def visualize_random_preds(
    n_samples: int,
    df: pd.DataFrame,
    model: nn.Module,
    normalize=None,
    seed: int = 42,
    threshold: float = 0.5,
    save_path: Optional[Union[str, Path]] = None,
) -> None:
    """Plot original image / prediction / ground truth / TP-FP-FN overlay.

    Moves ``model`` to CPU for inference (predictions are for visual inspection only).

    Args:
        n_samples: Number of random samples to visualize.
        df: DataFrame with ``image_path``/``mask_path`` columns (typically
            the test split).
        model: Trained segmentation model returning raw logits.
        normalize: Optional normalization transform applied to the image
            tensor before inference (e.g. from
            :func:`utils.transforms.normalize_image`).
        seed: Random seed controlling which samples are drawn.
        threshold: Sigmoid probability threshold for binarizing predictions.
        save_path: If given, save the figure instead of showing it.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    random_samples = random.sample(range(len(df)), n_samples)
    random_samples.sort()

    columns = 4  # Original | Prediction | Ground Truth | Overlay
    rows = n_samples
    plt.figure(figsize=(14, 4 * rows))

    model.eval()
    model.to("cpu")

    for index, sample in enumerate(random_samples):
        with rio.open(df["image_path"].iloc[sample]) as src:
            image = src.read(out_dtype="float32")  # (C, H, W)

        with rio.open(df["mask_path"].iloc[sample]) as src:
            mask = src.read(1).astype(np.float32)  # (H, W)
        if mask.max() > 1:
            mask = mask / 255.0
        mask = np.round(mask)

        rgb = np.stack(
            [
                _normalize_band(image[0]),  # band 1 = Red
                _normalize_band(image[1]),  # band 2 = Green
                _normalize_band(image[2]),  # band 3 = Blue
            ],
            axis=-1,
        )

        img_tensor = torch.from_numpy(image).float()
        if normalize:
            img_tensor = normalize(img_tensor)
        img_tensor = img_tensor.unsqueeze(0)  # (1, C, H, W)

        with torch.no_grad():
            seg_out = model(img_tensor)
            seg_out = torch.sigmoid(seg_out)
            seg_out = (seg_out > threshold).float()
            seg_out = seg_out.squeeze().numpy()  # (H, W)

        overlay = rgb.copy()
        tp = (seg_out == 1) & (mask == 1)
        fp = (seg_out == 1) & (mask == 0)
        fn = (seg_out == 0) & (mask == 1)

        overlay[tp] = [0, 1, 0]  # green = correctly segmented
        overlay[fn] = [1, 0, 0]  # red   = missed tree (false negative)
        overlay[fp] = [0, 0, 1]  # blue  = false alarm (false positive)

        titles = ["Original Image", "Prediction", "Ground Truth", "Overlay"]
        imgs = [rgb, seg_out, mask, overlay]
        cmaps = [None, "gray", "gray", None]

        for col, (title, img, cmap) in enumerate(zip(titles, imgs, cmaps)):
            plt.subplot(rows, columns, index * columns + col + 1)
            plt.imshow(img, cmap=cmap)
            plt.title(title, fontsize=9)
            plt.axis("off")

    plt.tight_layout()
    _save_or_show(save_path)


def plot_statistics(
    save_dir: Optional[Union[str, Path]] = None, **statistic_lists: Sequence
) -> None:
    """Plot train-vs-validation curves for each named metric.

    Args:
        save_dir: If given, save each figure as ``{save_dir}/{name}.png``
            instead of showing it.
        **statistic_lists: Each keyword maps a metric name (e.g.
            ``"loss_statistic"``) to a ``[train_values, val_values]`` pair.
    """
    for name, statistic_list in statistic_lists.items():
        plt.figure(figsize=(12, 5))
        label_name = name.split("_")[0]
        plt.plot(statistic_list[0], label=f"Training {label_name}", color="royalblue")
        plt.plot(statistic_list[1], label=f"Validation {label_name}", color="darkorange")
        plt.title(name.replace("_", " ").title(), fontsize=16)
        plt.xlabel("Epoch")
        plt.ylabel(label_name)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        save_path = f"{save_dir}/{name}.png" if save_dir is not None else None
        _save_or_show(save_path)
