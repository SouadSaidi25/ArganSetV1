"""Model factory: instantiate any supported architecture by name.

``train.py`` and ``evaluate.py`` select an architecture with ``--model <name>``.
"""

from __future__ import annotations

import torch.nn as nn

from models.cs_transed import CSViT
from models.deeplabv3plus import DeepLabV3Plus
from models.segformer import SegFormer
from models.swin_unet import create_swin_unet
from models.trans_unet import TransUNet
from models.unet import UNet
from models.unet_nested import NestedUNet

MODEL_NAMES = (
    "unet",
    "unet_nested",
    "deeplabv3plus",
    "swin_unet",
    "segformer",
    "cs_transed",
    "trans_unet",
)


def get_model(
    name: str,
    in_channels: int = 4,
    num_classes: int = 1,
    image_size: int = 128,
    **kwargs,
) -> nn.Module:
    """Instantiate a segmentation model by name.

    Args:
        name: One of :data:`MODEL_NAMES`.
        in_channels: Number of input raster bands.
        num_classes: Number of output classes (1 for binary segmentation).
        image_size: Input height/width in pixels. Only used by
            ``"trans_unet"``, which needs it to size its ViT bottleneck.
        **kwargs: Extra architecture-specific overrides (e.g.
            ``variant="B2"`` for ``"segformer"``, or
            ``deep_supervision=True`` for ``"unet_nested"``).

    Returns:
        An instantiated ``nn.Module``.

    Raises:
        ValueError: If ``name`` is not a recognized model.
    """
    key = name.lower()

    if key == "unet":
        return UNet(in_channels=in_channels, out_channels=num_classes, **kwargs)

    if key == "unet_nested":
        return NestedUNet(num_classes=num_classes, input_channels=in_channels, **kwargs)

    if key == "deeplabv3plus":
        aspp_rates = kwargs.pop("aspp_rates", None)
        model = DeepLabV3Plus(num_classes=num_classes, num_channels=in_channels, **kwargs)
        if aspp_rates is not None:
            for name, r in zip(["conv_6x6", "conv_12x12", "conv_18x18"], aspp_rates):
                conv = getattr(model.aspp, name).conv
                conv.dilation, conv.padding = (r, r), (r, r)
        return model

    if key == "swin_unet":
        return create_swin_unet(num_classes=num_classes, in_channels=in_channels, **kwargs)

    if key == "segformer":
        variant = kwargs.pop("variant", "B1")  # B1 matches the notebook's trained config
        return SegFormer(num_classes=num_classes, variant=variant, in_channels=in_channels, **kwargs)

    if key == "cs_transed":
        return CSViT(in_channels=in_channels, n_classes=num_classes, **kwargs)

    if key == "trans_unet":
        defaults = dict(out_channels=64, head_num=8, mlp_dim=512, block_num=6, patch_dim=16)
        defaults.update(kwargs)
        return TransUNet(
            img_dim=image_size, in_channels=in_channels, class_num=num_classes, **defaults
        )

    raise ValueError(f"Unknown model '{name}'. Available: {MODEL_NAMES}")
