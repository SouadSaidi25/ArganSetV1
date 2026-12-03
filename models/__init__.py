"""Segmentation model architectures and the ``get_model`` factory.

Each architecture lives in its own module:

- :mod:`models.unet` -- vanilla U-Net (from ``unetmv-fv.ipynb``)
- :mod:`models.unet_nested` -- UNet++ / NestedUNet (from ``unetnested-mv-fv.ipynb``)
- :mod:`models.deeplabv3plus` -- DeepLabV3+ with a from-scratch ResNet-50 (from ``deeplabv3-mv-fv.ipynb``)
- :mod:`models.swin_unet` -- Swin-UNet (from ``swinunet-mv-fv.ipynb``)
- :mod:`models.segformer` -- SegFormer (from ``segformer-mv-fv.ipynb``)
- :mod:`models.cs_transed` -- CS-TransED / CSViT (from ``cs-transed-transunet-fv.ipynb``)
- :mod:`models.trans_unet` -- TransUNet (from ``cs-transed-transunet-fv.ipynb``)

Use :func:`models.registry.get_model` to instantiate any of them by name.
"""

from models.registry import MODEL_NAMES, get_model

__all__ = ["MODEL_NAMES", "get_model"]
