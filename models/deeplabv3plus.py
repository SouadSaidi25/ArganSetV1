
from __future__ import annotations

from typing import List, Optional, Tuple, Type, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


class AtrousConvolution(nn.Module):
    """Dilated (atrous) convolution + BatchNorm + ReLU."""

    def __init__(
        self,
        input_channels: int,
        kernel_size: int,
        pad: int,
        dilation_rate: int,
        output_channels: int = 256,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels=input_channels,
            out_channels=output_channels,
            kernel_size=kernel_size,
            padding=pad,
            dilation=dilation_rate,
            bias=False,
        )
        self.batchnorm = nn.BatchNorm2d(output_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.batchnorm(self.conv(x)))


class ASSP(nn.Module):
    """Atrous Spatial Pyramid Pooling encoder head of DeepLabV3+."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv_1x1 = AtrousConvolution(in_channels, kernel_size=1, pad=0, dilation_rate=1, output_channels=out_channels)
        self.conv_6x6 = AtrousConvolution(in_channels, kernel_size=3, pad=6, dilation_rate=6, output_channels=out_channels)
        self.conv_12x12 = AtrousConvolution(in_channels, kernel_size=3, pad=12, dilation_rate=12, output_channels=out_channels)
        self.conv_18x18 = AtrousConvolution(in_channels, kernel_size=3, pad=18, dilation_rate=18, output_channels=out_channels)
        self.image_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0, dilation=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        self.final_conv = AtrousConvolution(out_channels * 5, kernel_size=1, pad=0, dilation_rate=1, output_channels=out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_1x1 = self.conv_1x1(x)
        x_6x6 = self.conv_6x6(x)
        x_12x12 = self.conv_12x12(x)
        x_18x18 = self.conv_18x18(x)
        img_pool_opt = self.image_pool(x)
        img_pool_opt = F.interpolate(
            img_pool_opt, size=x_18x18.size()[2:], mode="bilinear", align_corners=True
        )
        concat = torch.cat((x_1x1, x_6x6, x_12x12, x_18x18, img_pool_opt), dim=1)
        return self.final_conv(concat)


class Bottleneck(nn.Module):
    """ResNet-50/101/152 bottleneck residual block (expansion factor 4)."""

    expansion = 4

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        i_downsample: Optional[nn.Module] = None,
        stride: int = 1,
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0)
        self.batch_norm1 = nn.BatchNorm2d(out_channels)

        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=stride, padding=1)
        self.batch_norm2 = nn.BatchNorm2d(out_channels)

        self.conv3 = nn.Conv2d(out_channels, out_channels * self.expansion, kernel_size=1, stride=1, padding=0)
        self.batch_norm3 = nn.BatchNorm2d(out_channels * self.expansion)

        self.i_downsample = i_downsample
        self.stride = stride
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x.clone()
        x = self.relu(self.batch_norm1(self.conv1(x)))
        x = self.relu(self.batch_norm2(self.conv2(x)))
        x = self.batch_norm3(self.conv3(x))

        if self.i_downsample is not None:
            identity = self.i_downsample(identity)
        x = x + identity
        return self.relu(x)


class Block(nn.Module):
    """ResNet-18/34 basic residual block (expansion factor 1). Unused by
    the default ResNet-50 backbone but kept for parity with the source
    notebook, which defines it as a reusable building block."""

    expansion = 1

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        i_downsample: Optional[nn.Module] = None,
        stride: int = 1,
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, stride=stride, bias=False)
        self.batch_norm1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, stride=1, bias=False)
        self.batch_norm2 = nn.BatchNorm2d(out_channels)
        self.i_downsample = i_downsample
        self.stride = stride
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x.clone()
        x = self.relu(self.batch_norm1(self.conv1(x)))
        x = self.batch_norm2(self.conv2(x))
        if self.i_downsample is not None:
            identity = self.i_downsample(identity)
        x = x + identity
        return self.relu(x)


class ResNet(nn.Module):
    """ResNet encoder built from scratch to accept an arbitrary band count."""

    def __init__(
        self,
        res_block: Type[Union[Bottleneck, Block]],
        layer_list: List[int],
        num_channels: int = 4,
    ) -> None:
        super().__init__()
        self.in_channels = 64

        self.conv1 = nn.Conv2d(num_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.batch_norm1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU()
        self.max_pool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.layer1 = self._make_layer(res_block, layer_list[0], planes=64)
        self.layer2 = self._make_layer(res_block, layer_list[1], planes=128, stride=2)
        self.layer3 = self._make_layer(res_block, layer_list[2], planes=256, stride=2)
        self.layer4 = self._make_layer(res_block, layer_list[3], planes=512, stride=2)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.relu(self.batch_norm1(self.conv1(x)))
        x = self.max_pool(x)

        x = self.layer1(x)
        low_level_features = x  # saved for the decoder's skip connection

        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        return x, low_level_features

    def _make_layer(
        self,
        res_block: Type[Union[Bottleneck, Block]],
        blocks: int,
        planes: int,
        stride: int = 1,
    ) -> nn.Sequential:
        ii_downsample = None
        layers = []

        if stride != 1 or self.in_channels != planes * res_block.expansion:
            ii_downsample = nn.Sequential(
                nn.Conv2d(self.in_channels, planes * res_block.expansion, kernel_size=1, stride=stride),
                nn.BatchNorm2d(planes * res_block.expansion),
            )

        layers.append(res_block(self.in_channels, planes, i_downsample=ii_downsample, stride=stride))
        self.in_channels = planes * res_block.expansion

        for _ in range(blocks - 1):
            layers.append(res_block(self.in_channels, planes))

        return nn.Sequential(*layers)


class DeepLabV3Plus(nn.Module):
    """DeepLabV3+ with a ResNet-50 backbone, for 128x128xN -> 128x128x1 masks.

    Args:
        num_classes: Number of output classes (1 for binary segmentation).
        num_channels: Number of input raster bands (4 for the Argan dataset).
    """

    def __init__(self, num_classes: int = 1, num_channels: int = 4) -> None:
        super().__init__()

        self.resnet = ResNet(Bottleneck, [3, 4, 6, 3], num_channels=num_channels)
        self.aspp = ASSP(in_channels=2048, out_channels=256)

        self.low_level_conv = nn.Sequential(
            nn.Conv2d(256, 48, kernel_size=1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
        )

        self.decoder = nn.Sequential(
            nn.Conv2d(304, 256, kernel_size=3, padding=1, bias=False),  # 256 + 48 = 304
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, num_classes, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_shape = x.shape[-2:]

        x, low_level_features = self.resnet(x)
        x = self.aspp(x)
        x = F.interpolate(x, size=low_level_features.shape[2:], mode="bilinear", align_corners=True)

        low_level_features = self.low_level_conv(low_level_features)
        x = torch.cat([x, low_level_features], dim=1)
        x = self.decoder(x)

        return F.interpolate(x, size=input_shape, mode="bilinear", align_corners=True)
