

from __future__ import annotations

import torch
import torch.nn as nn
import torchvision.transforms.functional as TF


class DoubleConvolution(nn.Module):
    """Two 3x3 convolutions, each followed by BatchNorm + ReLU."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()

        self.first = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.act1 = nn.ReLU()

        self.second = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.act2 = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.first(x)
        x = self.bn1(x)
        x = self.act1(x)
        x = self.second(x)
        x = self.bn2(x)
        return self.act2(x)


class DownSample(nn.Module):
    """2x2 max-pool followed by dropout."""

    def __init__(self) -> None:
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(x)
        return self.dropout(x)


class UpSample(nn.Module):
    """2x2 transposed convolution for decoder upsampling."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.up(x)


class CropAndConcat(nn.Module):
    """Center-crop the encoder skip connection to match decoder size, then concat."""

    def forward(self, x: torch.Tensor, contracting_x: torch.Tensor) -> torch.Tensor:
        contracting_x = TF.center_crop(contracting_x, [x.shape[2], x.shape[3]])
        return torch.cat([x, contracting_x], dim=1)


class UNet(nn.Module):
    """Standard 4-level U-Net (Ronneberger et al., 2015) with dropout in the decoder.

    Args:
        in_channels: Number of input raster bands (4 for the Argan dataset).
        out_channels: Number of output classes (1 for binary segmentation;
            returns raw logits, apply sigmoid externally).
    """

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()

        self.down_conv = nn.ModuleList(
            [
                DoubleConvolution(i, o)
                for i, o in [(in_channels, 64), (64, 128), (128, 256), (256, 512)]
            ]
        )
        self.down_sample = nn.ModuleList([DownSample() for _ in range(4)])

        self.middle_conv = DoubleConvolution(512, 1024)

        self.up_sample = nn.ModuleList(
            [UpSample(i, o) for i, o in [(1024, 512), (512, 256), (256, 128), (128, 64)]]
        )
        self.up_conv = nn.ModuleList(
            [
                DoubleConvolution(i, o)
                for i, o in [(1024, 512), (512, 256), (256, 128), (128, 64)]
            ]
        )
        self.concat = nn.ModuleList([CropAndConcat() for _ in range(4)])

        self.final_conv = nn.Conv2d(64, out_channels, kernel_size=1)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pass_through = []
        for i in range(len(self.down_conv)):
            x = self.down_conv[i](x)
            pass_through.append(x)
            x = self.down_sample[i](x)

        x = self.middle_conv(x)

        for i in range(len(self.up_conv)):
            x = self.up_sample[i](x)
            x = self.concat[i](x, pass_through.pop())
            x = self.dropout(x)
            x = self.up_conv[i](x)

        return self.final_conv(x)
