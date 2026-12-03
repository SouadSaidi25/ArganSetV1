
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResConvBlock(nn.Module):

    def __init__(self, in_channels: int, out_channels: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.drop = nn.Dropout2d(dropout)
        self.skip = (
            nn.Conv2d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.skip(x)
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.drop(x)
        x = self.bn2(self.conv2(x))
        return F.relu(x + residual)


class TransformerEncoder(nn.Module):
    """Single pre-norm transformer encoder block (MHSA + MLP, both residual)."""

    def __init__(self, dim: int, num_heads: int = 4, mlp_dim: int = None) -> None:
        super().__init__()
        mlp_dim = mlp_dim or dim * 2
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_dim),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(mlp_dim, dim),
            nn.Dropout(0.1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = self.norm1(x)
        attn, _ = self.attn(x_norm, x_norm, x_norm)
        x = x + attn
        return x + self.mlp(self.norm2(x))


class MobileViTBlock(nn.Module):
    """MobileViT-style block: local patch-folding + global transformer."""

    def __init__(self, in_channels: int, dim: int, patch_size: int = 2, num_layers: int = 1) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.proj_in = nn.Conv2d(in_channels, dim, 3, padding=1)
        self.transformers = nn.Sequential(*[TransformerEncoder(dim) for _ in range(num_layers)])
        self.proj_out = nn.Conv2d(dim, in_channels, 1)
        self.norm = nn.BatchNorm2d(in_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        x_proj = self.proj_in(x)

        p = self.patch_size
        x_p = x_proj.unfold(2, p, p).unfold(3, p, p)
        Hp, Wp = x_p.shape[2], x_p.shape[3]
        dim = x_proj.shape[1]
        x_p = x_p.contiguous().view(B, dim, Hp * Wp, p * p)
        x_p = x_p.permute(0, 2, 3, 1).contiguous().view(B * Hp * Wp, p * p, dim)

        x_t = self.transformers(x_p)

        x_t = x_t.view(B, Hp * Wp, p * p, dim).permute(0, 3, 1, 2)
        x_t = x_t.contiguous().view(B, dim, Hp, Wp, p, p)
        x_t = x_t.permute(0, 1, 2, 4, 3, 5).contiguous().view(B, dim, Hp * p, Wp * p)

        if x_t.shape[2] != H or x_t.shape[3] != W:
            x_t = F.interpolate(x_t, size=(H, W), mode="bilinear", align_corners=False)

        out = self.proj_out(x_t)
        return F.relu(self.norm(out + x))


class DownBlock(nn.Module):
    """Encoder stage: dual ResConv branches (one passed through MobileViT) fused, then pooled."""

    def __init__(self, in_channels: int, out_channels: int, num_layers: int = 1) -> None:
        super().__init__()
        self.res1 = ResConvBlock(in_channels, out_channels)
        self.vit = MobileViTBlock(out_channels, out_channels, num_layers=num_layers)
        self.res2 = ResConvBlock(in_channels, out_channels)
        self.fuse = nn.Conv2d(out_channels * 2, out_channels, 1)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        f1 = self.vit(self.res1(x))
        f2 = self.res2(x)
        feat = self.fuse(torch.cat([f1, f2], dim=1))
        return feat, self.pool(feat)


class UpBlock(nn.Module):
    """Decoder stage: transposed-conv upsample, skip concat, ResConv."""

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, out_channels, 2, stride=2)
        self.conv = ResConvBlock(out_channels + skip_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        if x.shape != skip.shape:
            x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class CSViT(nn.Module):
    """CS-TransED (CSViT): Convolutional-Spatial Vision Transformer U-Net.

    Args:
        in_channels: Number of input raster bands (4 for the Argan dataset).
        n_classes: Number of output classes (1 for binary segmentation).
    """

    def __init__(self, in_channels: int = 4, n_classes: int = 1) -> None:
        super().__init__()
        self.enc1 = DownBlock(in_channels, 16, num_layers=1)
        self.enc2 = DownBlock(16, 32, num_layers=2)
        self.enc3 = DownBlock(32, 64, num_layers=3)
        self.enc4 = DownBlock(64, 128, num_layers=4)

        self.bottleneck = ResConvBlock(128, 256)

        self.dec4 = UpBlock(256, 128, 128)
        self.dec3 = UpBlock(128, 64, 64)
        self.dec2 = UpBlock(64, 32, 32)
        self.dec1 = UpBlock(32, 16, 16)

        self.out_conv = nn.Conv2d(16, n_classes, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s1, p1 = self.enc1(x)
        s2, p2 = self.enc2(p1)
        s3, p3 = self.enc3(p2)
        s4, p4 = self.enc4(p3)

        b = self.bottleneck(p4)

        d4 = self.dec4(b, s4)
        d3 = self.dec3(d4, s3)
        d2 = self.dec2(d3, s2)
        d1 = self.dec1(d2, s1)

        return self.out_conv(d1)
