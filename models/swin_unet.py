

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class SwinEmbedding(nn.Module):
    """Patchify the input image into a sequence of linear embeddings."""

    def __init__(self, patch_size: int = 4, emb_size: int = 96, in_channels: int = 4) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.emb_size = emb_size
        self.linear_embedding = nn.Conv2d(in_channels, emb_size, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.linear_embedding(x)
        return rearrange(x, "b c h w -> b (h w) c")


class PatchMerging(nn.Module):
    """Downsample by merging 2x2 neighboring patches (encoder transition)."""

    def __init__(self, emb_size: int) -> None:
        super().__init__()
        self.linear = nn.Linear(4 * emb_size, 2 * emb_size)
        self.norm = nn.LayerNorm(4 * emb_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, C = x.shape
        H = W = int(np.sqrt(L))
        assert H * W == L, f"Input length {L} is not a perfect square"
        assert H % 2 == 0 and W % 2 == 0, f"Height {H} and width {W} must be even"

        x = rearrange(x, "b (h w) c -> b h w c", h=H, w=W)
        x = rearrange(x, "b (h s1) (w s2) c -> b (h w) (s1 s2 c)", s1=2, s2=2)

        x = self.norm(x)
        return self.linear(x)


class PatchExpanding(nn.Module):
    """Upsample by expanding each patch into a 2x2 block (decoder transition)."""

    def __init__(self, emb_size: int, scale_factor: int = 2) -> None:
        super().__init__()
        self.scale_factor = scale_factor
        self.linear = nn.Linear(emb_size, (scale_factor**2) * (emb_size // scale_factor))
        self.norm = nn.LayerNorm(emb_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, C = x.shape
        H = W = int(np.sqrt(L))

        x = self.norm(x)
        x = self.linear(x)

        x = rearrange(
            x, "b (h w) (s1 s2 c) -> b (h s1) (w s2) c",
            h=H, w=W, s1=self.scale_factor, s2=self.scale_factor,
        )
        return rearrange(x, "b h w c -> b (h w) c")


class ShiftedWindowMSA(nn.Module):
    """Window-based multi-head self-attention, with optional cyclic shift.

    Window size is dynamically reduced (to the largest divisor of H/W not
    exceeding the configured size) for feature maps smaller than the
    configured window, which matters for the deepest encoder/decoder stages.
    """

    def __init__(self, emb_size: int, num_heads: int, window_size: int = 8, shifted: bool = True) -> None:
        super().__init__()
        self.emb_size = emb_size
        self.num_heads = num_heads
        self.window_size = window_size
        self.shifted = shifted
        self.head_dim = emb_size // num_heads

        assert emb_size % num_heads == 0, "emb_size must be divisible by num_heads"

        self.qkv = nn.Linear(emb_size, 3 * emb_size)
        self.proj = nn.Linear(emb_size, emb_size)

        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size - 1) * (2 * window_size - 1), num_heads)
        )

        coords_h = torch.arange(window_size)
        coords_w = torch.arange(window_size)
        coords = torch.stack(torch.meshgrid([coords_h, coords_w], indexing="ij"))
        coords_flatten = torch.flatten(coords, 1)
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()
        relative_coords[:, :, 0] += window_size - 1
        relative_coords[:, :, 1] += window_size - 1
        relative_coords[:, :, 0] *= 2 * window_size - 1
        relative_position_index = relative_coords.sum(-1)
        self.register_buffer("relative_position_index", relative_position_index)

        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, C = x.shape
        H = W = int(np.sqrt(L))
        assert H * W == L, f"Input length {L} is not a perfect square"

        effective_window_size = min(self.window_size, H, W)
        if effective_window_size != self.window_size:
            for ws in range(min(self.window_size, H), 0, -1):
                if H % ws == 0 and W % ws == 0:
                    effective_window_size = ws
                    break

        qkv = self.qkv(x)
        qkv = rearrange(qkv, "b l (qkv h d) -> qkv b l h d", qkv=3, h=self.num_heads, d=self.head_dim)
        q, k, v = qkv[0], qkv[1], qkv[2]

        q = rearrange(q, "b (h w) nh d -> b h w nh d", h=H, w=W)
        k = rearrange(k, "b (h w) nh d -> b h w nh d", h=H, w=W)
        v = rearrange(v, "b (h w) nh d -> b h w nh d", h=H, w=W)

        if self.shifted and effective_window_size > 1:
            shift_size = effective_window_size // 2
            q = torch.roll(q, shifts=(-shift_size, -shift_size), dims=(1, 2))
            k = torch.roll(k, shifts=(-shift_size, -shift_size), dims=(1, 2))
            v = torch.roll(v, shifts=(-shift_size, -shift_size), dims=(1, 2))

        q = rearrange(q, "b (nH ws1) (nW ws2) nh d -> (b nH nW) (ws1 ws2) nh d", ws1=effective_window_size, ws2=effective_window_size)
        k = rearrange(k, "b (nH ws1) (nW ws2) nh d -> (b nH nW) (ws1 ws2) nh d", ws1=effective_window_size, ws2=effective_window_size)
        v = rearrange(v, "b (nH ws1) (nW ws2) nh d -> (b nH nW) (ws1 ws2) nh d", ws1=effective_window_size, ws2=effective_window_size)

        scale = self.head_dim**-0.5
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        attn = (q @ k.transpose(-2, -1)) * scale

        if effective_window_size == self.window_size:
            relative_position_bias = self.relative_position_bias_table[
                self.relative_position_index.view(-1)
            ].view(effective_window_size * effective_window_size, effective_window_size * effective_window_size, -1)
            relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()
            attn = attn + relative_position_bias.unsqueeze(0)

        if self.shifted and effective_window_size > 1:
            nW = (H // effective_window_size) * (W // effective_window_size)
            shift_size = effective_window_size // 2

            img_mask = torch.zeros((1, H, W, 1), device=x.device)
            h_slices = (
                slice(0, -effective_window_size),
                slice(-effective_window_size, -shift_size),
                slice(-shift_size, None),
            )
            w_slices = (
                slice(0, -effective_window_size),
                slice(-effective_window_size, -shift_size),
                slice(-shift_size, None),
            )

            cnt = 0
            for h in h_slices:
                for w in w_slices:
                    img_mask[:, h, w, :] = cnt
                    cnt += 1

            mask_windows = rearrange(
                img_mask, "1 (nH ws1) (nW ws2) 1 -> (nH nW) (ws1 ws2)",
                ws1=effective_window_size, ws2=effective_window_size,
            )
            attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
            attn_mask = attn_mask.masked_fill(attn_mask != 0, float("-inf")).masked_fill(attn_mask == 0, float(0.0))

            attn_mask = attn_mask.unsqueeze(1).expand(-1, self.num_heads, -1, -1)
            num_batches = attn.shape[0] // nW
            attn_mask = attn_mask.repeat(num_batches, 1, 1, 1)

            attn = attn + attn_mask

        attn = F.softmax(attn, dim=-1)
        out = attn @ v

        out = out.transpose(1, 2)
        nH = H // effective_window_size
        nW = W // effective_window_size
        out = rearrange(
            out, "(b nH nW) (ws1 ws2) nh d -> b (nH ws1) (nW ws2) nh d",
            b=B, nH=nH, nW=nW, ws1=effective_window_size, ws2=effective_window_size,
        )

        if self.shifted and effective_window_size > 1:
            shift_size = effective_window_size // 2
            out = torch.roll(out, shifts=(shift_size, shift_size), dims=(1, 2))

        out = rearrange(out, "b h w nh d -> b (h w) (nh d)")
        return self.proj(out)


class MLP(nn.Module):
    """Feed-forward block (Linear -> GELU -> Dropout -> Linear -> Dropout)."""

    def __init__(self, emb_size: int, mlp_ratio: float = 4.0, dropout: float = 0.0) -> None:
        super().__init__()
        hidden_size = int(emb_size * mlp_ratio)
        self.fc1 = nn.Linear(emb_size, hidden_size)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_size, emb_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.dropout(self.act(self.fc1(x)))
        return self.dropout(self.fc2(x))


class SwinBlock(nn.Module):
    """One Swin Transformer block: (shifted) window attention + MLP, both with residual + pre-norm."""

    def __init__(
        self,
        emb_size: int,
        num_heads: int,
        window_size: int = 8,
        shift_window: bool = False,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(emb_size)
        self.attn = ShiftedWindowMSA(emb_size, num_heads, window_size, shifted=shift_window)
        self.norm2 = nn.LayerNorm(emb_size)
        self.mlp = MLP(emb_size, mlp_ratio, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class SwinStage(nn.Module):
    """A stack of Swin blocks, alternating regular and shifted-window attention."""

    def __init__(
        self,
        emb_size: int,
        num_heads: int,
        num_blocks: int,
        window_size: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            [
                SwinBlock(
                    emb_size=emb_size, num_heads=num_heads, window_size=window_size,
                    shift_window=(i % 2 == 1), mlp_ratio=mlp_ratio, dropout=dropout,
                )
                for i in range(num_blocks)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = block(x)
        return x


class SwinUNet(nn.Module):
    """Swin-UNet: hierarchical Swin Transformer encoder/decoder for segmentation.

    Args:
        in_channels: Number of input raster bands.
        num_classes: Number of output classes.
        patch_size: Initial patch embedding size.
        embed_dim: Base embedding dimension (doubled at each encoder stage).
        depths: Number of Swin blocks per stage.
        num_heads: Number of attention heads per stage.
        window_size: Local attention window size.
        mlp_ratio: MLP hidden-dim expansion ratio.
        dropout: Dropout used inside the MLP blocks.
    """

    def __init__(
        self,
        in_channels: int = 4,
        num_classes: int = 1,
        patch_size: int = 4,
        embed_dim: int = 96,
        depths=(2, 2, 6, 2),
        num_heads=(3, 6, 12, 24),
        window_size: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()

        self.num_classes = num_classes
        self.num_layers = len(depths)

        self.patch_embed = SwinEmbedding(patch_size, embed_dim, in_channels)

        self.encoder_stages = nn.ModuleList()
        self.downsample_layers = nn.ModuleList()

        for i in range(self.num_layers):
            stage = SwinStage(
                emb_size=embed_dim * (2**i), num_heads=num_heads[i], num_blocks=depths[i],
                window_size=window_size, mlp_ratio=mlp_ratio, dropout=dropout,
            )
            self.encoder_stages.append(stage)

            if i < self.num_layers - 1:
                self.downsample_layers.append(PatchMerging(embed_dim * (2**i)))

        self.decoder_stages = nn.ModuleList()
        self.upsample_layers = nn.ModuleList()
        self.skip_connections = nn.ModuleList()

        for i in range(self.num_layers - 2, -1, -1):
            self.upsample_layers.append(PatchExpanding(embed_dim * (2 ** (i + 1)), scale_factor=2))
            self.skip_connections.append(nn.Linear(2 * embed_dim * (2**i), embed_dim * (2**i)))
            self.decoder_stages.append(
                SwinStage(
                    emb_size=embed_dim * (2**i), num_heads=num_heads[i], num_blocks=depths[i],
                    window_size=window_size, mlp_ratio=mlp_ratio, dropout=dropout,
                )
            )

        self.final_upsample = nn.Sequential(
            nn.ConvTranspose2d(embed_dim, embed_dim // 2, kernel_size=2, stride=2),
            nn.BatchNorm2d(embed_dim // 2),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(embed_dim // 2, embed_dim // 4, kernel_size=2, stride=2),
            nn.BatchNorm2d(embed_dim // 4),
            nn.ReLU(inplace=True),
        )
        self.final_conv = nn.Conv2d(embed_dim // 4, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape

        x = self.patch_embed(x)

        skip_connections = []
        for stage, downsample in zip(self.encoder_stages[:-1], self.downsample_layers):
            x = stage(x)
            skip_connections.append(x)
            x = downsample(x)

        x = self.encoder_stages[-1](x)

        for i, (upsample, skip_conv, stage) in enumerate(
            zip(self.upsample_layers, self.skip_connections, self.decoder_stages)
        ):
            x = upsample(x)
            skip = skip_connections[-(i + 1)]
            x = torch.cat([x, skip], dim=-1)
            x = skip_conv(x)
            x = stage(x)

        L, C = x.shape[1], x.shape[2]
        H_out = W_out = int(np.sqrt(L))
        x = rearrange(x, "b (h w) c -> b c h w", h=H_out, w=W_out)

        x = self.final_upsample(x)
        return self.final_conv(x)


def create_swin_unet(num_classes: int = 1, in_channels: int = 4, **kwargs) -> SwinUNet:
    """Factory matching the notebook's default Swin-UNet configuration.

    Defaults: 4-band input, patch size 4, embed dim 96, depths
    ``[2, 2, 6, 2]``, heads ``[3, 6, 12, 24]``, window size 8, dropout 0.1.
    """
    return SwinUNet(
        in_channels=in_channels,
        num_classes=num_classes,
        patch_size=4,
        embed_dim=96,
        depths=[2, 2, 6, 2],
        num_heads=[3, 6, 12, 24],
        window_size=8,
        mlp_ratio=4.0,
        dropout=0.1,
        **kwargs,
    )
