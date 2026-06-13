from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


def _group_count(channels: int, requested: int = 8) -> int:
    for groups in range(min(requested, channels), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


class ResConvBlock1D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 7, groups: int = 8, dropout: float = 0.0) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.proj = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size, padding=padding),
            nn.GroupNorm(num_groups=_group_count(out_ch, groups), num_channels=out_ch),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
            nn.Conv1d(out_ch, out_ch, kernel_size, padding=padding),
            nn.GroupNorm(num_groups=_group_count(out_ch, groups), num_channels=out_ch),
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.net(x) + self.proj(x))


class DilatedTCNBlock(nn.Module):
    def __init__(
        self,
        channels: int,
        dilation: int,
        kernel_size: int = 5,
        groups: int = 8,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        padding = dilation * (kernel_size // 2)
        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size, padding=padding, dilation=dilation),
            nn.GroupNorm(num_groups=_group_count(channels, groups), num_channels=channels),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, 1),
            nn.GroupNorm(num_groups=_group_count(channels, groups), num_channels=channels),
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.net(x))


class UpBlock1D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, mode: str = "linear") -> None:
        super().__init__()
        self.mode = mode
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.mode == "linear":
            x = F.interpolate(x, scale_factor=2, mode="linear", align_corners=False)
        else:
            x = F.interpolate(x, scale_factor=2, mode="nearest")
        return self.conv(x)


class H1RestoreNetV2(nn.Module):
    """No-chirp Residual U-Net + dilated TCN backbone.

    Input channels are [H1_I, H1_Q, H1_mag]. The network predicts a residual
    and returns restored speech as ``H1_mag + residual``.
    """

    def __init__(
        self,
        input_channels: int = 3,
        output_channels: int = 1,
        base_channels: int = 32,
        encoder_channels: list[int] | tuple[int, int, int] | None = None,
        bottleneck_channels: int = 256,
        tcn_dilations: list[int] | tuple[int, ...] | None = None,
        kernel_size: int = 7,
        tcn_kernel_size: int = 5,
        group_norm_groups: int = 8,
        dropout: float = 0.05,
        residual_scale: float = 1.0,
        learnable_residual_scale: bool = False,
        upsample_mode: str = "linear",
    ) -> None:
        super().__init__()
        c1, c2, c3 = list(encoder_channels or [base_channels, base_channels * 2, base_channels * 4])
        cb = bottleneck_channels
        dilations = list(tcn_dilations or [1, 2, 4, 8, 16, 32])

        self.stem = nn.Sequential(
            nn.Conv1d(input_channels, c1, kernel_size=kernel_size, padding=kernel_size // 2),
            nn.GroupNorm(num_groups=_group_count(c1, group_norm_groups), num_channels=c1),
            nn.SiLU(inplace=True),
        )
        self.enc1 = ResConvBlock1D(c1, c1, kernel_size=kernel_size, groups=group_norm_groups, dropout=dropout)
        self.down1 = nn.Conv1d(c1, c2, kernel_size=4, stride=2, padding=1)
        self.enc2 = ResConvBlock1D(c2, c2, kernel_size=kernel_size, groups=group_norm_groups, dropout=dropout)
        self.down2 = nn.Conv1d(c2, c3, kernel_size=4, stride=2, padding=1)
        self.enc3 = ResConvBlock1D(c3, c3, kernel_size=kernel_size, groups=group_norm_groups, dropout=dropout)
        self.down3 = nn.Conv1d(c3, cb, kernel_size=4, stride=2, padding=1)
        self.bottleneck = ResConvBlock1D(cb, cb, kernel_size=kernel_size, groups=group_norm_groups, dropout=dropout)
        self.tcn = nn.Sequential(
            *[
                DilatedTCNBlock(
                    cb,
                    dilation=dilation,
                    kernel_size=tcn_kernel_size,
                    groups=group_norm_groups,
                    dropout=max(dropout, 0.05),
                )
                for dilation in dilations
            ]
        )
        self.up3 = UpBlock1D(cb, c3, mode=upsample_mode)
        self.dec3 = ResConvBlock1D(c3 + c3, c3, kernel_size=kernel_size, groups=group_norm_groups, dropout=dropout)
        self.up2 = UpBlock1D(c3, c2, mode=upsample_mode)
        self.dec2 = ResConvBlock1D(c2 + c2, c2, kernel_size=kernel_size, groups=group_norm_groups, dropout=dropout)
        self.up1 = UpBlock1D(c2, c1, mode=upsample_mode)
        self.dec1 = ResConvBlock1D(c1 + c1, c1, kernel_size=kernel_size, groups=group_norm_groups, dropout=dropout)
        self.output_head = nn.Conv1d(c1, output_channels, kernel_size=1)
        if learnable_residual_scale:
            self.residual_scale = nn.Parameter(torch.tensor(float(residual_scale)))
        else:
            self.register_buffer("residual_scale", torch.tensor(float(residual_scale)), persistent=True)

    @staticmethod
    def match_length(x: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] == ref.shape[-1]:
            return x
        if x.shape[-1] > ref.shape[-1]:
            diff = x.shape[-1] - ref.shape[-1]
            left = diff // 2
            return x[..., left : left + ref.shape[-1]]
        diff = ref.shape[-1] - x.shape[-1]
        left = diff // 2
        right = diff - left
        return F.pad(x, (left, right))

    def forward(self, x: torch.Tensor, return_debug: bool = False) -> torch.Tensor | tuple[torch.Tensor, dict[str, Any]]:
        debug: dict[str, Any] = {"input": tuple(x.shape)}
        h1_mag = x[:, 2:3, :]

        s = self.stem(x)
        e1 = self.enc1(s)
        e2 = self.enc2(self.down1(e1))
        e3 = self.enc3(self.down2(e2))
        b_in = self.down3(e3)
        b = self.tcn(self.bottleneck(b_in))
        u3 = self.match_length(self.up3(b), e3)
        d3 = self.dec3(torch.cat([u3, e3], dim=1))
        u2 = self.match_length(self.up2(d3), e2)
        d2 = self.dec2(torch.cat([u2, e2], dim=1))
        u1 = self.match_length(self.up1(d2), e1)
        d1 = self.dec1(torch.cat([u1, e1], dim=1))
        residual = self.match_length(self.output_head(d1), h1_mag)
        restored = h1_mag + self.residual_scale * residual

        if return_debug:
            debug.update(
                {
                    "stem": tuple(s.shape),
                    "enc1": tuple(e1.shape),
                    "enc2": tuple(e2.shape),
                    "enc3": tuple(e3.shape),
                    "down3": tuple(b_in.shape),
                    "tcn_bottleneck": tuple(b.shape),
                    "dec3": tuple(d3.shape),
                    "dec2": tuple(d2.shape),
                    "dec1": tuple(d1.shape),
                    "residual": tuple(residual.shape),
                    "restored": tuple(restored.shape),
                    "reserved_late_film_locations": ["tcn_bottleneck", "dec3", "dec2"],
                }
            )
            return restored, debug
        return restored
