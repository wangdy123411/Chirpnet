from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        groups = min(8, out_channels)
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size=7, padding=3),
            nn.GroupNorm(groups, out_channels),
            nn.PReLU(out_channels),
            nn.Conv1d(out_channels, out_channels, kernel_size=5, padding=2),
            nn.GroupNorm(groups, out_channels),
            nn.PReLU(out_channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class H1UNetBaseline(nn.Module):
    """No-chirp H1 baseline.

    Input channels are [H1_I, H1_Q, H1_mag]. The network predicts a residual,
    and the restored waveform is H1_mag + residual.
    """

    def __init__(self, input_channels: int = 3, base_channels: int = 32, bottleneck_channels: int = 256) -> None:
        super().__init__()
        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4
        cb = bottleneck_channels
        self.enc1 = ConvBlock(input_channels, c1)
        self.down1 = nn.Conv1d(c1, c1, kernel_size=4, stride=2, padding=1)
        self.enc2 = ConvBlock(c1, c2)
        self.down2 = nn.Conv1d(c2, c2, kernel_size=4, stride=2, padding=1)
        self.enc3 = ConvBlock(c2, c3)
        self.down3 = nn.Conv1d(c3, c3, kernel_size=4, stride=2, padding=1)
        self.bottleneck = ConvBlock(c3, cb)
        self.up3 = nn.ConvTranspose1d(cb, c3, kernel_size=4, stride=2, padding=1)
        self.dec3 = ConvBlock(c3 + c3, c3)
        self.up2 = nn.ConvTranspose1d(c3, c2, kernel_size=4, stride=2, padding=1)
        self.dec2 = ConvBlock(c2 + c2, c2)
        self.up1 = nn.ConvTranspose1d(c2, c1, kernel_size=4, stride=2, padding=1)
        self.dec1 = ConvBlock(c1 + c1, c1)
        self.out = nn.Conv1d(c1, 1, kernel_size=1)

    @staticmethod
    def match_length(x: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] == ref.shape[-1]:
            return x
        if x.shape[-1] > ref.shape[-1]:
            return x[..., : ref.shape[-1]]
        return F.pad(x, (0, ref.shape[-1] - x.shape[-1]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.down1(e1))
        e3 = self.enc3(self.down2(e2))
        b = self.bottleneck(self.down3(e3))
        d3 = self.dec3(torch.cat([self.match_length(self.up3(b), e3), e3], dim=1))
        d2 = self.dec2(torch.cat([self.match_length(self.up2(d3), e2), e2], dim=1))
        d1 = self.dec1(torch.cat([self.match_length(self.up1(d2), e1), e1], dim=1))
        return self.out(d1)


def restore_from_residual(x: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
    return x[:, 2:3, :] + residual
