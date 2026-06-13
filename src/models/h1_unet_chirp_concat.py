from __future__ import annotations

import torch
import torch.nn as nn

from .h1_unet import ConvBlock


class ChirpEncoder(nn.Module):
    def __init__(self, input_channels: int = 2, embedding_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(input_channels, 32, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.Conv1d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(64, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, embedding_dim),
        )

    def forward(self, chirp_feature: torch.Tensor) -> torch.Tensor:
        return self.net(chirp_feature)


class H1UNetChirpConcat(nn.Module):
    """H1 U-Net with scene-level chirp fingerprint concatenated at bottleneck."""

    def __init__(
        self,
        audio_input_channels: int = 3,
        chirp_input_channels: int = 2,
        chirp_embedding_dim: int = 64,
        base_channels: int = 32,
        bottleneck_channels: int = 256,
    ) -> None:
        super().__init__()
        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4
        cb = bottleneck_channels
        self.chirp_encoder = ChirpEncoder(chirp_input_channels, chirp_embedding_dim)
        self.enc1 = ConvBlock(audio_input_channels, c1)
        self.down1 = nn.Conv1d(c1, c1, kernel_size=4, stride=2, padding=1)
        self.enc2 = ConvBlock(c1, c2)
        self.down2 = nn.Conv1d(c2, c2, kernel_size=4, stride=2, padding=1)
        self.enc3 = ConvBlock(c2, c3)
        self.down3 = nn.Conv1d(c3, c3, kernel_size=4, stride=2, padding=1)
        self.bottleneck = ConvBlock(c3, cb)
        self.up3 = nn.ConvTranspose1d(cb + chirp_embedding_dim, c3, kernel_size=4, stride=2, padding=1)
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
        return nn.functional.pad(x, (0, ref.shape[-1] - x.shape[-1]))

    def forward(self, audio_input: torch.Tensor, chirp_feature: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(audio_input)
        e2 = self.enc2(self.down1(e1))
        e3 = self.enc3(self.down2(e2))
        b = self.bottleneck(self.down3(e3))
        z = self.chirp_encoder(chirp_feature).unsqueeze(-1).expand(-1, -1, b.shape[-1])
        b_concat = torch.cat([b, z], dim=1)
        d3 = self.dec3(torch.cat([self.match_length(self.up3(b_concat), e3), e3], dim=1))
        d2 = self.dec2(torch.cat([self.match_length(self.up2(d3), e2), e2], dim=1))
        d1 = self.dec1(torch.cat([self.match_length(self.up1(d2), e1), e1], dim=1))
        return self.out(d1)
