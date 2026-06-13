from __future__ import annotations

from collections.abc import Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F

from .h1_unet import ConvBlock


def apply_film(feature: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
    return feature * (1.0 + gamma) + beta


class ChirpEncoder(nn.Module):
    def __init__(self, input_channels: int = 2, embedding_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(input_channels, 32, kernel_size=5, padding=2),
            nn.GroupNorm(4, 32),
            nn.ReLU(inplace=True),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.GroupNorm(8, 64),
            nn.ReLU(inplace=True),
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.GroupNorm(8, 128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1),
        )
        self.proj = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, embedding_dim),
            nn.ReLU(inplace=True),
            nn.Linear(embedding_dim, embedding_dim),
        )

    def forward(self, chirp_feature: torch.Tensor) -> torch.Tensor:
        return self.proj(self.net(chirp_feature))


class FiLMGenerator(nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        channel_list: Mapping[str, int],
        *,
        zero_init: bool = True,
        gamma_scale: float = 1.0,
        beta_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.gamma_scale = float(gamma_scale)
        self.beta_scale = float(beta_scale)
        self.generators = nn.ModuleDict()
        for name, channels in channel_list.items():
            generator = nn.Sequential(
                nn.Linear(embedding_dim, embedding_dim),
                nn.ReLU(inplace=True),
                nn.Linear(embedding_dim, channels * 2),
            )
            if zero_init:
                nn.init.zeros_(generator[-1].weight)
                nn.init.zeros_(generator[-1].bias)
            self.generators[name] = generator

    def forward(self, z: torch.Tensor) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        params: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        for name, generator in self.generators.items():
            gamma_beta = generator(z)
            gamma, beta = gamma_beta.chunk(2, dim=1)
            params[name] = (
                gamma.unsqueeze(-1) * self.gamma_scale,
                beta.unsqueeze(-1) * self.beta_scale,
            )
        return params


class H1UNetChirpFiLM(nn.Module):
    """H1 U-Net with scene-level chirp fingerprint FiLM conditioning."""

    def __init__(
        self,
        audio_input_channels: int = 3,
        chirp_input_channels: int = 2,
        chirp_embedding_dim: int = 128,
        base_channels: int = 32,
        bottleneck_channels: int = 256,
        film: dict | None = None,
    ) -> None:
        super().__init__()
        film = film or {}
        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4
        cb = bottleneck_channels
        all_channels = {
            "enc1": c1,
            "enc2": c2,
            "enc3": c3,
            "bottleneck": cb,
            "dec3": c3,
            "dec2": c2,
            "dec1": c1,
        }
        requested = film.get("apply_locations") or list(all_channels)
        self.apply_locations = [name for name in requested if name in all_channels]
        self.channel_list = {name: all_channels[name] for name in self.apply_locations}

        self.chirp_encoder = ChirpEncoder(chirp_input_channels, chirp_embedding_dim)
        self.film_generator = FiLMGenerator(
            chirp_embedding_dim,
            self.channel_list,
            zero_init=bool(film.get("zero_init", True)),
            gamma_scale=float(film.get("gamma_scale", 1.0)),
            beta_scale=float(film.get("beta_scale", 1.0)),
        )

        self.enc1 = ConvBlock(audio_input_channels, c1)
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

        self.latest_film_debug: list[dict[str, object]] = []
        self.latest_chirp_embedding_shape: tuple[int, ...] | None = None

    @staticmethod
    def match_length(x: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] == ref.shape[-1]:
            return x
        if x.shape[-1] > ref.shape[-1]:
            return x[..., : ref.shape[-1]]
        return F.pad(x, (0, ref.shape[-1] - x.shape[-1]))

    @staticmethod
    def _stat(value: torch.Tensor, fn: str) -> float:
        data = value.detach().float()
        if fn == "std":
            return float(data.std(unbiased=False).cpu())
        if fn == "abs_mean":
            return float(data.abs().mean().cpu())
        return float(data.mean().cpu())

    def _record_film_debug(
        self,
        name: str,
        feature: torch.Tensor,
        gamma: torch.Tensor,
        beta: torch.Tensor,
    ) -> None:
        self.latest_film_debug.append(
            {
                "layer_name": name,
                "feature_shape": list(feature.shape),
                "gamma_shape": list(gamma.shape),
                "beta_shape": list(beta.shape),
                "gamma_mean": self._stat(gamma, "mean"),
                "gamma_std": self._stat(gamma, "std"),
                "beta_mean": self._stat(beta, "mean"),
                "beta_std": self._stat(beta, "std"),
                "gamma_abs_mean": self._stat(gamma, "abs_mean"),
                "beta_abs_mean": self._stat(beta, "abs_mean"),
            }
        )

    def _film(
        self,
        feature: torch.Tensor,
        params: dict[str, tuple[torch.Tensor, torch.Tensor]],
        name: str,
    ) -> torch.Tensor:
        if name not in params:
            return feature
        gamma, beta = params[name]
        self._record_film_debug(name, feature, gamma, beta)
        return apply_film(feature, gamma, beta)

    def forward(self, audio_input: torch.Tensor, chirp_feature: torch.Tensor) -> torch.Tensor:
        z = self.chirp_encoder(chirp_feature)
        self.latest_chirp_embedding_shape = tuple(z.shape)
        params = self.film_generator(z)
        self.latest_film_debug = []

        e1 = self._film(self.enc1(audio_input), params, "enc1")
        e2 = self._film(self.enc2(self.down1(e1)), params, "enc2")
        e3 = self._film(self.enc3(self.down2(e2)), params, "enc3")
        b = self._film(self.bottleneck(self.down3(e3)), params, "bottleneck")
        d3 = self.dec3(torch.cat([self.match_length(self.up3(b), e3), e3], dim=1))
        d3 = self._film(d3, params, "dec3")
        d2 = self.dec2(torch.cat([self.match_length(self.up2(d3), e2), e2], dim=1))
        d2 = self._film(d2, params, "dec2")
        d1 = self.dec1(torch.cat([self.match_length(self.up1(d2), e1), e1], dim=1))
        d1 = self._film(d1, params, "dec1")
        return self.out(d1)
