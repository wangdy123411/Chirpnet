from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .h1_unet import ConvBlock
from .h1_unet_chirp_film import FiLMGenerator, apply_film


class H1UNetOracleSceneFiLM(nn.Module):
    """Closed-set oracle scene-id FiLM conditioning for the H1 U-Net."""

    def __init__(
        self,
        audio_input_channels: int = 3,
        num_scenes: int = 8,
        scene_embedding_dim: int = 128,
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

        self.scene_embedding = nn.Embedding(num_scenes, scene_embedding_dim)
        nn.init.normal_(self.scene_embedding.weight, mean=0.0, std=0.02)
        self.film_generator = FiLMGenerator(
            scene_embedding_dim,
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
        self.latest_scene_embedding_shape: tuple[int, ...] | None = None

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

    def forward(self, audio_input: torch.Tensor, scene_index: torch.Tensor) -> torch.Tensor:
        if scene_index.ndim != 1:
            scene_index = scene_index.reshape(-1)
        z = self.scene_embedding(scene_index.long())
        self.latest_scene_embedding_shape = tuple(z.shape)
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
