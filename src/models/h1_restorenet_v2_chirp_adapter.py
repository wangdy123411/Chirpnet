from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
import torch.nn as nn

from .h1_restorenet_v2 import DilatedTCNBlock, ResConvBlock1D, UpBlock1D, _group_count


class ChirpEncoder(nn.Module):
    def __init__(
        self,
        input_channels: int = 2,
        embedding_dim: int = 128,
        hidden_channels: tuple[int, int, int] = (32, 64, 128),
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        c1, c2, c3 = hidden_channels
        self.net = nn.Sequential(
            nn.Conv1d(input_channels, c1, kernel_size=5, padding=2),
            nn.GroupNorm(_group_count(c1, 8), c1),
            nn.SiLU(inplace=True),
            nn.Conv1d(c1, c2, kernel_size=5, padding=2),
            nn.GroupNorm(_group_count(c2, 8), c2),
            nn.SiLU(inplace=True),
            nn.Conv1d(c2, c3, kernel_size=3, padding=1),
            nn.GroupNorm(_group_count(c3, 8), c3),
            nn.SiLU(inplace=True),
            nn.AdaptiveAvgPool1d(1),
        )
        self.proj = nn.Sequential(
            nn.Flatten(),
            nn.Linear(c3, embedding_dim),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(embedding_dim, embedding_dim),
        )

    def forward(self, chirp_feature: torch.Tensor) -> torch.Tensor:
        return self.proj(self.net(chirp_feature))


class ChirpAdapterGenerator(nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        channel_list: Mapping[str, int],
        *,
        hidden_dim: int = 128,
        zero_init: bool = True,
        gamma_scale: float = 0.1,
        beta_scale: float = 0.1,
    ) -> None:
        super().__init__()
        self.gamma_scale = float(gamma_scale)
        self.beta_scale = float(beta_scale)
        self.generators = nn.ModuleDict()
        for name, channels in channel_list.items():
            generator = nn.Sequential(
                nn.Linear(embedding_dim, hidden_dim),
                nn.SiLU(inplace=True),
                nn.Linear(hidden_dim, channels * 2),
            )
            if zero_init:
                nn.init.zeros_(generator[-1].weight)
                nn.init.zeros_(generator[-1].bias)
            self.generators[name] = generator

    def forward(self, z: torch.Tensor) -> dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        params: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        for name, generator in self.generators.items():
            raw = generator(z)
            gamma_raw, beta_raw = raw.chunk(2, dim=1)
            gamma = self.gamma_scale * torch.tanh(gamma_raw)
            beta = self.beta_scale * torch.tanh(beta_raw)
            params[name] = (gamma.unsqueeze(-1), beta.unsqueeze(-1), gamma_raw.unsqueeze(-1), beta_raw.unsqueeze(-1))
        return params


class H1RestoreNetV2ChirpAdapter(nn.Module):
    """Original H1_RestoreNet_v2 backbone with late chirp-driven adapters."""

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
        chirp_input_channels: int = 2,
        chirp_embedding_dim: int = 128,
        adapter_hidden_dim: int = 128,
        adapter_locations: list[str] | tuple[str, ...] | None = None,
        gamma_scale: float = 0.1,
        beta_scale: float = 0.1,
        zero_init: bool = True,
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

        all_channels = {"tcn_bottleneck": cb, "dec3": c3, "dec2": c2}
        requested = list(adapter_locations or ["tcn_bottleneck", "dec3", "dec2"])
        self.adapter_locations = [name for name in requested if name in all_channels]
        self.channel_list = {name: all_channels[name] for name in self.adapter_locations}
        self.chirp_encoder = ChirpEncoder(chirp_input_channels, chirp_embedding_dim, dropout=dropout)
        self.adapter_generator = ChirpAdapterGenerator(
            chirp_embedding_dim,
            self.channel_list,
            hidden_dim=adapter_hidden_dim,
            zero_init=zero_init,
            gamma_scale=gamma_scale,
            beta_scale=beta_scale,
        )
        self.latest_adapter_debug: list[dict[str, Any]] = []
        self.latest_chirp_embedding_shape: tuple[int, ...] | None = None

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
        return torch.nn.functional.pad(x, (left, right))

    @staticmethod
    def _stat(value: torch.Tensor, fn: str = "mean") -> float:
        data = value.detach().float()
        if fn == "std":
            return float(data.std(unbiased=False).cpu())
        if fn == "abs_mean":
            return float(data.abs().mean().cpu())
        if fn == "max_abs":
            return float(data.abs().max().cpu())
        return float(data.mean().cpu())

    def _adapt(
        self,
        feature: torch.Tensor,
        params: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
        name: str,
    ) -> torch.Tensor:
        if name not in params:
            return feature
        gamma, beta, gamma_raw, beta_raw = params[name]
        out = feature * (1.0 + gamma) + beta
        self.latest_adapter_debug.append(
            {
                "layer_name": name,
                "feature_shape": list(feature.shape),
                "gamma_shape": list(gamma.shape),
                "beta_shape": list(beta.shape),
                "gamma_mean": self._stat(gamma),
                "gamma_std": self._stat(gamma, "std"),
                "gamma_abs_mean": self._stat(gamma, "abs_mean"),
                "gamma_max_abs": self._stat(gamma, "max_abs"),
                "beta_mean": self._stat(beta),
                "beta_std": self._stat(beta, "std"),
                "beta_abs_mean": self._stat(beta, "abs_mean"),
                "beta_max_abs": self._stat(beta, "max_abs"),
                "gamma_raw_abs_mean": self._stat(gamma_raw, "abs_mean"),
                "beta_raw_abs_mean": self._stat(beta_raw, "abs_mean"),
            }
        )
        return out

    def forward(
        self,
        audio_input: torch.Tensor,
        chirp_feature: torch.Tensor,
        return_debug: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, Any]]:
        debug: dict[str, Any] = {"input": tuple(audio_input.shape), "chirp_feature": tuple(chirp_feature.shape)}
        h1_mag = audio_input[:, 2:3, :]
        z = self.chirp_encoder(chirp_feature)
        params = self.adapter_generator(z)
        self.latest_chirp_embedding_shape = tuple(z.shape)
        self.latest_adapter_debug = []

        s = self.stem(audio_input)
        e1 = self.enc1(s)
        e2 = self.enc2(self.down1(e1))
        e3 = self.enc3(self.down2(e2))
        b_in = self.down3(e3)
        b = self.tcn(self.bottleneck(b_in))
        b = self._adapt(b, params, "tcn_bottleneck")
        u3 = self.match_length(self.up3(b), e3)
        d3 = self.dec3(torch.cat([u3, e3], dim=1))
        d3 = self._adapt(d3, params, "dec3")
        u2 = self.match_length(self.up2(d3), e2)
        d2 = self.dec2(torch.cat([u2, e2], dim=1))
        d2 = self._adapt(d2, params, "dec2")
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
                    "chirp_embedding": tuple(z.shape),
                    "adapter_locations": list(self.adapter_locations),
                    "adapter_debug": [dict(row) for row in self.latest_adapter_debug],
                }
            )
            return restored, debug
        return restored

    def backbone_state_dict_keys(self) -> list[str]:
        return [key for key in self.state_dict() if not key.startswith(("chirp_encoder.", "adapter_generator."))]


__all__ = ["ChirpEncoder", "ChirpAdapterGenerator", "H1RestoreNetV2ChirpAdapter"]
