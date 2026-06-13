from __future__ import annotations

import torch
import torch.nn as nn

from .mel_loss import MelLoss
from .stft_loss import MultiResolutionSTFTLoss
from .waveform_loss import waveform_l1


def si_sdr_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pred_zm = pred - pred.mean(dim=-1, keepdim=True)
    target_zm = target - target.mean(dim=-1, keepdim=True)
    scale = (pred_zm * target_zm).sum(dim=-1, keepdim=True) / (target_zm.square().sum(dim=-1, keepdim=True) + 1e-8)
    projection = scale * target_zm
    noise = pred_zm - projection
    ratio = projection.square().sum(dim=-1) / (noise.square().sum(dim=-1) + 1e-8)
    return -10.0 * torch.log10(ratio + 1e-8).mean()


class CombinedH1Loss(nn.Module):
    def __init__(self, cfg: dict) -> None:
        super().__init__()
        loss_cfg = cfg.get("loss", {})
        self.waveform_weight = float(loss_cfg.get("waveform_l1_weight", 1.0))
        self.mrstft_weight = float(loss_cfg.get("mrstft_weight", 1.0))
        self.mel_weight = float(loss_cfg.get("mel_weight", 0.5))
        self.sisdr_weight = float(loss_cfg.get("sisdr_weight", 0.0))
        self.mrstft = MultiResolutionSTFTLoss()
        self.mel = MelLoss(sample_rate=int(cfg["dataset"].get("sample_rate", 16000)), n_mels=80)

    def forward(self, restored: torch.Tensor, target: torch.Tensor) -> dict[str, torch.Tensor]:
        l1 = waveform_l1(restored, target)
        stft = self.mrstft(restored, target)
        mel = self.mel(restored, target)
        sisdr = si_sdr_loss(restored, target)
        total = (
            self.waveform_weight * l1
            + self.mrstft_weight * stft
            + self.mel_weight * mel
            + self.sisdr_weight * sisdr
        )
        return {"total": total, "l1": l1, "mrstft": stft, "mel": mel, "si_sdr": sisdr}
