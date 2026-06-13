from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class MelLoss(nn.Module):
    def __init__(self, sample_rate: int = 16000, n_mels: int = 80) -> None:
        super().__init__()
        try:
            import torchaudio

            self.mel = torchaudio.transforms.MelSpectrogram(
                sample_rate=sample_rate,
                n_fft=1024,
                hop_length=256,
                n_mels=n_mels,
                power=1.0,
            )
        except Exception:
            self.mel = None

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if self.mel is None:
            return pred.new_tensor(0.0)
        mel = self.mel.to(pred.device)
        pred_mel = torch.log1p(mel(pred.squeeze(1)).clamp_min(0))
        target_mel = torch.log1p(mel(target.squeeze(1)).clamp_min(0))
        return F.l1_loss(pred_mel, target_mel)
