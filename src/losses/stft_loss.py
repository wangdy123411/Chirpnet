from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiResolutionSTFTLoss(nn.Module):
    def __init__(self, resolutions: list[tuple[int, int]] | None = None) -> None:
        super().__init__()
        self.resolutions = resolutions or [(512, 128), (1024, 256), (2048, 512)]
        for n_fft, _ in self.resolutions:
            self.register_buffer(f"window_{n_fft}", torch.hann_window(n_fft), persistent=False)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_1d = pred.squeeze(1)
        target_1d = target.squeeze(1)
        total = pred.new_tensor(0.0)
        for n_fft, hop in self.resolutions:
            window = getattr(self, f"window_{n_fft}").to(pred.device)
            pred_stft = torch.stft(
                pred_1d,
                n_fft=n_fft,
                hop_length=hop,
                win_length=n_fft,
                window=window,
                return_complex=True,
            )
            target_stft = torch.stft(
                target_1d,
                n_fft=n_fft,
                hop_length=hop,
                win_length=n_fft,
                window=window,
                return_complex=True,
            )
            pred_mag = pred_stft.abs().clamp_min(1e-7)
            target_mag = target_stft.abs().clamp_min(1e-7)
            spectral_convergence = torch.linalg.vector_norm(target_mag - pred_mag) / torch.linalg.vector_norm(
                target_mag
            ).clamp_min(1e-7)
            log_mag = F.l1_loss(torch.log(pred_mag), torch.log(target_mag))
            total = total + spectral_convergence + log_mag
        return total / len(self.resolutions)
