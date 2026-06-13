from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .combined_loss import si_sdr_loss
from .mel_loss import MelLoss
from .waveform_loss import waveform_l1


class MultiResolutionSTFTComponents(nn.Module):
    def __init__(self, cfg: dict) -> None:
        super().__init__()
        stft_cfg = cfg.get("stft_loss", {})
        fft_sizes = list(stft_cfg.get("fft_sizes", [256, 512, 1024]))
        hop_sizes = list(stft_cfg.get("hop_sizes", [64, 128, 256]))
        win_lengths = list(stft_cfg.get("win_lengths", fft_sizes))
        self.resolutions = list(zip(fft_sizes, hop_sizes, win_lengths))
        for n_fft, _, win_length in self.resolutions:
            self.register_buffer(f"window_{n_fft}_{win_length}", torch.hann_window(win_length), persistent=False)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pred_1d = pred.squeeze(1)
        target_1d = target.squeeze(1)
        log_mag_total = pred.new_tensor(0.0)
        sc_total = pred.new_tensor(0.0)
        for n_fft, hop, win_length in self.resolutions:
            window = getattr(self, f"window_{n_fft}_{win_length}").to(pred.device)
            pred_stft = torch.stft(
                pred_1d,
                n_fft=n_fft,
                hop_length=hop,
                win_length=win_length,
                window=window,
                return_complex=True,
            )
            target_stft = torch.stft(
                target_1d,
                n_fft=n_fft,
                hop_length=hop,
                win_length=win_length,
                window=window,
                return_complex=True,
            )
            pred_mag = pred_stft.abs().clamp_min(1e-7)
            target_mag = target_stft.abs().clamp_min(1e-7)
            sc = torch.linalg.vector_norm(target_mag - pred_mag) / torch.linalg.vector_norm(target_mag).clamp_min(1e-7)
            log_mag = F.l1_loss(torch.log(pred_mag), torch.log(target_mag))
            log_mag_total = log_mag_total + log_mag
            sc_total = sc_total + sc
        denom = max(len(self.resolutions), 1)
        return log_mag_total / denom, sc_total / denom


class RestorationV2Loss(nn.Module):
    def __init__(self, cfg: dict) -> None:
        super().__init__()
        loss_cfg = cfg.get("loss", {})
        self.waveform_weight = float(loss_cfg.get("waveform_l1_weight", 1.0))
        self.mrstft_weight = float(loss_cfg.get("mrstft_weight", 1.0))
        self.mel_weight = float(loss_cfg.get("mel_weight", 0.5))
        self.spectral_convergence_weight = float(loss_cfg.get("spectral_convergence_weight", 0.1))
        self.sisdr_weight = float(loss_cfg.get("sisdr_weight", 0.0))
        self.sisdr_clamp_db = loss_cfg.get("sisdr_clamp_db", None)
        self.mrstft = MultiResolutionSTFTComponents(cfg)
        self.mel = MelLoss(sample_rate=int(cfg["dataset"].get("sample_rate", 16000)), n_mels=80)

    def forward(self, restored: torch.Tensor, target: torch.Tensor) -> dict[str, torch.Tensor]:
        l1 = waveform_l1(restored, target)
        mrstft, spectral_convergence = self.mrstft(restored, target)
        mel = self.mel(restored, target)
        sisdr = si_sdr_loss(restored, target)
        sisdr = torch.nan_to_num(sisdr, nan=0.0, posinf=30.0, neginf=-30.0)
        if self.sisdr_clamp_db is not None:
            clamp_db = float(self.sisdr_clamp_db)
            if clamp_db > 0:
                sisdr = sisdr.clamp(min=-clamp_db, max=clamp_db)
        total = (
            self.waveform_weight * l1
            + self.mrstft_weight * mrstft
            + self.mel_weight * mel
            + self.spectral_convergence_weight * spectral_convergence
            + self.sisdr_weight * sisdr
        )
        return {
            "total": total,
            "l1": l1,
            "mrstft": mrstft,
            "mel": mel,
            "spectral_convergence": spectral_convergence,
            "si_sdr": sisdr,
        }
