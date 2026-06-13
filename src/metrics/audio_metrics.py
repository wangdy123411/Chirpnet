from __future__ import annotations

import numpy as np
from scipy import signal

from .metric_utils import mel_filterbank, safe_corr, stft_mag


def mel_cosine(pred: np.ndarray, target: np.ndarray, sample_rate: int = 16000) -> float:
    fb = mel_filterbank(sample_rate, 1024, 80)
    pred_mel = np.log1p(fb @ stft_mag(pred, sample_rate, 1024, 256))
    target_mel = np.log1p(fb @ stft_mag(target, sample_rate, 1024, 256))
    a = pred_mel.reshape(-1)
    b = target_mel.reshape(-1)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom <= 1e-12:
        return float("nan")
    return float(np.dot(a, b) / denom)


def corr_envelope(pred: np.ndarray, target: np.ndarray) -> float:
    pred_env = np.abs(signal.hilbert(pred - np.mean(pred)))
    target_env = np.abs(signal.hilbert(target - np.mean(target)))
    return safe_corr(pred_env, target_env)


def lsd(pred: np.ndarray, target: np.ndarray, sample_rate: int = 16000) -> float:
    pred_mag = stft_mag(pred, sample_rate, 1024, 256)
    target_mag = stft_mag(target, sample_rate, 1024, 256)
    diff = 20.0 * np.log10(pred_mag) - 20.0 * np.log10(target_mag)
    return float(np.sqrt(np.mean(diff**2)))


def si_sdr(pred: np.ndarray, target: np.ndarray) -> float:
    pred = pred - np.mean(pred)
    target = target - np.mean(target)
    scale = np.dot(pred, target) / (np.dot(target, target) + 1e-8)
    projection = scale * target
    noise = pred - projection
    return float(10.0 * np.log10((np.sum(projection**2) + 1e-8) / (np.sum(noise**2) + 1e-8)))


def waveform_l1(pred: np.ndarray, target: np.ndarray) -> float:
    return float(np.mean(np.abs(pred - target)))


def metric_bundle(pred: np.ndarray, target: np.ndarray, sample_rate: int = 16000) -> dict[str, float]:
    pred_1d = np.asarray(pred, dtype=np.float32).reshape(-1)
    target_1d = np.asarray(target, dtype=np.float32).reshape(-1)
    length = min(len(pred_1d), len(target_1d))
    pred_1d = pred_1d[:length]
    target_1d = target_1d[:length]
    return {
        "mel_cosine": mel_cosine(pred_1d, target_1d, sample_rate),
        "corr_envelope": corr_envelope(pred_1d, target_1d),
        "lsd": lsd(pred_1d, target_1d, sample_rate),
        "si_sdr": si_sdr(pred_1d, target_1d),
        "waveform_l1": waveform_l1(pred_1d, target_1d),
    }
