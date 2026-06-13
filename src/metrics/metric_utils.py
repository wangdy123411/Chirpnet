from __future__ import annotations

import numpy as np
from scipy import signal


def hz_to_mel(freq: np.ndarray | float) -> np.ndarray | float:
    return 2595.0 * np.log10(1.0 + np.asarray(freq) / 700.0)


def mel_to_hz(mel: np.ndarray | float) -> np.ndarray | float:
    return 700.0 * (10.0 ** (np.asarray(mel) / 2595.0) - 1.0)


def mel_filterbank(sample_rate: int, n_fft: int, n_mels: int) -> np.ndarray:
    low_mel = hz_to_mel(0.0)
    high_mel = hz_to_mel(sample_rate / 2)
    mel_points = np.linspace(low_mel, high_mel, n_mels + 2)
    hz_points = mel_to_hz(mel_points)
    bins = np.floor((n_fft + 1) * hz_points / sample_rate).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for idx in range(1, n_mels + 1):
        left, center, right = bins[idx - 1], bins[idx], bins[idx + 1]
        if center > left:
            fb[idx - 1, left:center] = (np.arange(left, center) - left) / (center - left)
        if right > center:
            fb[idx - 1, center:right] = (right - np.arange(center, right)) / (right - center)
    return fb


def stft_mag(audio: np.ndarray, sample_rate: int, n_fft: int = 1024, hop: int = 256) -> np.ndarray:
    _, _, zxx = signal.stft(
        np.asarray(audio, dtype=np.float32).reshape(-1),
        fs=sample_rate,
        window="hann",
        nperseg=n_fft,
        noverlap=n_fft - hop,
        boundary=None,
    )
    return np.abs(zxx).astype(np.float32) + 1e-8


def safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    if np.std(a) <= 1e-8 or np.std(b) <= 1e-8:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])
