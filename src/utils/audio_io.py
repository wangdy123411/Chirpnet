from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.io import wavfile


def peak_safe(audio: np.ndarray, peak_limit: float = 0.99) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    if peak > peak_limit and peak > 0:
        arr = arr / peak * peak_limit
    return arr.astype(np.float32, copy=False)


def save_wav(path: Path, audio: np.ndarray, sample_rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(path, sample_rate, peak_safe(audio))
