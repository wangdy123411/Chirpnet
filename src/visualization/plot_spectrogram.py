from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from src.metrics.metric_utils import mel_filterbank, stft_mag


def add_mel_panel(ax: plt.Axes, audio: np.ndarray, sample_rate: int, title: str) -> None:
    fb = mel_filterbank(sample_rate, 1024, 80)
    mel = np.log1p(fb @ stft_mag(audio, sample_rate, 1024, 256))
    ax.imshow(mel, origin="lower", aspect="auto", interpolation="nearest")
    ax.set_title(title)
    ax.set_ylabel("mel bin")
