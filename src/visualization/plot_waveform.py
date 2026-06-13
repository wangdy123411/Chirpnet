from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


def add_waveform_panel(ax: plt.Axes, arrays: dict[str, np.ndarray], sample_rate: int, seconds: float = 4.0) -> None:
    n = min(int(seconds * sample_rate), len(next(iter(arrays.values()))))
    time = np.arange(n) / sample_rate
    for name, audio in arrays.items():
        ax.plot(time, np.asarray(audio).reshape(-1)[:n], label=name, linewidth=0.7, alpha=0.85)
    ax.set_xlabel("time (s)")
    ax.set_title("Waveform")
    ax.legend(loc="upper right", fontsize=8)


def plot_waveform(path: Path, arrays: dict[str, np.ndarray], sample_rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(12, 4), constrained_layout=True)
    add_waveform_panel(ax, arrays, sample_rate)
    fig.savefig(path, dpi=150)
    plt.close(fig)
