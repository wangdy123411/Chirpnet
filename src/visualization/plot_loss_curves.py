from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


def plot_loss_curves(epoch_rows: list[dict[str, Any]], path: Path) -> None:
    if not epoch_rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    epochs = [int(row["epoch"]) for row in epoch_rows]
    fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
    ax.plot(epochs, [float(row["train_total"]) for row in epoch_rows], label="train_total")
    ax.plot(epochs, [float(row["val_total"]) for row in epoch_rows], label="val_total")
    ax.plot(epochs, [float(row["train_l1"]) for row in epoch_rows], label="train_l1", alpha=0.7)
    ax.plot(epochs, [float(row["val_l1"]) for row in epoch_rows], label="val_l1", alpha=0.7)
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss")
    ax.set_title("Training loss curves")
    ax.legend()
    fig.savefig(path, dpi=150)
    plt.close(fig)
