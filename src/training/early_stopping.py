from __future__ import annotations


class EarlyStopping:
    def __init__(self, patience: int) -> None:
        self.patience = patience
        self.best = float("inf")
        self.best_epoch = 0
        self.stale_epochs = 0

    def update(self, value: float, epoch: int) -> bool:
        improved = value < self.best
        if improved:
            self.best = value
            self.best_epoch = epoch
            self.stale_epochs = 0
        else:
            self.stale_epochs += 1
        return improved

    @property
    def should_stop(self) -> bool:
        return self.stale_epochs >= self.patience
