from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict


class EarlyStopping:
    """
    Stops training when monitored metric has not improved for
    ``patience`` consecutive epochs.

    Parameters
    ----------
    patience:
        Epochs to wait after last improvement.
    min_delta:
        Minimum change to qualify as improvement.
    mode:
        ``'min'`` for loss, ``'max'`` for accuracy / F1.
    """

    def __init__(
        self,
        patience: int = 10,
        min_delta: float = 1e-4,
        mode: str = "min",
    ) -> None:
        if mode not in ("min", "max"):
            raise ValueError("mode must be 'min' or 'max'")
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.best: float = float("inf") if mode == "min" else float("-inf")
        self.counter: int = 0
        self.should_stop: bool = False

    def step(self, value: float) -> bool:
        """Returns True when training should stop."""
        improved = (
            value < self.best - self.min_delta
            if self.mode == "min"
            else value > self.best + self.min_delta
        )
        if improved:
            self.best = value
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        return self.should_stop


class CSVLogger:
    """
    Appends per-epoch metrics to a CSV file.

    Parameters
    ----------
    filepath:
        Destination CSV path. File and parent directories are created
        automatically on first write.
    """

    def __init__(self, filepath: str | Path) -> None:
        self.filepath = Path(filepath)
        self._header_written: bool = False

    def log(self, metrics: Dict[str, float | int]) -> None:
        self.filepath.parent.mkdir(parents=True, exist_ok=True)
        needs_header = not self._header_written
        with self.filepath.open("a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(metrics.keys()))
            if needs_header:
                writer.writeheader()
                self._header_written = True
            writer.writerow(metrics)
