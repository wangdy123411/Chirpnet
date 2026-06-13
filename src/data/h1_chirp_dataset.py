from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .h1_dataset import H1SegmentDataset


def read_chirp_feature_map(
    manifest_path: str | Path,
    *,
    expected_shape: tuple[int, int] = (2, 256),
) -> dict[str, str]:
    path = Path(manifest_path)
    if not path.exists():
        raise FileNotFoundError(f"Chirp feature manifest not found: {path}")
    out: dict[str, str] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            scene_id = row.get("scene_id", "")
            feature_path = row.get("per_scene_fingerprint_path", "")
            if not scene_id:
                continue
            if str(row.get("fingerprint_available", "")).lower() != "true":
                raise ValueError(f"Chirp fingerprint unavailable for scene {scene_id}")
            if not feature_path or not Path(feature_path).exists():
                raise FileNotFoundError(f"Missing chirp fingerprint for scene {scene_id}: {feature_path}")
            arr = np.load(feature_path)
            if tuple(arr.shape) != tuple(expected_shape):
                raise ValueError(f"{scene_id}: expected chirp feature {expected_shape}, got {arr.shape}")
            out[scene_id] = feature_path
    if not out:
        raise ValueError(f"No chirp features loaded from {path}")
    return out


class H1ChirpConcatDataset(H1SegmentDataset):
    def __init__(
        self,
        manifest_rows: dict[str, dict[str, str]],
        sample_ids: list[str],
        chirp_feature_map: dict[str, str],
        *,
        expected_shape: tuple[int, int] = (2, 256),
    ) -> None:
        super().__init__(manifest_rows, sample_ids)
        self.chirp_feature_map = chirp_feature_map
        self.expected_shape = expected_shape
        self._feature_cache: dict[str, np.ndarray] = {}
        missing = sorted(
            {
                manifest_rows[sample_id].get("scene_id", "")
                for sample_id in self.sample_ids
                if manifest_rows[sample_id].get("scene_id", "") not in chirp_feature_map
            }
        )
        if missing:
            raise KeyError(f"Missing chirp fingerprint for scenes: {missing}")

    def chirp_for_scene(self, scene_id: str) -> np.ndarray:
        if scene_id not in self._feature_cache:
            path = self.chirp_feature_map[scene_id]
            arr = np.load(path).astype(np.float32, copy=False)
            if tuple(arr.shape) != tuple(self.expected_shape):
                raise ValueError(f"{scene_id}: expected chirp feature {self.expected_shape}, got {arr.shape}")
            self._feature_cache[scene_id] = arr
        return self._feature_cache[scene_id]

    def __getitem__(self, index: int) -> dict[str, Any]:
        item = super().__getitem__(index)
        scene_id = str(item["scene_id"])
        chirp = self.chirp_for_scene(scene_id)
        item["audio_input"] = item["input"]
        item["chirp_feature"] = torch.from_numpy(chirp)
        item["split"] = ""
        return item
