from __future__ import annotations

from typing import Any

import numpy as np
import torch

from .h1_chirp_dataset import read_chirp_feature_map
from .h1_dataset import H1SegmentDataset


class H1ChirpAdapterDataset(H1SegmentDataset):
    """H1 segment dataset with a scene-level chirp fingerprint."""

    def __init__(
        self,
        manifest_rows: dict[str, dict[str, str]],
        sample_ids: list[str],
        chirp_feature_map: dict[str, str],
        *,
        expected_shape: tuple[int, int] = (2, 256),
        split: str = "",
    ) -> None:
        super().__init__(manifest_rows, sample_ids)
        self.chirp_feature_map = dict(chirp_feature_map)
        self.expected_shape = tuple(expected_shape)
        self.split = split
        self._feature_cache: dict[str, np.ndarray] = {}
        missing = sorted(
            {
                manifest_rows[sample_id].get("scene_id", "")
                for sample_id in self.sample_ids
                if manifest_rows[sample_id].get("scene_id", "") not in self.chirp_feature_map
            }
        )
        if missing:
            raise KeyError(f"Missing chirp fingerprint for scenes: {missing}")

    def chirp_for_scene(self, scene_id: str) -> np.ndarray:
        if scene_id not in self._feature_cache:
            path = self.chirp_feature_map[scene_id]
            arr = np.load(path).astype(np.float32, copy=False)
            if tuple(arr.shape) != self.expected_shape:
                raise ValueError(f"{scene_id}: expected chirp feature {self.expected_shape}, got {arr.shape}")
            self._feature_cache[scene_id] = arr
        return self._feature_cache[scene_id]

    def __getitem__(self, index: int) -> dict[str, Any]:
        item = super().__getitem__(index)
        scene_id = str(item["scene_id"])
        chirp = self.chirp_for_scene(scene_id)
        item["audio_input"] = item["input"]
        item["chirp_feature"] = torch.from_numpy(chirp)
        item["split"] = self.split
        return item


__all__ = ["H1ChirpAdapterDataset", "read_chirp_feature_map"]
