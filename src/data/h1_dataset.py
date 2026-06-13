from __future__ import annotations

import csv
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset


SPECIAL_SCENE = "15cm_block_02_41.4kHz_65dB_15cms"
SPECIAL_CASE_IDS = {f"{SPECIAL_SCENE}_w2_{idx:03d}" for idx in range(13, 28)}


@dataclass
class SplitSelection:
    sample_ids: dict[str, list[str]]
    skipped_counts: dict[str, int]
    skipped_sample_ids: list[str]

    @property
    def total_used(self) -> int:
        return sum(len(v) for v in self.sample_ids.values())


def read_dataset_manifest(path: str | Path) -> dict[str, dict[str, str]]:
    manifest_path = Path(path)
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as handle:
        return {row["sample_id"]: row for row in csv.DictReader(handle)}


def sample_belongs_to_special_case(row: dict[str, str]) -> bool:
    case_id = row.get("case_id", "")
    if case_id in SPECIAL_CASE_IDS:
        return True
    return any(case_id.endswith(f"w2_{idx:03d}") and case_id.startswith(SPECIAL_SCENE) for idx in range(13, 28))


def should_skip_sample(row: dict[str, str], auto_exclude_special_cases: bool = True) -> tuple[bool, str]:
    if str(row.get("exclude_from_training", "")).strip().lower() == "true":
        return True, "exclude_from_training"
    if row.get("carrier_status", "") == "pending_manual_check":
        return True, "pending_manual_check"
    if auto_exclude_special_cases and sample_belongs_to_special_case(row):
        return True, "special_carrier_case"
    return False, ""


def select_split_samples(
    manifest_rows: dict[str, dict[str, str]],
    split_payload: dict[str, Any],
    auto_exclude_special_cases: bool = True,
) -> SplitSelection:
    selected = {"train": [], "val": [], "test": []}
    skipped_counts: Counter[str] = Counter()
    skipped_sample_ids: list[str] = []

    for split_name in selected:
        for sample_id in split_payload.get(f"{split_name}_sample_ids", []):
            row = manifest_rows.get(sample_id)
            if row is None:
                skipped_counts["missing_from_manifest"] += 1
                skipped_sample_ids.append(sample_id)
                continue
            skip, reason = should_skip_sample(row, auto_exclude_special_cases)
            if skip:
                skipped_counts[reason] += 1
                skipped_sample_ids.append(sample_id)
                continue
            selected[split_name].append(sample_id)

    return SplitSelection(dict(selected), dict(skipped_counts), skipped_sample_ids)


class H1SegmentDataset(Dataset):
    def __init__(self, manifest_rows: dict[str, dict[str, str]], sample_ids: list[str]) -> None:
        self.manifest_rows = manifest_rows
        self.sample_ids = list(sample_ids)

    def __len__(self) -> int:
        return len(self.sample_ids)

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample_id = self.sample_ids[index]
        row = self.manifest_rows[sample_id]
        x = np.load(row["input_path"]).astype(np.float32, copy=False)
        y = np.load(row["target_path"]).astype(np.float32, copy=False)
        if y.ndim == 1:
            y = y[None, :]
        if x.ndim != 2 or x.shape[0] != 3:
            raise ValueError(f"{sample_id}: expected input [3, T], got {x.shape}")
        if y.ndim != 2 or y.shape[0] != 1:
            raise ValueError(f"{sample_id}: expected target [1, T], got {y.shape}")
        return {
            "input": torch.from_numpy(x),
            "target": torch.from_numpy(y),
            "sample_id": sample_id,
            "case_id": row.get("case_id", ""),
            "scene_id": row.get("scene_id", ""),
            "speaker_id": row.get("speaker_id", ""),
        }


def case_ids_for_samples(manifest_rows: dict[str, dict[str, str]], sample_ids: list[str]) -> set[str]:
    return {manifest_rows[sid].get("case_id", "") for sid in sample_ids if sid in manifest_rows}


def split_usage_summary(manifest_rows: dict[str, dict[str, str]], selection: SplitSelection) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "skipped_counts": selection.skipped_counts,
        "used_samples_total": selection.total_used,
    }
    for split_name, sample_ids in selection.sample_ids.items():
        summary[f"{split_name}_samples"] = len(sample_ids)
        summary[f"{split_name}_cases"] = len(case_ids_for_samples(manifest_rows, sample_ids))
    return summary
