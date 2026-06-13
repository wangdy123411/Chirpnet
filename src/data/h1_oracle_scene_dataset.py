from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import torch

from .h1_dataset import (
    H1SegmentDataset,
    SplitSelection,
    case_ids_for_samples,
    select_split_samples,
    should_skip_sample,
)


class H1OracleSceneDataset(H1SegmentDataset):
    """H1 segment dataset with closed-set oracle scene-index conditioning."""

    def __init__(
        self,
        manifest_rows: dict[str, dict[str, str]],
        sample_ids: list[str],
        scene_index_map: dict[str, int],
        split_name: str,
    ) -> None:
        super().__init__(manifest_rows, sample_ids)
        self.scene_index_map = dict(scene_index_map)
        self.split_name = split_name

    def __getitem__(self, index: int) -> dict[str, Any]:
        item = super().__getitem__(index)
        scene_id = item["scene_id"]
        if scene_id not in self.scene_index_map:
            raise KeyError(f"Scene is not in scene_index_map: {scene_id}")
        item["audio_input"] = item["input"]
        item["scene_index"] = torch.tensor(self.scene_index_map[scene_id], dtype=torch.long)
        item["split"] = self.split_name
        return item


def scene_ids_for_samples(manifest_rows: dict[str, dict[str, str]], sample_ids: list[str]) -> set[str]:
    return {manifest_rows[sample_id].get("scene_id", "unknown") for sample_id in sample_ids if sample_id in manifest_rows}


def build_scene_index_map(
    manifest_rows: dict[str, dict[str, str]],
    sample_ids_by_split: dict[str, list[str]] | None = None,
) -> dict[str, int]:
    if sample_ids_by_split is None:
        scenes = {row.get("scene_id", "unknown") for row in manifest_rows.values()}
    else:
        scenes = set()
        for sample_ids in sample_ids_by_split.values():
            scenes.update(scene_ids_for_samples(manifest_rows, sample_ids))
    return {scene_id: index for index, scene_id in enumerate(sorted(scenes))}


def _case_sets_by_split(
    manifest_rows: dict[str, dict[str, str]],
    sample_ids_by_split: dict[str, list[str]],
) -> dict[str, set[str]]:
    return {split: case_ids_for_samples(manifest_rows, sample_ids) for split, sample_ids in sample_ids_by_split.items()}


def closed_set_split_check(
    manifest_rows: dict[str, dict[str, str]],
    selection: SplitSelection,
    split_path: str | Path,
    *,
    generated: bool,
) -> dict[str, Any]:
    sample_ids_by_split = selection.sample_ids
    train_scenes = scene_ids_for_samples(manifest_rows, sample_ids_by_split.get("train", []))
    val_scenes = scene_ids_for_samples(manifest_rows, sample_ids_by_split.get("val", []))
    test_scenes = scene_ids_for_samples(manifest_rows, sample_ids_by_split.get("test", []))
    case_sets = _case_sets_by_split(manifest_rows, sample_ids_by_split)
    case_leakage = {
        "train_val": sorted(case_sets.get("train", set()) & case_sets.get("val", set())),
        "train_test": sorted(case_sets.get("train", set()) & case_sets.get("test", set())),
        "val_test": sorted(case_sets.get("val", set()) & case_sets.get("test", set())),
    }
    missing_train_scenes = sorted((val_scenes | test_scenes) - train_scenes)
    missing_test_train_scenes = sorted(test_scenes - train_scenes)
    passed = (
        not missing_train_scenes
        and not any(case_leakage.values())
        and all(len(sample_ids_by_split.get(split, [])) > 0 for split in ("train", "val", "test"))
    )
    return {
        "split_path": str(split_path),
        "split_type": "closed_set",
        "scene_stratified_generated": generated,
        "passed": passed,
        "train_scene_count": len(train_scenes),
        "val_scene_count": len(val_scenes),
        "test_scene_count": len(test_scenes),
        "train_scenes": sorted(train_scenes),
        "val_scenes": sorted(val_scenes),
        "test_scenes": sorted(test_scenes),
        "all_test_scenes_seen_in_train": test_scenes <= train_scenes,
        "all_val_scenes_seen_in_train": val_scenes <= train_scenes,
        "missing_train_scenes": missing_train_scenes,
        "missing_test_train_scenes": missing_test_train_scenes,
        "case_leakage": case_leakage,
        "sample_counts": {split: len(ids) for split, ids in sample_ids_by_split.items()},
        "case_counts": {split: len(case_sets.get(split, set())) for split in ("train", "val", "test")},
        "skipped_counts": selection.skipped_counts,
        "skipped_sample_ids": selection.skipped_sample_ids[:100],
    }


def _split_case_ids(case_ids: list[str], rng: random.Random) -> tuple[list[str], list[str], list[str]]:
    ids = list(case_ids)
    rng.shuffle(ids)
    n = len(ids)
    if n < 3:
        raise ValueError(f"Need at least 3 cases per scene for closed-set split, got {n}.")
    n_val = max(1, round(n * 0.10))
    n_test = max(1, round(n * 0.10))
    if n - n_val - n_test < 1:
        n_val = 1
        n_test = 1
    val = ids[:n_val]
    test = ids[n_val : n_val + n_test]
    train = ids[n_val + n_test :]
    return train, val, test


def make_scene_stratified_split_payload(
    manifest_rows: dict[str, dict[str, str]],
    *,
    seed: int = 2026,
    auto_exclude_special_cases: bool = True,
) -> dict[str, Any]:
    by_scene_case: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    skipped_counts: Counter[str] = Counter()
    for sample_id, row in manifest_rows.items():
        skip, reason = should_skip_sample(row, auto_exclude_special_cases)
        if skip:
            skipped_counts[reason] += 1
            continue
        by_scene_case[row.get("scene_id", "unknown")][row.get("case_id", sample_id)].append(sample_id)

    rng = random.Random(seed)
    split_cases: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    split_samples: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    scene_counts: dict[str, dict[str, int]] = {}
    for scene_id in sorted(by_scene_case):
        case_ids = sorted(by_scene_case[scene_id])
        train_cases, val_cases, test_cases = _split_case_ids(case_ids, rng)
        for split, cases in (("train", train_cases), ("val", val_cases), ("test", test_cases)):
            split_cases[split].extend(cases)
            for case_id in cases:
                split_samples[split].extend(sorted(by_scene_case[scene_id][case_id]))
        scene_counts[scene_id] = {
            "train_cases": len(train_cases),
            "val_cases": len(val_cases),
            "test_cases": len(test_cases),
            "train_samples": sum(len(by_scene_case[scene_id][case_id]) for case_id in train_cases),
            "val_samples": sum(len(by_scene_case[scene_id][case_id]) for case_id in val_cases),
            "test_samples": sum(len(by_scene_case[scene_id][case_id]) for case_id in test_cases),
        }

    return {
        "split_name": "closed_set_scene_stratified",
        "split_type": "closed_set",
        "seed": seed,
        "case_split_unit": "case_id",
        "scene_stratified": True,
        "auto_exclude_special_cases": auto_exclude_special_cases,
        "skipped_counts": dict(skipped_counts),
        "scene_counts": scene_counts,
        "train_case_ids": split_cases["train"],
        "val_case_ids": split_cases["val"],
        "test_case_ids": split_cases["test"],
        "train_sample_ids": split_samples["train"],
        "val_sample_ids": split_samples["val"],
        "test_sample_ids": split_samples["test"],
    }


def load_or_make_closed_set_split(
    manifest_rows: dict[str, dict[str, str]],
    split_path: str | Path,
    *,
    dataset_root: str | Path,
    seed: int = 2026,
    auto_exclude_special_cases: bool = True,
    auto_make_if_needed: bool = True,
) -> tuple[dict[str, Any], SplitSelection, Path, dict[str, Any]]:
    split_file = Path(split_path)
    with split_file.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    selection = select_split_samples(manifest_rows, payload, auto_exclude_special_cases)
    check = closed_set_split_check(manifest_rows, selection, split_file, generated=False)
    if check["passed"]:
        payload["_split_path"] = str(split_file)
        return payload, selection, split_file, check

    if not auto_make_if_needed:
        raise RuntimeError(f"Split is not valid closed-set: {check}")

    generated_path = Path(dataset_root) / "splits" / "closed_set_scene_stratified_split.json"
    generated_payload = make_scene_stratified_split_payload(
        manifest_rows,
        seed=seed,
        auto_exclude_special_cases=auto_exclude_special_cases,
    )
    generated_path.parent.mkdir(parents=True, exist_ok=True)
    generated_path.write_text(
        json.dumps(generated_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    generated_selection = select_split_samples(manifest_rows, generated_payload, auto_exclude_special_cases)
    generated_check = closed_set_split_check(manifest_rows, generated_selection, generated_path, generated=True)
    if not generated_check["passed"]:
        raise RuntimeError(f"Generated split is still not valid closed-set: {generated_check}")
    generated_payload["_split_path"] = str(generated_path)
    return generated_payload, generated_selection, generated_path, generated_check
