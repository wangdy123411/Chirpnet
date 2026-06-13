from __future__ import annotations

from collections import defaultdict
from typing import Any

from src.evaluation.baseline_compare import paired_improvement_rows


def select_examples(metric_rows: list[dict[str, Any]], cfg: dict[str, Any]) -> dict[str, list[str]]:
    vis_cfg = cfg.get("visualization", {})
    per_category = int(vis_cfg.get("max_examples_per_category", 5))
    per_scene = int(vis_cfg.get("max_examples_per_scene", 2))
    per_speaker = int(vis_cfg.get("max_examples_per_speaker", 2))
    paired = paired_improvement_rows(metric_rows)
    by_delta = sorted(paired, key=lambda row: float(row["delta_mel_cosine"]))
    by_model = sorted(paired, key=lambda row: float(row["model_mel_cosine"]))
    by_abs_delta = sorted(paired, key=lambda row: abs(float(row["delta_mel_cosine"])))

    selected: dict[str, list[str]] = {
        "best_improvement": [row["sample_id"] for row in by_delta[-per_category:]],
        "worst_degradation": [row["sample_id"] for row in by_delta[:per_category]],
        "median_cases": [row["sample_id"] for row in by_abs_delta[:per_category]],
        "best_model": [row["sample_id"] for row in by_model[-per_category:]],
        "worst_model": [row["sample_id"] for row in by_model[:per_category]],
    }

    scene_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    speaker_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in paired:
        scene_groups[row["scene_id"]].append(row)
        speaker_groups[row["speaker_id"]].append(row)
    for scene_id, rows in scene_groups.items():
        rows_sorted = sorted(rows, key=lambda row: float(row["model_mel_cosine"]), reverse=True)
        selected[f"per_scene:{scene_id}"] = [row["sample_id"] for row in rows_sorted[:per_scene]]
    for speaker_id, rows in speaker_groups.items():
        rows_sorted = sorted(rows, key=lambda row: float(row["model_mel_cosine"]), reverse=True)
        selected[f"per_speaker:{speaker_id}"] = [row["sample_id"] for row in rows_sorted[:per_speaker]]
    return selected


def categories_by_sample(selected: dict[str, list[str]]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = defaultdict(list)
    for category, sample_ids in selected.items():
        for sample_id in sample_ids:
            out[sample_id].append(category)
    return dict(out)
