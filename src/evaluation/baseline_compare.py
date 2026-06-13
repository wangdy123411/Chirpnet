from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path
from typing import Any


METRIC_FIELDS = ["mel_cosine", "corr_envelope", "lsd", "si_sdr", "waveform_l1"]


def finite_mean(rows: list[dict[str, Any]], key: str) -> float:
    values = []
    for row in rows:
        try:
            value = float(row[key])
        except Exception:
            continue
        if math.isfinite(value):
            values.append(value)
    if not values:
        return float("nan")
    return sum(values) / len(values)


def aggregate(rows: list[dict[str, Any]], group_key: str) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get(group_key, "unknown"))].append(row)
    out = []
    for key in sorted(grouped):
        group = grouped[key]
        record: dict[str, Any] = {group_key: key, "count": len(group)}
        for metric in METRIC_FIELDS:
            record[metric] = finite_mean(group, metric)
        out.append(record)
    return out


def aggregate_by_keys(rows: list[dict[str, Any]], group_keys: list[str]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[tuple(str(row.get(key, "unknown")) for key in group_keys)].append(row)
    out = []
    for key_tuple in sorted(grouped):
        group = grouped[key_tuple]
        record: dict[str, Any] = {key: value for key, value in zip(group_keys, key_tuple)}
        record["count"] = len(group)
        for metric in METRIC_FIELDS:
            record[metric] = finite_mean(group, metric)
        out.append(record)
    return out


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_metric_outputs(paths: dict[str, Path], metric_rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    test_fields = ["sample_id", "case_id", "scene_id", "speaker_id", "method", *METRIC_FIELDS]
    write_csv(paths["test_metrics"], metric_rows, test_fields)

    comparison_rows = aggregate(metric_rows, "method")
    write_csv(paths["baseline_comparison"], comparison_rows, ["method", "count", *METRIC_FIELDS])

    model_rows = [row for row in metric_rows if row.get("method") == "model_restored"]
    scene_rows = aggregate(model_rows, "scene_id")
    speaker_rows = aggregate(model_rows, "speaker_id")
    write_csv(paths["metrics_by_scene"], scene_rows, ["scene_id", "count", *METRIC_FIELDS])
    write_csv(paths["metrics_by_speaker"], speaker_rows, ["speaker_id", "count", *METRIC_FIELDS])

    return {
        "comparison": comparison_rows,
        "scene": scene_rows,
        "speaker": speaker_rows,
    }


def write_multi_split_metric_outputs(
    paths: dict[str, Path],
    split_metric_rows: dict[str, list[dict[str, Any]]],
) -> dict[str, list[dict[str, Any]]]:
    metric_fields = ["sample_id", "case_id", "scene_id", "speaker_id", "method", *METRIC_FIELDS]
    all_rows: list[dict[str, Any]] = []
    for split, rows in split_metric_rows.items():
        split_path = paths.get(f"{split}_metrics")
        if split_path is not None:
            write_csv(split_path, rows, metric_fields)
        for row in rows:
            enriched = dict(row)
            enriched["split"] = split
            all_rows.append(enriched)

    by_split = aggregate_by_keys(all_rows, ["split", "method"])
    by_split_scene = aggregate_by_keys(
        [row for row in all_rows if row.get("method") == "model_restored"],
        ["split", "scene_id"],
    )
    by_split_speaker = aggregate_by_keys(
        [row for row in all_rows if row.get("method") == "model_restored"],
        ["split", "speaker_id"],
    )
    write_csv(paths["metrics_by_split"], by_split, ["split", "method", "count", *METRIC_FIELDS])
    write_csv(paths["metrics_by_split_scene"], by_split_scene, ["split", "scene_id", "count", *METRIC_FIELDS])
    write_csv(paths["metrics_by_split_speaker"], by_split_speaker, ["split", "speaker_id", "count", *METRIC_FIELDS])

    test_rows = split_metric_rows.get("test") or next(iter(split_metric_rows.values()), [])
    single_summary = write_metric_outputs(paths, test_rows)
    return {
        **single_summary,
        "by_split": by_split,
        "by_split_scene": by_split_scene,
        "by_split_speaker": by_split_speaker,
    }


def rows_by_method(metric_rows: list[dict[str, Any]]) -> dict[str, dict[str, dict[str, Any]]]:
    out: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in metric_rows:
        out[row["method"]][row["sample_id"]] = row
    return out


def paired_improvement_rows(metric_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_method = rows_by_method(metric_rows)
    h1 = by_method.get("h1_mag", {})
    model = by_method.get("model_restored", {})
    out = []
    for sample_id in sorted(set(h1) & set(model)):
        base = h1[sample_id]
        restored = model[sample_id]
        row = {
            "sample_id": sample_id,
            "case_id": restored["case_id"],
            "scene_id": restored["scene_id"],
            "speaker_id": restored["speaker_id"],
        }
        for metric in METRIC_FIELDS:
            row[f"h1_mag_{metric}"] = base[metric]
            row[f"model_{metric}"] = restored[metric]
            row[f"delta_{metric}"] = float(restored[metric]) - float(base[metric])
        out.append(row)
    return out
