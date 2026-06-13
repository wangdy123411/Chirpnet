from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from src.metrics.audio_metrics import metric_bundle
from src.models.h1_unet import restore_from_residual
from src.utils.path_utils import output_root_from_dataset

from .baseline_compare import write_metric_outputs, write_multi_split_metric_outputs


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def load_voice_manifest_by_case(cfg: dict[str, Any]) -> dict[str, dict[str, str]]:
    manifest = output_root_from_dataset(cfg) / "Manifests" / "manifest_voice_preprocessed.csv"
    return {row["case_id"]: row for row in read_csv_rows(manifest) if row.get("case_id")}


def slice_or_pad(audio: np.ndarray, start: int, length: int) -> np.ndarray:
    source = np.asarray(audio, dtype=np.float32).reshape(-1)
    out = np.zeros(length, dtype=np.float32)
    valid = max(0, min(length, source.shape[-1] - start))
    if valid > 0:
        out[:valid] = source[start : start + valid]
    return out


def hilbert_for_sample(cfg: dict[str, Any], row: dict[str, str], voice_rows: dict[str, dict[str, str]], length: int) -> np.ndarray:
    voice_row = voice_rows.get(row["case_id"], {})
    path = voice_row.get("hilbert_npy_path", "")
    if path and Path(path).exists():
        full = np.load(path).astype(np.float32)
        return slice_or_pad(full, int(row.get("start_sample", 0)), length)
    return np.zeros(length, dtype=np.float32)


@torch.no_grad()
def predict_one(model: nn.Module, x: np.ndarray, device: torch.device) -> np.ndarray:
    tensor = torch.from_numpy(x[None].astype(np.float32)).to(device)
    restored = restore_from_residual(tensor, model(tensor))
    return restored.squeeze().detach().cpu().numpy().astype(np.float32)


@torch.no_grad()
def collect_model_metrics(
    cfg: dict[str, Any],
    model: nn.Module,
    manifest_rows: dict[str, dict[str, str]],
    sample_ids: list[str],
    device: torch.device,
) -> list[dict[str, Any]]:
    model.eval()
    sample_rate = int(cfg["dataset"].get("sample_rate", 16000))
    voice_rows = load_voice_manifest_by_case(cfg)
    metric_rows: list[dict[str, Any]] = []
    for sample_id in sample_ids:
        row = manifest_rows[sample_id]
        x = np.load(row["input_path"]).astype(np.float32)
        target = np.load(row["target_path"]).astype(np.float32)
        target_1d = target[0] if target.ndim == 2 else target
        h1_mag = x[2]
        hilbert = hilbert_for_sample(cfg, row, voice_rows, len(target_1d))
        restored = predict_one(model, x, device)
        for method, pred in (("h1_mag", h1_mag), ("hilbert", hilbert), ("model_restored", restored)):
            metrics = metric_bundle(pred, target_1d, sample_rate)
            metric_rows.append(
                {
                    "sample_id": sample_id,
                    "case_id": row.get("case_id", ""),
                    "scene_id": row.get("scene_id", ""),
                    "speaker_id": row.get("speaker_id", ""),
                    "method": method,
                    **metrics,
                }
            )
    return metric_rows


@torch.no_grad()
def evaluate_model(
    cfg: dict[str, Any],
    model: nn.Module,
    manifest_rows: dict[str, dict[str, str]],
    sample_ids: list[str],
    paths: dict[str, Path],
    device: torch.device,
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    metric_rows = collect_model_metrics(cfg, model, manifest_rows, sample_ids, device)
    summaries = write_metric_outputs(paths, metric_rows)
    return metric_rows, summaries


@torch.no_grad()
def evaluate_model_by_split(
    cfg: dict[str, Any],
    model: nn.Module,
    manifest_rows: dict[str, dict[str, str]],
    split_sample_ids: dict[str, list[str]],
    paths: dict[str, Path],
    device: torch.device,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, list[dict[str, Any]]]]:
    split_metric_rows: dict[str, list[dict[str, Any]]] = {}
    for split, sample_ids in split_sample_ids.items():
        split_metric_rows[split] = collect_model_metrics(cfg, model, manifest_rows, sample_ids, device)
    summaries = write_multi_split_metric_outputs(paths, split_metric_rows)
    return split_metric_rows, summaries


def load_arrays_for_example(
    cfg: dict[str, Any],
    model: nn.Module,
    row: dict[str, str],
    device: torch.device,
) -> dict[str, np.ndarray]:
    voice_rows = load_voice_manifest_by_case(cfg)
    x = np.load(row["input_path"]).astype(np.float32)
    target = np.load(row["target_path"]).astype(np.float32)
    target_1d = target[0] if target.ndim == 2 else target
    return {
        "target": target_1d,
        "h1_mag": x[2],
        "hilbert": hilbert_for_sample(cfg, row, voice_rows, len(target_1d)),
        "restored": predict_one(model, x, device),
    }
