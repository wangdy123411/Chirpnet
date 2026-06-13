from __future__ import annotations

import json
import random
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from .utils import (
    format_numeric,
    is_missing,
    now_local_iso,
    output_paths,
    read_csv_rows,
    safe_id_part,
    to_float,
    write_csv_rows,
)


EXCLUDE_REASON = "uncertain_carrier_41p4_or_45p6_pending_manual_check"

EXCLUSION_FIELDS = [
    "exclude_from_training",
    "exclude_reason",
    "carrier_status",
    "training_pool",
]

DATASET_MANIFEST_FIELDS = [
    "sample_id",
    "case_id",
    "scene_id",
    "concrete_group",
    "speaker_id",
    "take_id",
    "segment_index",
    "start_sample",
    "end_sample",
    "duration_sec",
    "sample_rate",
    "input_path",
    "target_path",
    "meta_path",
    "carrier_nominal_hz",
    "carrier_estimated_hz",
    "carrier_offset_hz",
    "carrier_status",
    "sideband_snr_4k",
    "sideband_snr_8k",
    "mel_cosine",
    "corr_envelope",
    "split_debug",
    "split_speaker_w2",
    "split_leave_one_scene_out",
]

CASE_MANIFEST_FIELDS = [
    "case_id",
    "scene_id",
    "concrete_group",
    "speaker_id",
    "take_id",
    "segment_count",
    "sample_ids",
    "h1_audio_3ch_npy_path",
    "mic_ref_npy_path",
    "carrier_nominal_hz",
    "carrier_estimated_hz",
    "carrier_offset_hz",
    "carrier_status",
    "sideband_snr_4k",
    "sideband_snr_8k",
    "mel_cosine",
    "corr_envelope",
]

DATASET_LOG_FIELDS = [
    "case_id",
    "scene_id",
    "status",
    "segment_count",
    "warning",
]

FAILED_DATASET_FIELDS = [
    "case_id",
    "stage",
    "error_message",
]


@dataclass
class H1DatasetSummary:
    cases: int
    segments: int
    excluded_cases: int
    dataset_root: Path
    report_path: Path

    def to_console_text(self) -> str:
        return "\n".join(
            [
                f"H1_Baseline_v1 cases: {self.cases}",
                f"H1_Baseline_v1 segments: {self.segments}",
                f"excluded special carrier cases: {self.excluded_cases}",
                f"dataset root: {self.dataset_root}",
                f"dataset report: {self.report_path}",
            ]
        )


def h1_dataset_paths(config: dict[str, Any]) -> dict[str, Path]:
    root = output_paths(config)["output_root"] / "Datasets" / "H1_Baseline_v1"
    return {
        "root": root,
        "samples": root / "samples",
        "inputs": root / "samples" / "inputs",
        "targets": root / "samples" / "targets",
        "meta": root / "samples" / "meta",
        "manifests": root / "manifests",
        "dataset_manifest": root / "manifests" / "dataset_manifest.csv",
        "case_manifest": root / "manifests" / "case_manifest.csv",
        "dataset_excluded_cases": root / "manifests" / "excluded_cases.csv",
        "splits": root / "splits",
        "debug_split": root / "splits" / "debug_random_split.json",
        "speaker_split": root / "splits" / "speaker_split_w2_test.json",
        "loso": root / "splits" / "leave_one_scene_out",
        "reports": root / "reports",
        "dataset_report": root / "reports" / "dataset_builder_report_zh.md",
        "logs": root / "logs",
        "dataset_log": root / "logs" / "dataset_builder_log.csv",
        "failed_dataset_cases": root / "logs" / "failed_dataset_cases.csv",
    }


def ensure_h1_dataset_dirs(paths: dict[str, Path]) -> None:
    for key in ("inputs", "targets", "meta", "manifests", "splits", "loso", "reports", "logs"):
        paths[key].mkdir(parents=True, exist_ok=True)


def special_carrier_case_ids(config: dict[str, Any]) -> list[str]:
    rules = config.get("carrier", {}).get("case_carrier_overrides", {}).get("rules", {})
    ids = sorted(str(case_id) for case_id in rules)
    if ids:
        return ids
    scene = "15cm_block_02_41.4kHz_65dB_15cms"
    return [f"{scene}_w2_{idx:03d}" for idx in range(13, 28)]


def bool_from_cell(value: Any) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes", "y"}


def csv_float_text(value: Any) -> str:
    return format_numeric(value, decimals=6)


def markdown_table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    if not rows:
        rows = [["无"] + [""] * (len(headers) - 1)]
    for row in rows:
        cells = []
        for cell in row:
            text = "" if cell is None else str(cell)
            cells.append(text.replace("\n", " ").replace("|", "\\|"))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def copy_manifest_backup_once(source: Path, backup: Path) -> None:
    if not backup.exists():
        backup.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, backup)


def mark_special_carrier_exclusions(config: dict[str, Any], overwrite: bool = False) -> H1DatasetSummary:
    paths = output_paths(config)
    manifest_path = paths["manifest_voice_preprocessed"]
    if not manifest_path.exists():
        raise FileNotFoundError(f"Voice preprocessed manifest not found: {manifest_path}")

    backup_path = paths["manifests"] / "manifest_voice_preprocessed_before_training_exclusion.csv"
    if overwrite and backup_path.exists():
        # Keep the first clean backup when it already exists; it is more useful for auditing.
        pass
    copy_manifest_backup_once(manifest_path, backup_path)

    special_ids = set(special_carrier_case_ids(config))
    rows = read_csv_rows(manifest_path)
    fieldnames = list(rows[0].keys()) if rows else []
    for field in EXCLUSION_FIELDS:
        if field not in fieldnames:
            fieldnames.append(field)

    excluded_rows = []
    for row in rows:
        case_id = row.get("case_id", "")
        if case_id in special_ids:
            row["exclude_from_training"] = "true"
            row["exclude_reason"] = EXCLUDE_REASON
            row["carrier_status"] = "pending_manual_check"
            row["training_pool"] = "excluded_special_carrier"
            excluded_rows.append(row)
        else:
            row["exclude_from_training"] = "false"
            row["exclude_reason"] = ""
            row["carrier_status"] = "normal"
            row["training_pool"] = "h1_baseline_v1"

    write_csv_rows(manifest_path, rows, fieldnames)
    excluded_path = paths["manifests"] / "excluded_special_carrier_cases.csv"
    write_csv_rows(excluded_path, excluded_rows, fieldnames)

    dataset_paths = h1_dataset_paths(config)
    return H1DatasetSummary(
        cases=len(rows) - len(excluded_rows),
        segments=0,
        excluded_cases=len(excluded_rows),
        dataset_root=dataset_paths["root"],
        report_path=dataset_paths["dataset_report"],
    )


def dataset_config(config: dict[str, Any]) -> dict[str, Any]:
    defaults = {
        "sample_rate": 16000,
        "window_seconds": 4.0,
        "window_samples": 64000,
        "hop_seconds": 2.0,
        "hop_samples": 32000,
        "min_valid_seconds": 3.5,
        "input_channels": 3,
        "random_seed": 2026,
    }
    merged = dict(defaults)
    merged.update(config.get("dataset", {}))
    if "window_samples" not in config.get("dataset", {}):
        merged["window_samples"] = int(round(float(merged["window_seconds"]) * int(merged["sample_rate"])))
    if "hop_samples" not in config.get("dataset", {}):
        merged["hop_samples"] = int(round(float(merged["hop_seconds"]) * int(merged["sample_rate"])))
    return merged


def valid_training_row(row: dict[str, Any], special_ids: set[str]) -> tuple[bool, str]:
    if row.get("preprocess_status") != "success":
        return False, "preprocess_status_not_success"
    if bool_from_cell(row.get("exclude_from_training", "false")):
        return False, "exclude_from_training_true"
    if row.get("case_id") in special_ids:
        return False, "special_carrier_case_guard"
    input_path = Path(row.get("h1_audio_3ch_npy_path", ""))
    target_path = Path(row.get("mic_ref_npy_path", ""))
    if not input_path.exists():
        return False, "missing_h1_audio_3ch_npy"
    if not target_path.exists():
        return False, "missing_mic_ref_npy"
    return True, ""


def load_input_target(input_path: Path, target_path: Path) -> tuple[np.ndarray, np.ndarray]:
    x = np.load(input_path).astype(np.float32, copy=False)
    y = np.load(target_path).astype(np.float32, copy=False)
    if x.ndim != 2 or x.shape[0] != 3:
        raise ValueError(f"Expected input shape [3, T], got {x.shape}")
    if y.ndim == 1:
        y = y[None, :]
    if y.ndim != 2 or y.shape[0] != 1:
        raise ValueError(f"Expected target shape [T] or [1, T], got {y.shape}")
    length = min(x.shape[-1], y.shape[-1])
    if length <= 0:
        raise ValueError("Empty input/target")
    return x[:, :length], y[:, :length]


def segment_starts(total_length: int, window: int, hop: int, min_valid: int) -> list[tuple[int, int]]:
    starts: list[tuple[int, int]] = []
    start = 0
    while start + window <= total_length:
        starts.append((start, start + window))
        start += hop
    if starts:
        tail_start = starts[-1][0] + hop
    else:
        tail_start = 0
    if tail_start < total_length:
        valid = total_length - tail_start
        if valid >= min_valid and tail_start + window > total_length:
            starts.append((tail_start, total_length))
    return starts


def write_segment(
    sample_id: str,
    x: np.ndarray,
    y: np.ndarray,
    start: int,
    end: int,
    window: int,
    paths: dict[str, Path],
) -> tuple[Path, Path]:
    input_segment = np.zeros((3, window), dtype=np.float32)
    target_segment = np.zeros((1, window), dtype=np.float32)
    valid = end - start
    input_segment[:, :valid] = x[:, start:end]
    target_segment[:, :valid] = y[:, start:end]

    input_path = paths["inputs"] / f"{sample_id}_input.npy"
    target_path = paths["targets"] / f"{sample_id}_target.npy"
    np.save(input_path, input_segment)
    np.save(target_path, target_segment)
    return input_path, target_path


def build_h1_baseline_dataset(config: dict[str, Any], overwrite: bool = False) -> H1DatasetSummary:
    source_paths = output_paths(config)
    manifest_path = source_paths["manifest_voice_preprocessed"]
    if not manifest_path.exists():
        raise FileNotFoundError(f"Voice preprocessed manifest not found: {manifest_path}")

    paths = h1_dataset_paths(config)
    if overwrite and paths["root"].exists():
        resolved = paths["root"].resolve()
        expected = (source_paths["output_root"] / "Datasets" / "H1_Baseline_v1").resolve()
        if resolved != expected:
            raise RuntimeError(f"Refusing to delete unexpected dataset path: {resolved}")
        shutil.rmtree(paths["root"])
    ensure_h1_dataset_dirs(paths)

    rows = read_csv_rows(manifest_path)
    special_ids = set(special_carrier_case_ids(config))
    cfg = dataset_config(config)
    sample_rate = int(cfg["sample_rate"])
    window = int(cfg["window_samples"])
    hop = int(cfg["hop_samples"])
    min_valid = int(round(float(cfg["min_valid_seconds"]) * sample_rate))

    dataset_rows: list[dict[str, Any]] = []
    case_rows: list[dict[str, Any]] = []
    log_rows: list[dict[str, Any]] = []
    failed_rows: list[dict[str, Any]] = []
    case_sample_ids: dict[str, list[str]] = defaultdict(list)

    for row in rows:
        case_id = row.get("case_id", "")
        ok, reason = valid_training_row(row, special_ids)
        if not ok:
            if reason.startswith("missing"):
                failed_rows.append({"case_id": case_id, "stage": "input_check", "error_message": reason})
            continue

        try:
            input_source = Path(row["h1_audio_3ch_npy_path"])
            target_source = Path(row["mic_ref_npy_path"])
            x, y = load_input_target(input_source, target_source)
            starts = segment_starts(x.shape[-1], window, hop, min_valid)
            if not starts:
                raise ValueError(f"No valid {window}-sample segment from length {x.shape[-1]}")

            for segment_index, (start, end) in enumerate(starts):
                sample_id = f"{case_id}_seg{segment_index:03d}"
                input_path, target_path = write_segment(sample_id, x, y, start, end, window, paths)
                meta_path = paths["meta"] / f"{sample_id}_meta.json"
                duration_sec = window / sample_rate
                manifest_row = {
                    "sample_id": sample_id,
                    "case_id": case_id,
                    "scene_id": row.get("scene_id", ""),
                    "concrete_group": row.get("concrete_group", ""),
                    "speaker_id": row.get("speaker_id", ""),
                    "take_id": row.get("take_id", ""),
                    "segment_index": segment_index,
                    "start_sample": start,
                    "end_sample": start + window,
                    "duration_sec": f"{duration_sec:.6f}",
                    "sample_rate": sample_rate,
                    "input_path": str(input_path),
                    "target_path": str(target_path),
                    "meta_path": str(meta_path),
                    "carrier_nominal_hz": csv_float_text(row.get("carrier_nominal_hz")),
                    "carrier_estimated_hz": csv_float_text(row.get("carrier_estimated_hz")),
                    "carrier_offset_hz": csv_float_text(row.get("carrier_offset_hz")),
                    "carrier_status": row.get("carrier_status", "normal"),
                    "sideband_snr_4k": csv_float_text(row.get("sideband_snr_4k")),
                    "sideband_snr_8k": csv_float_text(row.get("sideband_snr_8k")),
                    "mel_cosine": csv_float_text(row.get("mel_cosine")),
                    "corr_envelope": csv_float_text(row.get("corr_envelope")),
                    "split_debug": "",
                    "split_speaker_w2": "",
                    "split_leave_one_scene_out": "",
                }
                meta = {
                    "sample_id": sample_id,
                    "case_id": case_id,
                    "scene_id": row.get("scene_id", ""),
                    "concrete_group": row.get("concrete_group", ""),
                    "speaker_id": row.get("speaker_id", ""),
                    "take_id": row.get("take_id", ""),
                    "segment_index": segment_index,
                    "start_sample": start,
                    "end_sample": start + window,
                    "start_time_sec": start / sample_rate,
                    "end_time_sec": (start + window) / sample_rate,
                    "sample_rate": sample_rate,
                    "carrier_estimated_hz": to_float(row.get("carrier_estimated_hz")) or 0.0,
                    "carrier_nominal_hz": to_float(row.get("carrier_nominal_hz")) or 0.0,
                    "carrier_offset_hz": to_float(row.get("carrier_offset_hz")) or 0.0,
                    "carrier_status": row.get("carrier_status", "normal"),
                    "sideband_snr_4k": to_float(row.get("sideband_snr_4k")) or 0.0,
                    "sideband_snr_8k": to_float(row.get("sideband_snr_8k")) or 0.0,
                    "mel_cosine": to_float(row.get("mel_cosine")) or 0.0,
                    "corr_envelope": to_float(row.get("corr_envelope")) or 0.0,
                    "input_path": str(input_path),
                    "target_path": str(target_path),
                }
                meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
                dataset_rows.append(manifest_row)
                case_sample_ids[case_id].append(sample_id)

            case_rows.append(
                {
                    "case_id": case_id,
                    "scene_id": row.get("scene_id", ""),
                    "concrete_group": row.get("concrete_group", ""),
                    "speaker_id": row.get("speaker_id", ""),
                    "take_id": row.get("take_id", ""),
                    "segment_count": len(starts),
                    "sample_ids": ";".join(case_sample_ids[case_id]),
                    "h1_audio_3ch_npy_path": row.get("h1_audio_3ch_npy_path", ""),
                    "mic_ref_npy_path": row.get("mic_ref_npy_path", ""),
                    "carrier_nominal_hz": csv_float_text(row.get("carrier_nominal_hz")),
                    "carrier_estimated_hz": csv_float_text(row.get("carrier_estimated_hz")),
                    "carrier_offset_hz": csv_float_text(row.get("carrier_offset_hz")),
                    "carrier_status": row.get("carrier_status", "normal"),
                    "sideband_snr_4k": csv_float_text(row.get("sideband_snr_4k")),
                    "sideband_snr_8k": csv_float_text(row.get("sideband_snr_8k")),
                    "mel_cosine": csv_float_text(row.get("mel_cosine")),
                    "corr_envelope": csv_float_text(row.get("corr_envelope")),
                }
            )
            log_rows.append(
                {
                    "case_id": case_id,
                    "scene_id": row.get("scene_id", ""),
                    "status": "success",
                    "segment_count": len(starts),
                    "warning": "",
                }
            )
        except Exception as exc:  # noqa: BLE001 - per-case failure must not stop the dataset build.
            failed_rows.append({"case_id": case_id, "stage": "build_case", "error_message": repr(exc)})
            log_rows.append(
                {
                    "case_id": case_id,
                    "scene_id": row.get("scene_id", ""),
                    "status": "failed",
                    "segment_count": 0,
                    "warning": repr(exc),
                }
            )

    write_csv_rows(paths["dataset_manifest"], dataset_rows, DATASET_MANIFEST_FIELDS)
    write_csv_rows(paths["case_manifest"], case_rows, CASE_MANIFEST_FIELDS)
    write_csv_rows(paths["dataset_log"], log_rows, DATASET_LOG_FIELDS)
    write_csv_rows(paths["failed_dataset_cases"], failed_rows, FAILED_DATASET_FIELDS)

    excluded_source = source_paths["manifests"] / "excluded_special_carrier_cases.csv"
    if excluded_source.exists():
        shutil.copy2(excluded_source, paths["dataset_excluded_cases"])
    else:
        write_csv_rows(paths["dataset_excluded_cases"], [], list(rows[0].keys()) if rows else [])

    generate_dataset_builder_report(config)
    return H1DatasetSummary(
        cases=len(case_rows),
        segments=len(dataset_rows),
        excluded_cases=len(special_ids),
        dataset_root=paths["root"],
        report_path=paths["dataset_report"],
    )


def read_dataset_manifest(config: dict[str, Any]) -> list[dict[str, str]]:
    path = h1_dataset_paths(config)["dataset_manifest"]
    if not path.exists():
        raise FileNotFoundError(f"Dataset manifest not found: {path}")
    return read_csv_rows(path)


def group_sample_ids_by(rows: list[dict[str, str]], key: str) -> dict[str, list[str]]:
    grouped: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        grouped[row.get(key, "unknown")].append(row["sample_id"])
    return dict(grouped)


def case_ids_for(rows: list[dict[str, str]], sample_ids: set[str]) -> list[str]:
    return sorted({row["case_id"] for row in rows if row["sample_id"] in sample_ids})


def sample_ids_for_cases(case_to_samples: dict[str, list[str]], case_ids: list[str]) -> list[str]:
    out: list[str] = []
    for case_id in case_ids:
        out.extend(case_to_samples.get(case_id, []))
    return out


def split_cases_random(case_ids: list[str], seed: int) -> tuple[list[str], list[str], list[str]]:
    shuffled = list(case_ids)
    random.Random(seed).shuffle(shuffled)
    n = len(shuffled)
    n_train = int(round(n * 0.8))
    n_val = int(round(n * 0.1))
    train = sorted(shuffled[:n_train])
    val = sorted(shuffled[n_train : n_train + n_val])
    test = sorted(shuffled[n_train + n_val :])
    return train, val, test


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def create_h1_baseline_splits(config: dict[str, Any]) -> H1DatasetSummary:
    paths = h1_dataset_paths(config)
    ensure_h1_dataset_dirs(paths)
    rows = read_dataset_manifest(config)
    seed = int(dataset_config(config).get("random_seed", 2026))
    case_to_samples = group_sample_ids_by(rows, "case_id")
    scene_to_cases: dict[str, set[str]] = defaultdict(set)
    speaker_to_cases: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        scene_to_cases[row.get("scene_id", "unknown")].add(row["case_id"])
        speaker_to_cases[row.get("speaker_id", "unknown")].add(row["case_id"])

    all_case_ids = sorted(case_to_samples)
    debug_train, debug_val, debug_test = split_cases_random(all_case_ids, seed)
    debug_payload = {
        "split_name": "debug_random_split",
        "level": "case",
        "seed": seed,
        "train_case_ids": debug_train,
        "val_case_ids": debug_val,
        "test_case_ids": debug_test,
        "train_sample_ids": sample_ids_for_cases(case_to_samples, debug_train),
        "val_sample_ids": sample_ids_for_cases(case_to_samples, debug_val),
        "test_sample_ids": sample_ids_for_cases(case_to_samples, debug_test),
    }
    write_json(paths["debug_split"], debug_payload)

    speaker_train = sorted(speaker_to_cases.get("m1", set()) | speaker_to_cases.get("m2", set()))
    speaker_val = sorted(speaker_to_cases.get("w1", set()))
    speaker_test = sorted(speaker_to_cases.get("w2", set()))
    speaker_payload = {
        "split_name": "speaker_split_w2_test",
        "level": "speaker",
        "train_speakers": ["m1", "m2"],
        "val_speakers": ["w1"],
        "test_speakers": ["w2"],
        "missing_speaker_warnings": [
            speaker for speaker in ["m1", "m2", "w1", "w2"] if speaker not in speaker_to_cases
        ],
        "train_case_ids": speaker_train,
        "val_case_ids": speaker_val,
        "test_case_ids": speaker_test,
        "train_sample_ids": sample_ids_for_cases(case_to_samples, speaker_train),
        "val_sample_ids": sample_ids_for_cases(case_to_samples, speaker_val),
        "test_sample_ids": sample_ids_for_cases(case_to_samples, speaker_test),
    }
    write_json(paths["speaker_split"], speaker_payload)

    rng = random.Random(seed)
    scenes = sorted(scene_to_cases)
    for scene_id in scenes:
        candidates = [scene for scene in scenes if scene != scene_id]
        val_scene = rng.choice(candidates) if candidates else ""
        train_scenes = [scene for scene in scenes if scene not in {scene_id, val_scene}]
        train_cases = sorted(set().union(*(scene_to_cases[scene] for scene in train_scenes))) if train_scenes else []
        val_cases = sorted(scene_to_cases[val_scene]) if val_scene else []
        test_cases = sorted(scene_to_cases[scene_id])
        payload = {
            "split_name": "leave_one_scene_out",
            "level": "scene",
            "seed": seed,
            "test_scene_id": scene_id,
            "val_scene_id": val_scene,
            "train_scene_ids": train_scenes,
            "train_case_ids": train_cases,
            "val_case_ids": val_cases,
            "test_case_ids": test_cases,
            "train_sample_ids": sample_ids_for_cases(case_to_samples, train_cases),
            "val_sample_ids": sample_ids_for_cases(case_to_samples, val_cases),
            "test_sample_ids": sample_ids_for_cases(case_to_samples, test_cases),
        }
        write_json(paths["loso"] / f"test_{safe_id_part(scene_id)}.json", payload)

    debug_by_case: dict[str, str] = {}
    for split_name, ids in (("train", debug_train), ("val", debug_val), ("test", debug_test)):
        for case_id in ids:
            debug_by_case[case_id] = split_name
    speaker_by_case: dict[str, str] = {}
    for split_name, ids in (("train", speaker_train), ("val", speaker_val), ("test", speaker_test)):
        for case_id in ids:
            speaker_by_case[case_id] = split_name
    for row in rows:
        row["split_debug"] = debug_by_case.get(row["case_id"], "")
        row["split_speaker_w2"] = speaker_by_case.get(row["case_id"], "")
        row["split_leave_one_scene_out"] = "per_fold_json"
    write_csv_rows(paths["dataset_manifest"], rows, DATASET_MANIFEST_FIELDS)

    generate_dataset_builder_report(config)
    return H1DatasetSummary(
        cases=len(all_case_ids),
        segments=len(rows),
        excluded_cases=len(special_carrier_case_ids(config)),
        dataset_root=paths["root"],
        report_path=paths["dataset_report"],
    )


def load_split(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def no_case_leak(split_payload: dict[str, Any]) -> bool:
    train = set(split_payload.get("train_case_ids", []))
    val = set(split_payload.get("val_case_ids", []))
    test = set(split_payload.get("test_case_ids", []))
    return not (train & val or train & test or val & test)


def no_scene_leak_loso(split_payload: dict[str, Any]) -> bool:
    test_scene = split_payload.get("test_scene_id", "")
    val_scene = split_payload.get("val_scene_id", "")
    train_scenes = set(split_payload.get("train_scene_ids", []))
    return test_scene not in train_scenes and test_scene != val_scene and val_scene not in train_scenes


def count_by(rows: list[dict[str, str]], key: str) -> list[list[Any]]:
    grouped: dict[str, dict[str, int]] = defaultdict(lambda: {"case": 0, "segment": 0})
    seen_cases: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        value = row.get(key, "unknown")
        grouped[value]["segment"] += 1
        seen_cases[value].add(row["case_id"])
    out = []
    for value in sorted(grouped):
        out.append([value, len(seen_cases[value]), grouped[value]["segment"]])
    return out


def split_count_table(payload: dict[str, Any]) -> list[list[Any]]:
    return [
        ["train", len(payload.get("train_case_ids", [])), len(payload.get("train_sample_ids", []))],
        ["val", len(payload.get("val_case_ids", [])), len(payload.get("val_sample_ids", []))],
        ["test", len(payload.get("test_case_ids", [])), len(payload.get("test_sample_ids", []))],
    ]


def generate_dataset_builder_report(config: dict[str, Any]) -> Path:
    paths = h1_dataset_paths(config)
    rows = read_csv_rows(paths["dataset_manifest"]) if paths["dataset_manifest"].exists() else []
    source_paths = output_paths(config)
    source_rows = read_csv_rows(source_paths["manifest_voice_preprocessed"]) if source_paths["manifest_voice_preprocessed"].exists() else []
    excluded_path = source_paths["manifests"] / "excluded_special_carrier_cases.csv"
    excluded_rows = read_csv_rows(excluded_path) if excluded_path.exists() else []

    case_ids = sorted({row["case_id"] for row in rows})
    debug_payload = load_split(paths["debug_split"]) if paths["debug_split"].exists() else None
    speaker_payload = load_split(paths["speaker_split"]) if paths["speaker_split"].exists() else None
    loso_payloads = [load_split(path) for path in sorted(paths["loso"].glob("test_*.json"))]

    scene_table = markdown_table(["scene_id", "case_count", "segment_count"], count_by(rows, "scene_id"))
    speaker_table = markdown_table(["speaker_id", "case_count", "segment_count"], count_by(rows, "speaker_id"))
    debug_table = markdown_table(
        ["split", "case_count", "segment_count"],
        split_count_table(debug_payload) if debug_payload else [],
    )
    speaker_split_table = markdown_table(
        ["split", "case_count", "segment_count"],
        split_count_table(speaker_payload) if speaker_payload else [],
    )
    loso_table_rows = []
    for payload in loso_payloads:
        loso_table_rows.append(
            [
                payload.get("test_scene_id", ""),
                payload.get("val_scene_id", ""),
                len(payload.get("train_case_ids", [])),
                len(payload.get("val_case_ids", [])),
                len(payload.get("test_case_ids", [])),
                len(payload.get("train_sample_ids", [])),
                len(payload.get("val_sample_ids", [])),
                len(payload.get("test_sample_ids", [])),
                "yes" if no_case_leak(payload) and no_scene_leak_loso(payload) else "no",
            ]
        )
    loso_table = markdown_table(
        [
            "test_scene_id",
            "val_scene_id",
            "train_cases",
            "val_cases",
            "test_cases",
            "train_segments",
            "val_segments",
            "test_segments",
            "no_leak",
        ],
        loso_table_rows,
    )

    debug_no_leak = no_case_leak(debug_payload) if debug_payload else False
    speaker_no_leak = no_case_leak(speaker_payload) if speaker_payload else False
    loso_no_leak = all(no_case_leak(payload) and no_scene_leak_loso(payload) for payload in loso_payloads)

    report = f"""# H1_Baseline_v1 数据集构建报告

## 1. 概况

| 项目 | 数量 |
| --- | --- |
| 报告生成时间 | {now_local_iso()} |
| 原始 voice 数量 | {len(source_rows)} |
| 排除特殊 carrier case 数量 | {len(excluded_rows)} |
| 进入 H1_Baseline_v1 的 case 数量 | {len(case_ids)} |
| segment 总数 | {len(rows)} |
| sample_rate | {dataset_config(config)["sample_rate"]} |
| window_seconds | {dataset_config(config)["window_seconds"]} |
| hop_seconds | {dataset_config(config)["hop_seconds"]} |

本数据集只使用已完成 voice 预处理的 `[H1_I, H1_Q, H1_mag]` 三通道特征作为输入，目标为 `CH2 mic_ref`。本轮不使用 chirp，不做 FiLM，不处理 H2/H3。

## 2. 特殊 Carrier Case 排除

15 条 `w2_013` 到 `w2_027` 已标记为 `exclude_from_training=true`，原因是 `uncertain_carrier_41p4_or_45p6_pending_manual_check`。这些 case 未进入 `H1_Baseline_v1` 主训练池。

## 3. 按 Scene 统计

{scene_table}

## 4. 按 Speaker 统计

{speaker_table}

## 5. Debug Random Split

按 case_id 随机划分，固定 seed=2026。同一 case 的所有 segment 只出现在一个 split 中。

{debug_table}

case-level 无泄漏：{"yes" if debug_no_leak else "no"}

## 6. Speaker Split

默认 train=m1,m2，val=w1，test=w2。

{speaker_split_table}

case-level 无泄漏：{"yes" if speaker_no_leak else "no"}

## 7. Leave-One-Scene-Out Split

每一折按 scene_id 划分，test scene 不出现在 train/val 中，val scene 从非 test scenes 中按固定 seed 选择。

{loso_table}

scene-level 无泄漏：{"yes" if loso_no_leak else "no"}

## 8. 验收回答

1. 原始 voice 数量：{len(source_rows)}。
2. 排除了 {len(excluded_rows)} 条特殊 carrier case。
3. 最终进入 H1_Baseline_v1 的 case 数量：{len(case_ids)}。
4. segment 总数：{len(rows)}。
5. 每个 scene 的 case 和 segment 数见第 3 节。
6. 每个 speaker 的 case 和 segment 数见第 4 节。
7. debug/speaker split 均按 case_id 划分，case-level 无泄漏：{"yes" if debug_no_leak and speaker_no_leak else "no"}。
8. leave-one-scene-out 按 scene_id 划分，scene-level 无泄漏：{"yes" if loso_no_leak else "no"}。
"""
    paths["dataset_report"].parent.mkdir(parents=True, exist_ok=True)
    paths["dataset_report"].write_text(report, encoding="utf-8")
    return paths["dataset_report"]


def prepare_h1_baseline(config: dict[str, Any], overwrite: bool = False) -> H1DatasetSummary:
    mark_special_carrier_exclusions(config, overwrite=overwrite)
    build_h1_baseline_dataset(config, overwrite=overwrite)
    return create_h1_baseline_splits(config)
