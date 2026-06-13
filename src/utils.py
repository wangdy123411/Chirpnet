from __future__ import annotations

import csv
import math
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable


DEFAULT_CONFIG: dict[str, Any] = {
    "data_root": "D:/Data/RealWorld/6-05 新声音数据集",
    "output_root": "D:/Data/RealWorld/6-05 新声音数据集/WAVS",
    "file_pattern": "**/*.csv",
    "exclude_dirs": ["WAVS"],
    "csv": {
        "ch1_index": 0,
        "ch2_index": 1,
        "header_contains_time_info": True,
        "no_time_column": True,
        "max_header_lines_to_inspect": 10,
        "max_data_start_probe_lines": 200,
        "fallback_sample_rate": None,
        "min_duration_sec": 0.001,
    },
    "metadata": {
        "parse_filename_tokens": True,
        "voice_speaker_patterns": [
            "m1",
            "m2",
            "w1",
            "w2",
            "man1",
            "man2",
            "woman1",
            "woman2",
        ],
        "chirp_keywords": ["chirp", "sweep", "扫频", "线性调频"],
        "silence_keywords": [
            "silence",
            "silent",
            "noise",
            "background",
            "bg",
            "no_voice",
            "无语音",
            "背景噪",
            "静音",
            "slience",
        ],
        "inferred_voice_rules": [],
    },
    "scene": {
        "scene_id_fields": [
            "concrete_group",
            "carrier_khz_from_name",
            "level_db",
            "position_raw",
        ],
        "infer_missing_level_from_voice_scene": True,
    },
    "report": {
        "max_error_examples": 50,
        "too_few_voice_threshold": 10,
        "most_scenes_have_chirp_ratio": 0.6,
    },
    "processing": {
        "process_voice": True,
        "process_chirp_signal": False,
        "process_silence_signal": False,
        "overwrite": False,
    },
    "carrier": {
        "use_filename_nominal": True,
        "search_margin_hz": 3000,
        "fallback_search_low_hz": 30000,
        "fallback_search_high_hz": 80000,
        "bandpass_width_hz": 12000,
        "zoom_width_hz": 10000,
        "welch_nperseg": 262144,
        "scene_search_overrides": {
            "enabled": False,
            "rules": {},
        },
        "case_carrier_overrides": {
            "enabled": False,
            "rules": {},
        },
    },
    "audio": {
        "analysis_sample_rate": 16000,
        "voice_lpf_hz": 8000,
        "mic_highpass_hz": 50,
        "mic_lowpass_hz": 8000,
        "normalize_method": "peak_and_rms_safe",
        "target_rms": 0.1,
        "peak_limit": 0.98,
    },
    "visuals": {
        "enabled": True,
        "max_plot_seconds": 8,
        "n_fft": 1024,
        "hop_length": 256,
        "max_visual_cases": None,
    },
    "metrics": {
        "enabled": True,
        "compute_corr": True,
        "compute_mel_cosine": True,
        "compute_lsd": True,
        "compute_si_sdr": True,
        "max_lag_seconds": 1.0,
    },
    "dataset": {
        "sample_rate": 16000,
        "window_seconds": 4.0,
        "window_samples": 64000,
        "hop_seconds": 2.0,
        "hop_samples": 32000,
        "min_valid_seconds": 3.5,
        "input_channels": 3,
        "random_seed": 2026,
    },
    "train": {
        "split_file": "D:/Data/RealWorld/6-05 鏂板０闊虫暟鎹泦/WAVS/Datasets/H1_Baseline_v1/splits/debug_random_split.json",
        "batch_size": 4,
        "num_workers": 2,
        "max_epochs": 50,
        "learning_rate": 0.0002,
        "weight_decay": 0.00001,
        "optimizer": "adamw",
        "grad_clip_norm": 5.0,
        "seed": 2026,
        "device": "cuda",
        "save_every_epoch": False,
        "early_stopping_patience": 8,
    },
}


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(config_path: str | Path) -> dict[str, Any]:
    path = Path(config_path)
    config = DEFAULT_CONFIG
    if path.exists():
        import yaml

        loaded = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        config = deep_merge(DEFAULT_CONFIG, loaded)

    config["data_root"] = str(Path(config["data_root"]))
    config["output_root"] = str(Path(config["output_root"]))
    return config


def output_paths(config: dict[str, Any]) -> dict[str, Path]:
    root = Path(config["output_root"])
    manifests = root / "Manifests"
    reports = root / "Reports"
    logs = root / "Logs"
    return {
        "output_root": root,
        "manifests": manifests,
        "reports": reports,
        "logs": logs,
        "audio": root / "Audio",
        "features": root / "Features",
        "visuals": root / "Visuals",
        "manifest_all": manifests / "manifest_all.csv",
        "manifest_voice": manifests / "manifest_voice.csv",
        "manifest_chirp": manifests / "manifest_chirp.csv",
        "manifest_silence": manifests / "manifest_silence.csv",
        "manifest_unknown": manifests / "manifest_unknown.csv",
        "manifest_voice_preprocessed": manifests / "manifest_voice_preprocessed.csv",
        "report_zh": reports / "dataset_overview_zh.md",
        "voice_preprocess_report": reports / "voice_preprocess_report_zh.md",
        "carrier_range_override_report": reports / "carrier_range_override_report_zh.md",
        "scan_log": logs / "scan_log.csv",
        "failed_scan": logs / "failed_scan.csv",
        "preprocess_voice_log": logs / "preprocess_voice_log.csv",
        "failed_preprocess_voice": logs / "failed_preprocess_voice.csv",
    }


def ensure_output_dirs(config: dict[str, Any]) -> None:
    paths = output_paths(config)
    for key in ("manifests", "reports", "logs"):
        paths[key].mkdir(parents=True, exist_ok=True)


def assert_can_write(path: Path, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} already exists. Re-run with --overwrite to replace it.")


def write_csv_rows(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: normalize_cell(row.get(field)) for field in fieldnames})


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    csv.field_size_limit(max(csv.field_size_limit(), 10_000_000))
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def normalize_cell(value: Any) -> Any:
    if value is None:
        return "unknown"
    if isinstance(value, float) and math.isnan(value):
        return "NaN"
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, list):
        return join_warnings(value)
    return value


def now_local_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def unique_preserve_order(items: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return out


def join_warnings(warnings: Iterable[str] | str | None) -> str:
    if warnings is None:
        return ""
    if isinstance(warnings, str):
        return warnings
    return ";".join(unique_preserve_order(str(item) for item in warnings if item))


def append_warning(row: dict[str, Any], warning: str) -> None:
    existing = row.get("warning", "")
    parts = [part for part in str(existing).split(";") if part]
    parts.append(warning)
    row["warning"] = join_warnings(parts)


def is_missing(value: Any) -> bool:
    if value is None:
        return True
    text = str(value).strip()
    return text == "" or text.lower() in {"nan", "unknown", "none", "null"}


def to_float(value: Any) -> float | None:
    if is_missing(value):
        return None
    try:
        return float(str(value).strip())
    except ValueError:
        return None


def format_numeric(value: Any, decimals: int = 6) -> str:
    number = to_float(value)
    if number is None:
        return "NaN"
    if abs(number - round(number)) < 1e-9:
        return str(int(round(number)))
    if 0 < abs(number) < 10 ** (-decimals):
        return f"{number:.12g}"
    return f"{number:.{decimals}f}".rstrip("0").rstrip(".")


def format_duration(value: Any) -> str:
    number = to_float(value)
    if number is None:
        return "NaN"
    return f"{number:.3f}"


def safe_id_part(value: Any) -> str:
    if is_missing(value):
        text = "unknown"
    else:
        text = str(value).strip()
    text = re.sub(r"\s+", "_", text)
    text = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", text)
    text = re.sub(r"_+", "_", text)
    return text.strip("._") or "unknown"


def format_take_id(value: Any) -> str:
    if is_missing(value):
        return "unknown"
    text = str(value).strip()
    if re.fullmatch(r"\d+", text):
        return f"{int(text):03d}"
    return safe_id_part(text)


def make_scene_id(row: dict[str, Any]) -> str:
    group = safe_id_part(row.get("concrete_group"))
    carrier = format_numeric(row.get("carrier_khz_from_name"))
    level = format_numeric(row.get("level_db"), decimals=3)
    position = safe_id_part(row.get("position_raw"))
    carrier_part = f"{carrier}kHz" if carrier != "NaN" else "unknown_kHz"
    level_part = f"{level}dB" if level != "NaN" else "unknown_dB"
    return safe_id_part(f"{group}_{carrier_part}_{level_part}_{position}")


def markdown_table(headers: list[str], rows: Iterable[Iterable[Any]]) -> str:
    materialized = [list(row) for row in rows]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    if not materialized:
        lines.append("| " + " | ".join(["(无)"] + [""] * (len(headers) - 1)) + " |")
        return "\n".join(lines)

    for row in materialized:
        cells = []
        for cell in row:
            text = "" if cell is None else str(cell)
            text = text.replace("\n", " ").replace("|", "\\|")
            cells.append(text)
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
