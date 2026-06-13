from __future__ import annotations

import argparse
import csv
import math
import shutil
import traceback
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy import signal
from scipy.io import wavfile

from src.csv_header_parser import find_data_start, parse_sampling_info, read_probe_line_bytes
from src.parse_metadata import parse_metadata
from src.preprocess_voice import read_voice_csv
from src.utils import (
    format_numeric,
    load_config,
    markdown_table,
    now_local_iso,
    read_csv_rows,
    safe_id_part,
    to_float,
    write_csv_rows,
)


DEFAULT_FS = 2_000_000.0
DIAGNOSTIC_FS = 250_000
EPS = 1e-12


CHIRP_MANIFEST_FIELDS = [
    "case_id",
    "csv_path",
    "raw_csv_path",
    "scene_id",
    "sample_id",
    "speaker_id",
    "file_type",
    "fs",
    "dt",
    "carrier_nominal_hz",
    "chirp_index",
    "ch1_role",
    "ch2_role",
    "relative_path",
    "file_name",
    "parent_folder",
    "concrete_group",
    "carrier_khz_from_name",
    "level_db",
    "position_raw",
    "take_id",
    "data_start_line",
    "num_columns",
    "num_samples",
    "duration_sec",
    "parse_status",
    "status",
    "warning",
]


PER_CHIRP_FIELDS = CHIRP_MANIFEST_FIELDS + [
    "chirp_start_sample",
    "chirp_end_sample",
    "chirp_duration_s",
    "active_ratio",
    "active_segment_status",
    "peak_freq_hz",
    "f_low_est_hz",
    "f_high_est_hz",
    "bandwidth_est_hz",
    "spectral_centroid_hz",
    "spectral_rolloff_hz",
    "high_band_to_main_db",
    "spectral_anomaly",
    "f_start_est_hz",
    "f_end_est_hz",
    "chirp_direction",
    "freq_window_low_hz",
    "freq_window_high_hz",
    "feature_shape",
    "feature_bins",
    "chirp_fingerprint_path",
    "fingerprint_copy_path",
    "approx_channel_path",
    "approx_channel_available",
    "approx_channel_status",
    "estimated_lag_samples",
    "estimated_lag_seconds",
    "alignment_score",
    "ch2_peak_freq_hz",
    "ch2_band_energy",
    "ch2_chirp_detected",
    "ch1_bandpassed_wav_path",
    "ch2_bandpassed_wav_path",
    "chirp_reconstructed_wav_path",
    "visual_waveform_path",
    "visual_spectrum_path",
    "visual_spectrogram_path",
    "visual_ridge_path",
    "visual_fingerprint_path",
    "visual_approx_channel_path",
    "preprocess_status",
    "preprocess_warning",
]


SCENE_FIELDS = [
    "scene_id",
    "chirp_count",
    "success_count",
    "failed_count",
    "per_scene_fingerprint_path",
    "per_scene_approx_channel_path",
    "fingerprint_available",
    "approx_channel_available",
    "approx_channel_status",
    "mean_peak_freq_hz",
    "mean_f_low_hz",
    "mean_f_high_hz",
    "mean_bandwidth_hz",
    "mean_alignment_score",
    "feature_shape",
    "feature_bins",
    "freq_window_low_hz",
    "freq_window_high_hz",
    "scene_summary_visual_path",
    "notes",
]


LOG_FIELDS = [
    "case_id",
    "csv_path",
    "scene_id",
    "start_time",
    "end_time",
    "status",
    "warning",
]


FAILED_FIELDS = [
    "case_id",
    "csv_path",
    "stage",
    "error_message",
    "traceback_short",
]


@dataclass
class ChirpPaths:
    root: Path
    wavs_root: Path
    audio_ch1: Path
    audio_ch2: Path
    audio_ref: Path
    feature_per_chirp: Path
    feature_per_scene: Path
    feature_approx: Path
    feature_fingerprints: Path
    visual_waveform: Path
    visual_spectrum: Path
    visual_spectrogram: Path
    visual_ridge: Path
    visual_approx: Path
    visual_scene_summary: Path
    manifests: Path
    reports: Path
    logs: Path


def parse_args() -> argparse.Namespace:
    config_default = Path(__file__).with_name("config.yaml")
    cfg = load_config(config_default) if config_default.exists() else {}
    data_root_default = cfg.get("data_root")
    wavs_root_default = cfg.get("output_root")
    output_default = str(Path(wavs_root_default) / "Chirp") if wavs_root_default else None

    parser = argparse.ArgumentParser(description="Preprocess chirp CSV files into scene-level condition features.")
    parser.add_argument("--config", default=str(config_default), help="Path to config.yaml.")
    parser.add_argument("--data-root", default=data_root_default, help="Dataset root.")
    parser.add_argument("--output-root", default=output_default, help="Chirp output root, normally WAVS/Chirp.")
    parser.add_argument("--fs", type=float, default=DEFAULT_FS, help="Fallback sample rate.")
    parser.add_argument("--feature-bins", type=int, default=256, help="Frequency bins per chirp feature.")
    parser.add_argument("--freq-window-hz", type=float, default=8000.0, help="Half window around nominal/peak frequency.")
    parser.add_argument("--max-files", type=int, default=None, help="Only process first N chirp files.")
    parser.add_argument("--overwrite", action="store_true", help="Reprocess even if outputs already exist.")
    parser.add_argument("--make-approx-channel", action="store_true", help="Estimate synthetic-reference approximate H(f).")
    parser.add_argument("--save-visuals", action="store_true", help="Save chirp diagnostic visualizations.")
    parser.add_argument(
        "--diagnostic-fs",
        type=int,
        default=DIAGNOSTIC_FS,
        help="Max sample rate used for feature/visual diagnostics.",
    )
    parser.add_argument(
        "--audio-fade-ms",
        type=float,
        default=10.0,
        help="Fade-in/out length for cropped diagnostic WAV outputs.",
    )
    return parser.parse_args()


def chirp_paths(output_root: str | Path) -> ChirpPaths:
    root = Path(output_root)
    wavs_root = root.parent if root.name.lower() == "chirp" else root
    paths = ChirpPaths(
        root=root,
        wavs_root=wavs_root,
        audio_ch1=root / "Audio" / "ch1_bandpassed",
        audio_ch2=root / "Audio" / "ch2_bandpassed_optional",
        audio_ref=root / "Audio" / "chirp_reconstructed_optional",
        feature_per_chirp=root / "Features" / "per_chirp",
        feature_per_scene=root / "Features" / "per_scene",
        feature_approx=root / "Features" / "approx_channel",
        feature_fingerprints=root / "Features" / "fingerprints",
        visual_waveform=root / "Visuals" / "waveform",
        visual_spectrum=root / "Visuals" / "spectrum",
        visual_spectrogram=root / "Visuals" / "spectrogram",
        visual_ridge=root / "Visuals" / "ridge",
        visual_approx=root / "Visuals" / "approx_channel",
        visual_scene_summary=root / "Visuals" / "scene_summary",
        manifests=root / "Manifests",
        reports=root / "Reports",
        logs=root / "Logs",
    )
    for directory in paths.__dict__.values():
        if isinstance(directory, Path):
            directory.mkdir(parents=True, exist_ok=True)
    return paths


def finite_float(value: Any, default: float | None = None) -> float | None:
    result = to_float(value)
    if result is None or not np.isfinite(result):
        return default
    return float(result)


def parse_int(value: Any, default: int | None = None) -> int | None:
    if value is None:
        return default
    try:
        return int(float(str(value).strip()))
    except (TypeError, ValueError):
        return default


def safe_mean(values: Iterable[Any]) -> float:
    nums = [float(v) for v in values if v is not None and np.isfinite(float(v))]
    return float(np.mean(nums)) if nums else float("nan")


def safe_std(values: Iterable[Any]) -> float:
    nums = [float(v) for v in values if v is not None and np.isfinite(float(v))]
    return float(np.std(nums)) if nums else float("nan")


def as_bool_text(value: bool) -> str:
    return "true" if value else "false"


def normalize_cell(value: Any) -> Any:
    if value is None:
        return "unknown"
    if isinstance(value, float) and math.isnan(value):
        return "NaN"
    if isinstance(value, Path):
        return str(value)
    return value


def merge_warning(*parts: Any) -> str:
    seen: set[str] = set()
    out: list[str] = []
    for part in parts:
        for item in str(part or "").split(";"):
            item = item.strip()
            if item and item.lower() not in {"nan", "unknown"} and item not in seen:
                seen.add(item)
                out.append(item)
    return ";".join(out)


def write_wav(path: Path, fs: int, x: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    y = np.asarray(x, dtype=np.float32)
    y = y - float(np.mean(y))
    peak = float(np.max(np.abs(y)) + EPS)
    if peak > 0:
        y = y / peak * 0.95
    wavfile.write(path, int(fs), (np.clip(y, -1.0, 1.0) * 32767.0).astype(np.int16))


def fade_edges(x: np.ndarray, fs: float, fade_ms: float) -> np.ndarray:
    y = np.asarray(x, dtype=np.float32).copy()
    fade_n = int(round(float(fade_ms) * 1e-3 * fs))
    fade_n = max(0, min(fade_n, len(y) // 2))
    if fade_n <= 1:
        return y
    ramp = np.linspace(0.0, 1.0, fade_n, dtype=np.float32)
    y[:fade_n] *= ramp
    y[-fade_n:] *= ramp[::-1]
    return y


def robust_normalize(x: np.ndarray) -> np.ndarray:
    y = np.asarray(x, dtype=np.float32)
    y = y - float(np.mean(y))
    scale = float(np.percentile(np.abs(y), 99.5) + EPS)
    return (y / scale).astype(np.float32, copy=False)


def downsample_for_feature(x: np.ndarray, fs: float, target_fs: int) -> tuple[np.ndarray, float]:
    if fs <= target_fs * 1.05:
        return np.asarray(x, dtype=np.float32), fs
    down = max(1, int(round(fs / target_fs)))
    actual_fs = fs / down
    y = signal.resample_poly(np.asarray(x, dtype=np.float32), 1, down)
    return y.astype(np.float32, copy=False), float(actual_fs)


def bandpass_filter(x: np.ndarray, fs: float, low: float, high: float, order: int = 4) -> np.ndarray:
    nyq = fs / 2.0
    low = max(10.0, float(low))
    high = min(float(high), nyq * 0.95)
    if high <= low + 10:
        return np.asarray(x, dtype=np.float32)
    sos = signal.butter(order, (low, high), btype="bandpass", fs=fs, output="sos")
    return signal.sosfilt(sos, np.asarray(x, dtype=np.float32)).astype(np.float32, copy=False)


def detect_data_start(path: Path) -> int:
    _, lines = read_probe_line_bytes(path, 500)
    data_start, _ = find_data_start(lines)
    if data_start is None:
        raise ValueError(f"Could not find numeric data start in {path}")
    return data_start


def read_chirp_csv(row: dict[str, str]) -> tuple[np.ndarray, np.ndarray, int, list[str]]:
    adapted = dict(row)
    if "raw_csv_path" not in adapted or not adapted.get("raw_csv_path"):
        adapted["raw_csv_path"] = adapted.get("csv_path", "")
    if "data_start_line" not in adapted or not adapted.get("data_start_line"):
        adapted["data_start_line"] = str(detect_data_start(Path(adapted["raw_csv_path"])))
    return read_voice_csv(adapted)


def load_chirp_manifest(args: argparse.Namespace, paths: ChirpPaths) -> list[dict[str, Any]]:
    candidates = [
        paths.wavs_root / "Manifests" / "manifest_chirp.csv",
        paths.manifests / "manifest_chirp.csv",
    ]
    for candidate in candidates:
        if candidate.exists():
            rows = read_csv_rows(candidate)
            return normalize_chirp_manifest(rows, source_path=candidate)
    return scan_chirp_files(args)


def normalize_chirp_manifest(rows: list[dict[str, str]], source_path: Path | None = None) -> list[dict[str, Any]]:
    counters: dict[str, int] = defaultdict(int)
    normalized: list[dict[str, Any]] = []
    for row in rows:
        out: dict[str, Any] = dict(row)
        raw_path = out.get("raw_csv_path") or out.get("csv_path")
        if not raw_path:
            continue
        out["csv_path"] = raw_path
        out["raw_csv_path"] = raw_path
        out["sample_id"] = out.get("sample_id") or out.get("case_id") or safe_id_part(Path(raw_path).stem)
        out["case_id"] = out.get("case_id") or out["sample_id"]
        out["scene_id"] = out.get("scene_id") or safe_id_part(Path(raw_path).parent.name)
        out["speaker_id"] = out.get("speaker_id") or "unknown"
        out["file_type"] = "chirp"
        out["ch1_role"] = "receiver_pzt"
        out["ch2_role"] = "microphone_optional_diagnostic"
        out["carrier_nominal_hz"] = resolve_nominal_hz(out)
        out["fs"] = finite_float(out.get("fs"), DEFAULT_FS)
        out["dt"] = finite_float(out.get("dt"), 1.0 / float(out["fs"]))
        counters[str(out["scene_id"])] += 1
        out["chirp_index"] = f"{counters[str(out['scene_id'])]:03d}"
        out["warning"] = merge_warning(out.get("warning"), f"source_manifest={source_path}" if source_path else "")
        normalized.append(out)
    normalized.sort(key=lambda r: (str(r.get("scene_id", "")), str(r.get("case_id", ""))))
    return normalized


def scan_chirp_files(args: argparse.Namespace) -> list[dict[str, Any]]:
    data_root = Path(args.data_root)
    if not data_root.exists():
        raise FileNotFoundError(f"Data root not found: {data_root}")
    config = load_config(args.config)
    rows: list[dict[str, Any]] = []
    for path in sorted(data_root.rglob("*.csv")):
        if "WAVS" in path.parts:
            continue
        text = str(path).lower()
        if not any(keyword in text for keyword in ["chirp", "sweep", "扫频"]):
            continue
        try:
            metadata = parse_metadata(path, data_root, config)
        except Exception:
            metadata = {}
        data_start = "NaN"
        fs = args.fs
        dt = 1.0 / fs
        header_raw = ""
        try:
            _, probe_lines = read_probe_line_bytes(path, 200)
            found_start, _ = find_data_start(probe_lines)
            if found_start is not None:
                data_start = found_start
            status, fs_s, dt_s, header_raw = parse_sampling_info("\n".join(probe_lines[:10]))
            if status != "failed":
                fs = float(fs_s)
                dt = float(dt_s)
        except Exception:
            pass
        row = {
            **metadata,
            "case_id": safe_id_part(f"{path.parent.name}_{path.stem}"),
            "csv_path": str(path),
            "raw_csv_path": str(path),
            "scene_id": metadata.get("scene_id") or safe_id_part(path.parent.name),
            "speaker_id": "unknown",
            "file_type": "chirp",
            "fs": fs,
            "dt": dt,
            "carrier_nominal_hz": resolve_nominal_hz(metadata),
            "data_start_line": data_start,
            "parse_status": "scanned_chirp_fallback",
            "status": "ok",
            "warning": merge_warning("chirp_manifest_generated_by_preprocess_chirp", header_raw),
        }
        rows.append(row)
    return normalize_chirp_manifest(rows)


def resolve_nominal_hz(row: dict[str, Any]) -> float:
    nominal = finite_float(row.get("carrier_nominal_hz"))
    if nominal and nominal > 0:
        return nominal
    carrier_khz = finite_float(row.get("carrier_khz_from_name"))
    if carrier_khz and carrier_khz > 0:
        return carrier_khz * 1000.0
    return float("nan")


def write_chirp_manifest(rows: list[dict[str, Any]], path: Path) -> None:
    fields = list(CHIRP_MANIFEST_FIELDS)
    extras = [field for row in rows for field in row.keys() if field not in fields]
    for field in extras:
        if field not in fields:
            fields.append(field)
    write_csv_rows(path, rows, fields)


def crop_after_full_filter(
    x: np.ndarray,
    fs: float,
    start: int,
    end: int,
    low: float,
    high: float,
    fade_ms: float,
) -> np.ndarray:
    filtered = bandpass_filter(x, fs, low, high)
    cropped = filtered[start:end]
    return fade_edges(cropped, fs, fade_ms)


def active_segment(ch1: np.ndarray, fs: float) -> tuple[int, int, str]:
    n = len(ch1)
    if n == 0:
        return 0, 0, "empty_signal"
    frame = max(256, int(round(0.002 * fs)))
    hop = frame
    usable = (n // hop) * hop
    if usable < frame * 4:
        return 0, n, "fallback_full_signal_too_short"

    framed = ch1[:usable].reshape(-1, hop)
    rms = np.sqrt(np.mean(np.square(framed), axis=1) + EPS)
    smooth_frames = max(3, int(round(0.02 * fs / hop)))
    kernel = np.ones(smooth_frames, dtype=np.float64) / smooth_frames
    smooth = np.convolve(rms, kernel, mode="same")

    p10, p30, p80, p95 = np.percentile(smooth, [10, 30, 80, 95])
    quiet = smooth[smooth <= p30]
    quiet_median = float(np.median(quiet)) if len(quiet) else float(p10)
    quiet_mad = float(np.median(np.abs(quiet - quiet_median)) + EPS) if len(quiet) else EPS
    dynamic = max(float(p95 - quiet_median), EPS)

    threshold = max(
        quiet_median + 8.0 * quiet_mad,
        quiet_median + 0.035 * dynamic,
    )
    active_mask = smooth > threshold

    # This stage intentionally captures the broad chirp envelope. Some files have
    # a long sweep with deep amplitude notches; a high-threshold component picker
    # would keep only the loudest island and make the decoded chirp look too short.
    gap_frames = max(1, int(round(0.35 * fs / hop)))
    active_mask = fill_short_gaps(active_mask, gap_frames)
    min_active_frames = max(3, int(round(0.03 * fs / hop)))
    active_mask = remove_short_islands(active_mask, min_active_frames)
    active = np.where(active_mask)[0]
    status = "broad_energy_envelope"

    if len(active) < min_active_frames:
        threshold = float(np.percentile(smooth, 70))
        active_mask = smooth >= threshold
        active_mask = fill_short_gaps(active_mask, gap_frames)
        active_mask = remove_short_islands(active_mask, min_active_frames)
        active = np.where(active_mask)[0]
        status = "broad_energy_percentile_fallback"

    if len(active) < min_active_frames:
        return 0, n, "fallback_full_signal"

    start_frame = int(active[0])
    end_frame = int(active[-1] + 1)
    onset_frame = detect_onset_frame(smooth, hop, fs)
    if onset_frame is not None and onset_frame < start_frame:
        start_frame = onset_frame
        status = f"{status}+onset_floor"
    expand = int(round(0.02 * fs))
    start = max(0, start_frame * hop - expand)
    end = min(n, end_frame * hop + expand)
    if end - start < int(0.02 * fs):
        return 0, n, "fallback_full_signal_short_active"
    return start, end, status


def detect_onset_frame(smooth: np.ndarray, hop: int, fs: float) -> int | None:
    if len(smooth) < 8:
        return None
    quiet_count = max(10, min(int(round(0.5 * fs / hop)), len(smooth) // 5))
    quiet = smooth[:quiet_count]
    quiet_median = float(np.median(quiet))
    quiet_mad = float(np.median(np.abs(quiet - quiet_median)) + EPS)
    dynamic = float(np.percentile(smooth, 95) - quiet_median)
    if dynamic <= 0:
        return None
    threshold = max(quiet_median + 8.0 * quiet_mad, quiet_median + 0.012 * dynamic)
    above = smooth > threshold
    needed = max(3, int(round(0.04 * fs / hop)))
    count = 0
    for idx, value in enumerate(above):
        count = count + 1 if value else 0
        if count >= needed:
            return idx - needed + 1
    return None


def fill_short_gaps(mask: np.ndarray, max_gap: int) -> np.ndarray:
    out = np.asarray(mask, dtype=bool).copy()
    true_idx = np.where(out)[0]
    if len(true_idx) < 2:
        return out
    start = true_idx[0]
    last = true_idx[0]
    for idx in true_idx[1:]:
        gap = idx - last - 1
        if 0 < gap <= max_gap:
            out[last + 1 : idx] = True
        last = idx
    return out


def remove_short_islands(mask: np.ndarray, min_len: int) -> np.ndarray:
    out = np.asarray(mask, dtype=bool).copy()
    n = len(out)
    i = 0
    while i < n:
        if not out[i]:
            i += 1
            continue
        j = i + 1
        while j < n and out[j]:
            j += 1
        if j - i < min_len:
            out[i:j] = False
        i = j
    return out


def frequency_focus(nominal_hz: float | None) -> tuple[float, float]:
    if nominal_hz and np.isfinite(nominal_hz) and nominal_hz > 0:
        return max(20_000.0, nominal_hz - 15_000.0), min(80_000.0, nominal_hz + 15_000.0)
    return 20_000.0, 80_000.0


def estimate_band(ch1_active: np.ndarray, ch2_active: np.ndarray, fs: float, nominal_hz: float | None) -> dict[str, Any]:
    nperseg = min(262_144, max(4096, len(ch1_active)))
    if nperseg > len(ch1_active):
        nperseg = len(ch1_active)
    freqs, psd = signal.welch(
        np.asarray(ch1_active, dtype=np.float32),
        fs=fs,
        window="hann",
        nperseg=nperseg,
        noverlap=nperseg // 2,
        detrend=False,
        scaling="density",
    )
    ch2_freqs, ch2_psd = signal.welch(
        np.asarray(ch2_active, dtype=np.float32),
        fs=fs,
        window="hann",
        nperseg=nperseg,
        noverlap=nperseg // 2,
        detrend=False,
        scaling="density",
    )
    focus_low, focus_high = frequency_focus(nominal_hz)
    mask = (freqs >= focus_low) & (freqs <= focus_high)
    if not np.any(mask):
        mask = (freqs >= 20_000.0) & (freqs <= 80_000.0)
    focus_freqs = freqs[mask]
    focus_psd = psd[mask] + EPS
    peak_freq = float(focus_freqs[int(np.argmax(focus_psd))])

    weights = focus_psd / float(np.sum(focus_psd))
    cdf = np.cumsum(weights)
    f_low = float(np.interp(0.025, cdf, focus_freqs))
    f_high = float(np.interp(0.975, cdf, focus_freqs))
    centroid = float(np.sum(focus_freqs * focus_psd) / np.sum(focus_psd))
    rolloff = float(np.interp(0.95, cdf, focus_freqs))
    ch2_mask = (ch2_freqs >= focus_low) & (ch2_freqs <= focus_high)
    total_ch2 = float(np.sum(ch2_psd) + EPS)
    ch2_band_energy = float(np.sum(ch2_psd[ch2_mask]) / total_ch2) if np.any(ch2_mask) else 0.0
    if np.any(ch2_mask):
        ch2_peak = float(ch2_freqs[ch2_mask][int(np.argmax(ch2_psd[ch2_mask]))])
    else:
        ch2_peak = float("nan")
    ch2_detected = bool(ch2_band_energy > 0.02)

    main_mask = (freqs >= max(20_000.0, focus_low)) & (freqs <= min(70_000.0, focus_high))
    high_mask = (freqs >= 70_000.0) & (freqs <= min(100_000.0, fs / 2.0 * 0.95))
    main_energy = float(np.sum(psd[main_mask]) + EPS) if np.any(main_mask) else float(np.sum(focus_psd) + EPS)
    high_energy = float(np.sum(psd[high_mask]) + EPS) if np.any(high_mask) else EPS
    high_band_to_main_db = float(10.0 * np.log10(high_energy / max(main_energy, EPS)))
    spectral_anomaly = "none"
    if high_band_to_main_db > -15.0:
        spectral_anomaly = "strong_70_100k_secondary_band"

    return {
        "freqs": freqs,
        "psd": psd,
        "ch2_freqs": ch2_freqs,
        "ch2_psd": ch2_psd,
        "focus_low_hz": focus_low,
        "focus_high_hz": focus_high,
        "peak_freq_hz": peak_freq,
        "f_low_est_hz": f_low,
        "f_high_est_hz": f_high,
        "bandwidth_est_hz": max(0.0, f_high - f_low),
        "spectral_centroid_hz": centroid,
        "spectral_rolloff_hz": rolloff,
        "high_band_to_main_db": high_band_to_main_db,
        "spectral_anomaly": spectral_anomaly,
        "ch2_peak_freq_hz": ch2_peak,
        "ch2_band_energy": ch2_band_energy,
        "ch2_chirp_detected": ch2_detected,
    }


def robust_z(x: np.ndarray, clip: float = 5.0) -> np.ndarray:
    y = np.asarray(x, dtype=np.float64)
    finite = np.isfinite(y)
    if not np.any(finite):
        return np.zeros_like(y, dtype=np.float32)
    fill = float(np.median(y[finite]))
    y = np.where(finite, y, fill)
    median = float(np.median(y))
    mad = float(np.median(np.abs(y - median)))
    scale = 1.4826 * mad if mad > 1e-9 else float(np.std(y) + EPS)
    z = (y - median) / (scale + EPS)
    return np.clip(z, -clip, clip).astype(np.float32)


def make_frequency_feature(
    y: np.ndarray,
    fs: float,
    center_hz: float,
    window_hz: float,
    bins: int,
) -> tuple[np.ndarray, np.ndarray, tuple[float, float], str]:
    y = np.asarray(y, dtype=np.float32)
    if len(y) < 8:
        return np.zeros((2, bins), dtype=np.float32), np.linspace(0, 1, bins), (0.0, 0.0), "fallback_zero_short_signal"
    n = int(2 ** math.floor(math.log2(len(y))))
    n = max(1024, min(n, len(y)))
    start = max(0, (len(y) - n) // 2)
    segment = y[start : start + n]
    segment = segment - float(np.mean(segment))
    segment = segment * signal.windows.hann(len(segment), sym=False).astype(np.float32)
    spectrum = np.fft.rfft(segment)
    freqs = np.fft.rfftfreq(len(segment), d=1.0 / fs)
    low = max(1.0, center_hz - window_hz)
    high = min(fs / 2.0 * 0.98, center_hz + window_hz)
    if high <= low:
        low, high = max(1.0, center_hz * 0.8), min(fs / 2.0 * 0.98, center_hz * 1.2)
    grid = np.linspace(low, high, bins)

    mag = np.abs(spectrum) + EPS
    log_mag = np.log(mag)
    phase = np.unwrap(np.angle(spectrum))
    selected = (freqs >= low) & (freqs <= high)
    status = "ok"
    if np.count_nonzero(selected) < 5:
        log_interp = np.interp(grid, freqs, log_mag, left=log_mag[0], right=log_mag[-1])
        phase_interp = np.interp(grid, freqs, phase, left=phase[0], right=phase[-1])
        second = robust_z(phase_interp)
        status = "phase_fallback_sparse_bins"
    else:
        freq_sel = freqs[selected]
        log_sel = log_mag[selected]
        phase_sel = phase[selected]
        log_interp = np.interp(grid, freq_sel, log_sel)
        group_delay = -np.gradient(phase_sel, freq_sel + EPS) / (2.0 * np.pi)
        if np.count_nonzero(np.isfinite(group_delay)) >= 5:
            gd_interp = np.interp(grid, freq_sel, group_delay)
            second = robust_z(gd_interp)
        else:
            phase_interp = np.interp(grid, freq_sel, phase_sel)
            second = robust_z(phase_interp)
            status = "phase_fallback_unstable_group_delay"
    first = robust_z(log_interp)
    feature = np.stack([first, second], axis=0).astype(np.float32)
    return feature, grid.astype(np.float32), (float(low), float(high)), status


def estimate_ridge(
    y: np.ndarray,
    fs: float,
    focus_low: float,
    focus_high: float,
) -> dict[str, Any]:
    nperseg = min(4096, max(512, len(y) // 64))
    nperseg = max(512, nperseg)
    if nperseg >= len(y):
        nperseg = max(128, len(y) // 2)
    noverlap = int(nperseg * 0.75)
    freqs, times, spec = signal.spectrogram(
        y,
        fs=fs,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        detrend=False,
        scaling="spectrum",
        mode="magnitude",
    )
    mask = (freqs >= focus_low) & (freqs <= focus_high)
    if not np.any(mask) or spec.size == 0:
        return {
            "times": np.array([], dtype=np.float32),
            "ridge_hz": np.array([], dtype=np.float32),
            "f_start_est_hz": float("nan"),
            "f_end_est_hz": float("nan"),
            "chirp_direction": "unknown",
        }
    sub = spec[mask, :]
    sub_freqs = freqs[mask]
    ridge = sub_freqs[np.argmax(sub, axis=0)]
    if len(ridge) >= 5:
        span = max(1, len(ridge) // 10)
        f_start = float(np.median(ridge[:span]))
        f_end = float(np.median(ridge[-span:]))
    else:
        f_start = float(ridge[0])
        f_end = float(ridge[-1])
    if abs(f_end - f_start) < 500:
        direction = "unknown"
    else:
        direction = "up" if f_end > f_start else "down"
    return {
        "times": times.astype(np.float32),
        "ridge_hz": ridge.astype(np.float32),
        "f_start_est_hz": f_start,
        "f_end_est_hz": f_end,
        "chirp_direction": direction,
    }


def synthesize_chirp(f0: float, f1: float, n: int, fs: float) -> np.ndarray:
    t = np.arange(n, dtype=np.float64) / fs
    if n <= 1:
        return np.zeros(n, dtype=np.float32)
    return signal.chirp(t, f0=f0, t1=t[-1], f1=f1, method="linear", phi=0.0).astype(np.float32)


def normalized_correlation_lag(
    y: np.ndarray,
    x: np.ndarray,
    fs: float,
    max_lag_seconds: float = 0.02,
) -> tuple[int, float]:
    n = min(len(y), len(x))
    if n < 16:
        return 0, float("nan")
    y0 = np.asarray(y[:n], dtype=np.float32)
    x0 = np.asarray(x[:n], dtype=np.float32)
    y0 = y0 - float(np.mean(y0))
    x0 = x0 - float(np.mean(x0))
    corr = signal.correlate(y0, x0, mode="full", method="fft")
    lags = signal.correlation_lags(len(y0), len(x0), mode="full")
    max_lag = int(round(max_lag_seconds * fs))
    mask = np.abs(lags) <= max_lag
    if not np.any(mask):
        mask = np.ones_like(lags, dtype=bool)
    subcorr = corr[mask]
    sublags = lags[mask]
    best = int(np.argmax(np.abs(subcorr)))
    lag = int(sublags[best])
    denom = float(np.sqrt(np.sum(y0**2) * np.sum(x0**2)) + EPS)
    score = float(abs(subcorr[best]) / denom)
    return lag, score


def align_pair(y: np.ndarray, x: np.ndarray, lag: int) -> tuple[np.ndarray, np.ndarray]:
    n = min(len(y), len(x))
    y = y[:n]
    x = x[:n]
    if lag > 0:
        return y[lag:], x[: n - lag]
    if lag < 0:
        return y[: n + lag], x[-lag:]
    return y, x


def make_approx_channel(
    y: np.ndarray,
    fs: float,
    f0: float,
    f1: float,
    center_hz: float,
    window_hz: float,
    bins: int,
) -> dict[str, Any]:
    x_ref = synthesize_chirp(f0, f1, len(y), fs)
    lag, score = normalized_correlation_lag(y, x_ref, fs)
    y_aligned, x_aligned = align_pair(y, x_ref, lag)
    if len(y_aligned) < 1024:
        y_aligned = y[: min(len(y), len(x_ref))]
        x_aligned = x_ref[: len(y_aligned)]
        lag = 0
        score = float("nan")
    n = int(2 ** math.floor(math.log2(len(y_aligned))))
    n = max(1024, min(n, len(y_aligned)))
    start = max(0, (len(y_aligned) - n) // 2)
    yy = y_aligned[start : start + n]
    xx = x_aligned[start : start + n]
    window = signal.windows.hann(n, sym=False).astype(np.float32)
    Y = np.fft.rfft((yy - float(np.mean(yy))) * window)
    X = np.fft.rfft((xx - float(np.mean(xx))) * window)
    reg = 1e-3 * float(np.max(np.abs(X) ** 2) + EPS)
    H = Y * np.conj(X) / (np.abs(X) ** 2 + reg)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    low = max(1.0, center_hz - window_hz)
    high = min(fs / 2.0 * 0.98, center_hz + window_hz)
    grid = np.linspace(low, high, bins)
    mag = np.log(np.abs(H) + EPS)
    phase = np.unwrap(np.angle(H))
    selected = (freqs >= low) & (freqs <= high)
    status = "ok"
    if np.count_nonzero(selected) >= 5:
        freq_sel = freqs[selected]
        mag_interp = np.interp(grid, freq_sel, mag[selected])
        gd = -np.gradient(phase[selected], freq_sel + EPS) / (2.0 * np.pi)
        if np.count_nonzero(np.isfinite(gd)) >= 5:
            second = robust_z(np.interp(grid, freq_sel, gd))
        else:
            second = robust_z(np.interp(grid, freq_sel, phase[selected]))
            status = "phase_fallback_unstable_group_delay"
    else:
        mag_interp = np.interp(grid, freqs, mag, left=mag[0], right=mag[-1])
        second = robust_z(np.interp(grid, freqs, phase, left=phase[0], right=phase[-1]))
        status = "phase_fallback_sparse_bins"
    feature = np.stack([robust_z(mag_interp), second], axis=0).astype(np.float32)
    impulse = np.fft.irfft(H, n=n)[: min(4096, n)].astype(np.float32)
    approx_status = "ok"
    if not np.isfinite(score) or score < 0.05:
        approx_status = "low_confidence"
    return {
        "feature": feature,
        "freq_grid": grid.astype(np.float32),
        "impulse": impulse,
        "lag": lag,
        "lag_seconds": float(lag / fs),
        "alignment_score": score,
        "status": approx_status,
        "detail_status": status,
        "x_ref": x_ref,
    }


def case_paths(case_id: str, paths: ChirpPaths) -> dict[str, Path]:
    return {
        "ch1_bandpassed_wav_path": paths.audio_ch1 / f"{case_id}_ch1_bandpassed.wav",
        "ch2_bandpassed_wav_path": paths.audio_ch2 / f"{case_id}_ch2_bandpassed.wav",
        "chirp_reconstructed_wav_path": paths.audio_ref / f"{case_id}_chirp_reconstructed.wav",
        "chirp_fingerprint_path": paths.feature_per_chirp / f"{case_id}_chirp_fingerprint.npy",
        "fingerprint_copy_path": paths.feature_fingerprints / f"{case_id}_chirp_fingerprint.npy",
        "approx_channel_path": paths.feature_approx / f"{case_id}_approx_channel.npy",
        "visual_waveform_path": paths.visual_waveform / f"{case_id}_waveform.png",
        "visual_spectrum_path": paths.visual_spectrum / f"{case_id}_spectrum.png",
        "visual_spectrogram_path": paths.visual_spectrogram / f"{case_id}_spectrogram.png",
        "visual_ridge_path": paths.visual_ridge / f"{case_id}_ridge.png",
        "visual_fingerprint_path": paths.visual_approx / f"{case_id}_fingerprint.png",
        "visual_approx_channel_path": paths.visual_approx / f"{case_id}_approx_channel.png",
    }


def outputs_exist(out_paths: dict[str, Path], make_approx: bool) -> bool:
    required = [
        "chirp_fingerprint_path",
        "fingerprint_copy_path",
        "ch1_bandpassed_wav_path",
    ]
    if make_approx:
        required.append("approx_channel_path")
    return all(out_paths[key].exists() for key in required)


def thin_plot(x: np.ndarray, max_points: int = 20000) -> tuple[np.ndarray, np.ndarray]:
    n = len(x)
    if n <= max_points:
        idx = np.arange(n)
    else:
        idx = np.linspace(0, n - 1, max_points).astype(int)
    return idx, x[idx]


def plot_waveform(path: Path, ch1: np.ndarray, ch2: np.ndarray, start: int, end: int, fs: float) -> None:
    idx, y = thin_plot(ch1)
    t = idx / fs
    idx2, y2 = thin_plot(ch2)
    t2 = idx2 / fs
    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    axes[0].plot(t, y, linewidth=0.6)
    axes[0].axvspan(start / fs, end / fs, color="tab:orange", alpha=0.18, label="active")
    axes[0].set_title("CH1 receiver PZT waveform")
    axes[0].legend(loc="upper right")
    axes[0].grid(True, alpha=0.25)
    axes[1].plot(t2, y2, linewidth=0.6, color="tab:green")
    axes[1].axvspan(start / fs, end / fs, color="tab:orange", alpha=0.18)
    axes[1].set_title("CH2 microphone optional diagnostic")
    axes[1].set_xlabel("Time (s)")
    axes[1].grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_spectrum(path: Path, spectrum: dict[str, Any], window_low: float, window_high: float) -> None:
    freqs = spectrum["freqs"]
    psd = spectrum["psd"]
    ch2_freqs = spectrum["ch2_freqs"]
    ch2_psd = spectrum["ch2_psd"]
    mask = freqs <= min(100_000.0, freqs[-1])
    ch2_mask = ch2_freqs <= min(100_000.0, ch2_freqs[-1])
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(freqs[mask], 10 * np.log10(psd[mask] + EPS), linewidth=0.8, label="CH1")
    ax.plot(ch2_freqs[ch2_mask], 10 * np.log10(ch2_psd[ch2_mask] + EPS), linewidth=0.8, label="CH2", alpha=0.75)
    ax.axvline(spectrum["peak_freq_hz"], color="tab:red", linestyle="--", label=f"peak {spectrum['peak_freq_hz']:.1f} Hz")
    ax.axvspan(window_low, window_high, color="tab:orange", alpha=0.15, label="feature window")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("PSD (dB)")
    ax.set_title("CH1/CH2 chirp-band spectrum")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_spectrogram(path: Path, y: np.ndarray, fs: float, ridge: dict[str, Any], focus_high: float) -> None:
    nperseg = min(4096, max(512, len(y) // 128))
    if nperseg >= len(y):
        nperseg = max(128, len(y) // 2)
    freqs, times, spec = signal.spectrogram(
        y,
        fs=fs,
        window="hann",
        nperseg=nperseg,
        noverlap=int(nperseg * 0.75),
        detrend=False,
        scaling="spectrum",
        mode="magnitude",
    )
    mask = freqs <= min(100_000.0, focus_high + 20_000.0, fs / 2.0)
    db = 20 * np.log10(spec[mask] + EPS)
    fig, ax = plt.subplots(figsize=(12, 5))
    image = ax.pcolormesh(times, freqs[mask], db, shading="auto", cmap="magma")
    if len(ridge.get("times", [])):
        ax.plot(ridge["times"], ridge["ridge_hz"], color="cyan", linewidth=1.0, label="ridge")
        ax.legend(loc="upper right")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz)")
    ax.set_title("CH1 STFT spectrogram with ridge")
    fig.colorbar(image, ax=ax, pad=0.01)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_ridge(path: Path, ridge: dict[str, Any], f0: float, f1: float) -> None:
    fig, ax = plt.subplots(figsize=(10, 4))
    if len(ridge.get("times", [])):
        ax.plot(ridge["times"], ridge["ridge_hz"], linewidth=1.0, label="estimated ridge")
    ax.axhline(f0, color="tab:green", linestyle=":", label=f"f_start {f0:.1f} Hz")
    ax.axhline(f1, color="tab:red", linestyle=":", label=f"f_end {f1:.1f} Hz")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz)")
    ax.set_title("Chirp ridge estimate")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_feature(path: Path, feature: np.ndarray, freq_grid: np.ndarray, title: str) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(10, 5), sharex=True)
    axes[0].plot(freq_grid, feature[0], linewidth=0.9)
    axes[0].set_ylabel("norm log mag")
    axes[0].grid(True, alpha=0.25)
    axes[1].plot(freq_grid, feature[1], linewidth=0.9, color="tab:purple")
    axes[1].set_ylabel("norm group delay")
    axes[1].set_xlabel("Frequency (Hz)")
    axes[1].grid(True, alpha=0.25)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_approx(path: Path, feature: np.ndarray, freq_grid: np.ndarray, impulse: np.ndarray, status: str, score: float) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(10, 7))
    axes[0].plot(freq_grid, feature[0], linewidth=0.9)
    axes[0].set_ylabel("norm log|H|")
    axes[0].grid(True, alpha=0.25)
    axes[1].plot(freq_grid, feature[1], linewidth=0.9, color="tab:purple")
    axes[1].set_ylabel("norm group delay")
    axes[1].grid(True, alpha=0.25)
    axes[2].plot(np.arange(len(impulse)), impulse, linewidth=0.7, color="tab:green")
    axes[2].set_ylabel("impulse")
    axes[2].set_xlabel("Sample")
    axes[2].grid(True, alpha=0.25)
    fig.suptitle(f"Approx channel, status={status}, alignment={format_numeric(score, 4)}")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def process_one_chirp(
    row: dict[str, Any],
    paths: ChirpPaths,
    args: argparse.Namespace,
    save_visuals: bool,
) -> dict[str, Any]:
    case_id = str(row["case_id"])
    out_paths = case_paths(case_id, paths)
    if not args.overwrite and outputs_exist(out_paths, args.make_approx_channel):
        out = dict(row)
        for key, value in out_paths.items():
            out[key] = str(value) if value.exists() else "unknown"
        out.update(
            {
                "preprocess_status": "skipped_existing",
                "preprocess_warning": "skipped_existing_outputs",
                "feature_shape": f"[2, {args.feature_bins}]",
                "feature_bins": args.feature_bins,
                "approx_channel_available": as_bool_text(args.make_approx_channel and out_paths["approx_channel_path"].exists()),
            }
        )
        return out

    ch1_raw, ch2_raw, data_start, read_warnings = read_chirp_csv(row)
    fs = finite_float(row.get("fs"), args.fs) or args.fs
    nominal = resolve_nominal_hz(row)
    warnings = merge_warning(row.get("warning"), *read_warnings)
    if not np.isfinite(nominal):
        warnings = merge_warning(warnings, "nominal_carrier_missing_use_peak_center")

    ch1 = robust_normalize(ch1_raw)
    ch2 = robust_normalize(ch2_raw)
    start, end, active_status = active_segment(ch1, fs)
    ch1_active = ch1[start:end]
    ch2_active = ch2[start:end]
    active_ratio = float((end - start) / max(1, len(ch1)))

    spectrum = estimate_band(ch1_active, ch2_active, fs, nominal if np.isfinite(nominal) else None)
    if spectrum["spectral_anomaly"] != "none":
        warnings = merge_warning(warnings, spectrum["spectral_anomaly"])
    center_hz = nominal if np.isfinite(nominal) and nominal > 0 else spectrum["peak_freq_hz"]
    ch1_feat_sig, feat_fs = downsample_for_feature(ch1_active, fs, args.diagnostic_fs)
    ch2_feat_sig, _ = downsample_for_feature(ch2_active, fs, args.diagnostic_fs)
    focus_low, focus_high = frequency_focus(center_hz)
    ridge = estimate_ridge(ch1_feat_sig, feat_fs, max(1.0, focus_low), min(feat_fs / 2.0 * 0.95, focus_high))
    f0 = ridge["f_start_est_hz"]
    f1 = ridge["f_end_est_hz"]
    if not np.isfinite(f0) or not np.isfinite(f1) or abs(f1 - f0) < 500:
        f0 = spectrum["f_low_est_hz"]
        f1 = spectrum["f_high_est_hz"]
    if not np.isfinite(f0) or not np.isfinite(f1) or f1 <= 0 or f0 <= 0:
        f0 = max(1.0, center_hz - args.freq_window_hz)
        f1 = min(feat_fs / 2.0 * 0.95, center_hz + args.freq_window_hz)
        warnings = merge_warning(warnings, "chirp_ridge_fallback_nominal_window")
    direction = "up" if f1 > f0 else "down" if f0 > f1 else "unknown"

    fingerprint, freq_grid, feature_window, fingerprint_status = make_frequency_feature(
        ch1_feat_sig,
        feat_fs,
        center_hz,
        args.freq_window_hz,
        args.feature_bins,
    )
    np.save(out_paths["chirp_fingerprint_path"], fingerprint.astype(np.float32))
    np.save(out_paths["fingerprint_copy_path"], fingerprint.astype(np.float32))
    if fingerprint_status != "ok":
        warnings = merge_warning(warnings, f"fingerprint_{fingerprint_status}")

    approx_feature = None
    approx = None
    approx_available = False
    approx_status = "not_requested"
    if args.make_approx_channel:
        approx = make_approx_channel(
            ch1_feat_sig,
            feat_fs,
            float(f0),
            float(f1),
            center_hz,
            args.freq_window_hz,
            args.feature_bins,
        )
        approx_feature = approx["feature"]
        np.save(out_paths["approx_channel_path"], approx_feature.astype(np.float32))
        np.save(
            out_paths["approx_channel_path"].with_name(f"{case_id}_approx_impulse_response.npy"),
            approx["impulse"].astype(np.float32),
        )
        approx_available = True
        approx_status = approx["status"]
        if approx["detail_status"] != "ok":
            warnings = merge_warning(warnings, f"approx_{approx['detail_status']}")

    band_low = max(10.0, min(spectrum["f_low_est_hz"], spectrum["f_high_est_hz"]) - 1500.0)
    band_high = min(fs / 2.0 * 0.95, max(spectrum["f_low_est_hz"], spectrum["f_high_est_hz"]) + 1500.0)
    if band_high <= band_low:
        band_low, band_high = max(10.0, center_hz - args.freq_window_hz), min(fs / 2.0 * 0.95, center_hz + args.freq_window_hz)
    ch1_bp = crop_after_full_filter(ch1, fs, start, end, band_low, band_high, args.audio_fade_ms)
    ch2_bp = crop_after_full_filter(ch2, fs, start, end, band_low, band_high, args.audio_fade_ms)
    ch1_bp_audio, audio_fs = downsample_for_feature(ch1_bp, fs, args.diagnostic_fs)
    ch2_bp_audio, _ = downsample_for_feature(ch2_bp, fs, args.diagnostic_fs)
    ch1_bp_audio = fade_edges(ch1_bp_audio, audio_fs, args.audio_fade_ms)
    ch2_bp_audio = fade_edges(ch2_bp_audio, audio_fs, args.audio_fade_ms)
    write_wav(out_paths["ch1_bandpassed_wav_path"], int(round(audio_fs)), ch1_bp_audio)
    write_wav(out_paths["ch2_bandpassed_wav_path"], int(round(audio_fs)), ch2_bp_audio)
    if args.make_approx_channel and approx is not None:
        write_wav(
            out_paths["chirp_reconstructed_wav_path"],
            int(round(feat_fs)),
            fade_edges(approx["x_ref"], feat_fs, args.audio_fade_ms),
        )

    if save_visuals:
        plot_waveform(out_paths["visual_waveform_path"], ch1, ch2, start, end, fs)
        plot_spectrum(out_paths["visual_spectrum_path"], spectrum, feature_window[0], feature_window[1])
        plot_spectrogram(out_paths["visual_spectrogram_path"], ch1_feat_sig, feat_fs, ridge, focus_high)
        plot_ridge(out_paths["visual_ridge_path"], ridge, float(f0), float(f1))
        plot_feature(out_paths["visual_fingerprint_path"], fingerprint, freq_grid, "CH1 chirp fingerprint")
        if args.make_approx_channel and approx_feature is not None and approx is not None:
            plot_approx(
                out_paths["visual_approx_channel_path"],
                approx_feature,
                freq_grid,
                approx["impulse"],
                approx_status,
                approx["alignment_score"],
            )

    out = dict(row)
    for key, value in out_paths.items():
        out[key] = str(value) if value.exists() else "unknown"
    out.update(
        {
            "data_start_line": data_start,
            "chirp_start_sample": start,
            "chirp_end_sample": end,
            "chirp_duration_s": (end - start) / fs,
            "active_ratio": active_ratio,
            "active_segment_status": active_status,
            "peak_freq_hz": spectrum["peak_freq_hz"],
            "f_low_est_hz": spectrum["f_low_est_hz"],
            "f_high_est_hz": spectrum["f_high_est_hz"],
            "bandwidth_est_hz": spectrum["bandwidth_est_hz"],
            "spectral_centroid_hz": spectrum["spectral_centroid_hz"],
            "spectral_rolloff_hz": spectrum["spectral_rolloff_hz"],
            "high_band_to_main_db": spectrum["high_band_to_main_db"],
            "spectral_anomaly": spectrum["spectral_anomaly"],
            "f_start_est_hz": f0,
            "f_end_est_hz": f1,
            "chirp_direction": direction,
            "freq_window_low_hz": feature_window[0],
            "freq_window_high_hz": feature_window[1],
            "feature_shape": f"[2, {args.feature_bins}]",
            "feature_bins": args.feature_bins,
            "approx_channel_available": as_bool_text(approx_available),
            "approx_channel_status": approx_status,
            "estimated_lag_samples": approx["lag"] if approx else "NaN",
            "estimated_lag_seconds": approx["lag_seconds"] if approx else "NaN",
            "alignment_score": approx["alignment_score"] if approx else "NaN",
            "ch2_peak_freq_hz": spectrum["ch2_peak_freq_hz"],
            "ch2_band_energy": spectrum["ch2_band_energy"],
            "ch2_chirp_detected": as_bool_text(spectrum["ch2_chirp_detected"]),
            "preprocess_status": "success",
            "preprocess_warning": warnings,
        }
    )
    return out


def aggregate_scenes(
    rows: list[dict[str, Any]],
    paths: ChirpPaths,
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get("scene_id", "unknown"))].append(row)
    scene_rows: list[dict[str, Any]] = []
    for scene_id, items in sorted(grouped.items()):
        success = [row for row in items if row.get("preprocess_status") in {"success", "skipped_existing"}]
        fingerprints = []
        approx_features = []
        for row in success:
            fp_path = Path(str(row.get("chirp_fingerprint_path", "")))
            if fp_path.exists():
                try:
                    fingerprints.append(np.load(fp_path).astype(np.float32))
                except Exception:
                    pass
            ap_path = Path(str(row.get("approx_channel_path", "")))
            if args.make_approx_channel and ap_path.exists():
                try:
                    approx_features.append(np.load(ap_path).astype(np.float32))
                except Exception:
                    pass
        per_scene_fp = paths.feature_per_scene / f"{safe_id_part(scene_id)}_chirp_fingerprint.npy"
        per_scene_ap = paths.feature_per_scene / f"{safe_id_part(scene_id)}_approx_channel.npy"
        fp_available = bool(fingerprints)
        ap_available = bool(approx_features)
        if fp_available:
            fp_stack = np.stack(fingerprints, axis=0)
            fp_median = np.median(fp_stack, axis=0).astype(np.float32)
            fp_std = np.std(fp_stack, axis=0).astype(np.float32)
            np.save(per_scene_fp, fp_median)
            np.save(per_scene_fp.with_name(f"{safe_id_part(scene_id)}_chirp_fingerprint_std.npy"), fp_std)
        if ap_available:
            ap_stack = np.stack(approx_features, axis=0)
            ap_median = np.median(ap_stack, axis=0).astype(np.float32)
            ap_std = np.std(ap_stack, axis=0).astype(np.float32)
            np.save(per_scene_ap, ap_median)
            np.save(per_scene_ap.with_name(f"{safe_id_part(scene_id)}_approx_channel_std.npy"), ap_std)
        statuses = Counter(str(row.get("approx_channel_status", "unknown")) for row in success)
        if not args.make_approx_channel:
            approx_status = "not_requested"
        elif not ap_available:
            approx_status = "missing"
        elif statuses.get("ok", 0) >= max(1, len(success) // 2):
            approx_status = "mostly_ok"
        elif statuses.get("low_confidence", 0):
            approx_status = "mostly_low_confidence"
        else:
            approx_status = statuses.most_common(1)[0][0] if statuses else "unknown"

        window_lows = [finite_float(row.get("freq_window_low_hz")) for row in success]
        window_highs = [finite_float(row.get("freq_window_high_hz")) for row in success]
        summary_path = paths.visual_scene_summary / f"{safe_id_part(scene_id)}_scene_chirp_feature_summary.png"
        if fp_available:
            plot_scene_summary(summary_path, scene_id, fingerprints, approx_status)
        scene_rows.append(
            {
                "scene_id": scene_id,
                "chirp_count": len(items),
                "success_count": len(success),
                "failed_count": len(items) - len(success),
                "per_scene_fingerprint_path": str(per_scene_fp) if fp_available else "unknown",
                "per_scene_approx_channel_path": str(per_scene_ap) if ap_available else "unknown",
                "fingerprint_available": as_bool_text(fp_available),
                "approx_channel_available": as_bool_text(ap_available),
                "approx_channel_status": approx_status,
                "mean_peak_freq_hz": safe_mean(finite_float(row.get("peak_freq_hz")) for row in success),
                "mean_f_low_hz": safe_mean(finite_float(row.get("f_low_est_hz")) for row in success),
                "mean_f_high_hz": safe_mean(finite_float(row.get("f_high_est_hz")) for row in success),
                "mean_bandwidth_hz": safe_mean(finite_float(row.get("bandwidth_est_hz")) for row in success),
                "mean_alignment_score": safe_mean(finite_float(row.get("alignment_score")) for row in success),
                "feature_shape": f"[2, {args.feature_bins}]",
                "feature_bins": args.feature_bins,
                "freq_window_low_hz": safe_mean(value for value in window_lows if value is not None),
                "freq_window_high_hz": safe_mean(value for value in window_highs if value is not None),
                "scene_summary_visual_path": str(summary_path) if summary_path.exists() else "unknown",
                "notes": "fingerprint_default;approx_channel_is_synthetic_reference_estimate",
            }
        )
    return scene_rows


def plot_scene_summary(path: Path, scene_id: str, features: list[np.ndarray], approx_status: str) -> None:
    stack = np.stack(features, axis=0)
    median = np.median(stack, axis=0)
    std = np.std(stack, axis=0)
    x = np.arange(stack.shape[-1])
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    for item in stack:
        axes[0].plot(x, item[0], linewidth=0.55, alpha=0.45)
    axes[0].plot(x, median[0], color="black", linewidth=1.2, label="median")
    axes[0].fill_between(x, median[0] - std[0], median[0] + std[0], color="tab:blue", alpha=0.16, label="std")
    axes[0].set_ylabel("norm log mag")
    axes[0].legend(loc="best")
    axes[0].grid(True, alpha=0.25)
    for item in stack:
        axes[1].plot(x, item[1], linewidth=0.55, alpha=0.45)
    axes[1].plot(x, median[1], color="black", linewidth=1.2, label="median")
    axes[1].fill_between(x, median[1] - std[1], median[1] + std[1], color="tab:purple", alpha=0.16, label="std")
    axes[1].set_ylabel("norm group delay")
    axes[1].set_xlabel("Feature bin")
    axes[1].grid(True, alpha=0.25)
    fig.suptitle(f"{scene_id} chirp fingerprint summary | approx={approx_status}")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def generate_report(
    rows: list[dict[str, Any]],
    scene_rows: list[dict[str, Any]],
    failed_rows: list[dict[str, Any]],
    paths: ChirpPaths,
    start_time: str,
    end_time: str,
) -> Path:
    report_path = paths.reports / "chirp_preprocess_report_zh.md"
    total = len(rows)
    success = sum(1 for row in rows if row.get("preprocess_status") in {"success", "skipped_existing"})
    failed = len(failed_rows) + sum(1 for row in rows if row.get("preprocess_status") == "failed")
    ch2_detected = sum(1 for row in rows if str(row.get("ch2_chirp_detected")).lower() == "true")
    fp_available = sum(1 for row in scene_rows if str(row.get("fingerprint_available")).lower() == "true")
    ap_available = sum(1 for row in scene_rows if str(row.get("approx_channel_available")).lower() == "true")
    low_conf_scenes = [
        row["scene_id"]
        for row in scene_rows
        if "low_confidence" in str(row.get("approx_channel_status", ""))
        or (finite_float(row.get("mean_alignment_score"), 0.0) or 0.0) < 0.05
    ]
    abnormal = [
        row["scene_id"]
        for row in scene_rows
        if str(row.get("fingerprint_available")).lower() != "true" or int(float(row.get("success_count", 0))) == 0
    ]
    spectral_anomaly_rows = [
        row
        for row in rows
        if str(row.get("spectral_anomaly", "none")) not in {"", "none", "unknown", "NaN"}
    ]
    scene_table = markdown_table(
        [
            "scene_id",
            "chirp_count",
            "success_count",
            "mean_peak_freq_hz",
            "mean_bandwidth_hz",
            "mean_alignment_score",
            "approx_status",
        ],
        [
            [
                row.get("scene_id"),
                row.get("chirp_count"),
                row.get("success_count"),
                format_numeric(row.get("mean_peak_freq_hz"), 2),
                format_numeric(row.get("mean_bandwidth_hz"), 2),
                format_numeric(row.get("mean_alignment_score"), 4),
                row.get("approx_channel_status"),
            ]
            for row in scene_rows
        ],
    )
    failure_table = markdown_table(
        ["case_id", "csv_path", "stage", "error_message"],
        [
            [
                row.get("case_id"),
                row.get("csv_path"),
                row.get("stage"),
                str(row.get("error_message", ""))[:160],
            ]
            for row in failed_rows[:50]
        ],
    )
    anomaly_table = markdown_table(
        ["case_id", "scene_id", "spectral_anomaly", "high_band_to_main_db", "peak_freq_hz", "bandwidth_hz"],
        [
            [
                row.get("case_id"),
                row.get("scene_id"),
                row.get("spectral_anomaly"),
                format_numeric(row.get("high_band_to_main_db"), 2),
                format_numeric(row.get("peak_freq_hz"), 2),
                format_numeric(row.get("bandwidth_est_hz"), 2),
            ]
            for row in spectral_anomaly_rows[:50]
        ],
    )
    approx_reliability = "整体 alignment_score 偏低，approx_channel 建议仅作为对照/增强。" if low_conf_scenes else "当前 approx_channel 均有可用输出，但仍只应视作近似辅助特征。"
    ch2_text = (
        f"CH2 中有 {ch2_detected}/{total} 条在 chirp 频段检测到能量；它只作为麦克风辅助诊断，不进入 chirp condition 主输入。"
        if total
        else "未处理 chirp 文件。"
    )
    report = f"""# Chirp 预处理与场景条件特征报告

## 1. 处理概况

- 数据输出目录：`{paths.root}`
- 开始时间：{start_time}
- 结束时间：{end_time}
- chirp CSV 总数：{total}
- 成功处理数量：{success}
- 失败数量：{failed}
- scene 数量：{len(scene_rows)}
- scene-level fingerprint 可用数量：{fp_available}/{len(scene_rows)}
- scene-level approx_channel 可用数量：{ap_available}/{len(scene_rows)}

## 2. 物理含义与 CSV 确认

本轮只处理 chirp CSV。CSV 数值数据仍按两列读取：第 1 列为 CH1 接收端 PZT，第 2 列为 CH2 麦克风辅助诊断；没有独立 time column。chirp condition 的主来源为 CH1 接收端 PZT。

CH2 为麦克风通道，仅作为辅助诊断；不作为后续 chirp condition 主输入。{ch2_text}

## 3. Scene 级统计

{scene_table}

## 4. 特征可用性

- fingerprint mode：默认推荐使用。每条 chirp 保存 `[2, F]`，scene 级特征由同一 scene 内 per-chirp fingerprint 的 median 聚合得到。
- approx_channel mode：{approx_reliability}
- 异常 scene：{", ".join(abnormal) if abnormal else "未发现 fingerprint 缺失的 scene"}
- alignment 偏低或低可信 scene：{", ".join(low_conf_scenes) if low_conf_scenes else "未发现明显低可信 scene"}

## 5. 频谱异常检查

以下 case 的 70–100 kHz 高频能量相对主扫频带过强，可能是额外扫频段、谐波/杂散或采集状态不同。默认 fingerprint 仍聚焦 nominal/主能量窗口，但这些 case 后续训练时建议单独标记观察。

{anomaly_table}

## 6. Approx Channel 说明

Approx channel response 是基于合成参考 chirp 的近似估计。由于没有同步发射端参考信号，`X_ref(t)` 是根据接收端时频 ridge 和文件名/频带参数合成的理想 chirp，因此 `H(f)=Y(f)/X_ref(f)` 不能解释为严格绝对信道传递函数。

后续训练中更稳妥的默认输入是 chirp fingerprint；approx_channel 可作为对照实验或增强特征使用。

## 7. 失败与异常样例

{failure_table}

## 8. 后续建议

建议先使用 scene-level `chirp_fingerprint.npy` 进入 chirp-concat 或 chirp-FiLM 验证；approx_channel 在报告中状态为 `mostly_ok` 的 scene 可作为辅助输入，对 `low_confidence` scene 需要在训练日志中单独跟踪。
"""
    report_path.write_text(report, encoding="utf-8")
    return report_path


def preprocess_chirps(args: argparse.Namespace) -> dict[str, Any]:
    paths = chirp_paths(args.output_root)
    manifest_rows = load_chirp_manifest(args, paths)
    if args.max_files is not None:
        manifest_rows = manifest_rows[: args.max_files]
    write_chirp_manifest(manifest_rows, paths.manifests / "manifest_chirp.csv")

    start_time = now_local_iso()
    processed_rows: list[dict[str, Any]] = []
    log_rows: list[dict[str, Any]] = []
    failed_rows: list[dict[str, Any]] = []
    for idx, row in enumerate(manifest_rows, start=1):
        case_id = str(row.get("case_id", f"chirp_{idx:03d}"))
        item_start = now_local_iso()
        print(f"[{idx}/{len(manifest_rows)}] preprocess chirp {case_id}", flush=True)
        try:
            out = process_one_chirp(row, paths, args, save_visuals=args.save_visuals)
            processed_rows.append(out)
            log_rows.append(
                {
                    "case_id": case_id,
                    "csv_path": row.get("csv_path") or row.get("raw_csv_path"),
                    "scene_id": row.get("scene_id"),
                    "start_time": item_start,
                    "end_time": now_local_iso(),
                    "status": out.get("preprocess_status", "success"),
                    "warning": out.get("preprocess_warning", ""),
                }
            )
        except Exception as exc:  # noqa: BLE001 - one failed chirp must not stop the batch.
            failed = dict(row)
            failed.update(
                {
                    "preprocess_status": "failed",
                    "preprocess_warning": str(exc),
                }
            )
            processed_rows.append(failed)
            failed_rows.append(
                {
                    "case_id": case_id,
                    "csv_path": row.get("csv_path") or row.get("raw_csv_path"),
                    "stage": "process_one_chirp",
                    "error_message": str(exc),
                    "traceback_short": traceback.format_exc(limit=4).replace("\n", " | "),
                }
            )
            log_rows.append(
                {
                    "case_id": case_id,
                    "csv_path": row.get("csv_path") or row.get("raw_csv_path"),
                    "scene_id": row.get("scene_id"),
                    "start_time": item_start,
                    "end_time": now_local_iso(),
                    "status": "failed",
                    "warning": str(exc),
                }
            )

    per_chirp_path = paths.manifests / "manifest_chirp_per_file.csv"
    write_csv_rows(per_chirp_path, processed_rows, PER_CHIRP_FIELDS)
    write_csv_rows(paths.logs / "chirp_preprocess_log.csv", log_rows, LOG_FIELDS)
    write_csv_rows(paths.logs / "failed_chirp_preprocess.csv", failed_rows, FAILED_FIELDS)
    scene_rows = aggregate_scenes(processed_rows, paths, args)
    write_csv_rows(paths.manifests / "manifest_chirp_features.csv", scene_rows, SCENE_FIELDS)
    end_time = now_local_iso()
    report_path = generate_report(processed_rows, scene_rows, failed_rows, paths, start_time, end_time)
    return {
        "total": len(processed_rows),
        "success": sum(1 for row in processed_rows if row.get("preprocess_status") in {"success", "skipped_existing"}),
        "failed": len(failed_rows),
        "scene_count": len(scene_rows),
        "manifest_chirp": paths.manifests / "manifest_chirp.csv",
        "manifest_chirp_per_file": per_chirp_path,
        "manifest_chirp_features": paths.manifests / "manifest_chirp_features.csv",
        "report": report_path,
    }


def main() -> None:
    args = parse_args()
    if not args.data_root:
        raise ValueError("--data-root is required when config.yaml is missing.")
    if not args.output_root:
        raise ValueError("--output-root is required when config.yaml is missing.")
    summary = preprocess_chirps(args)
    print("Chirp preprocessing complete")
    for key, value in summary.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
