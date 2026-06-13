from __future__ import annotations

import csv
import math
import traceback
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy import signal
from scipy.io import wavfile

from .csv_header_parser import find_data_start, read_probe_line_bytes
from .utils import (
    format_duration,
    format_numeric,
    is_missing,
    markdown_table,
    now_local_iso,
    output_paths,
    read_csv_rows,
    to_float,
    write_csv_rows,
)


PREPROCESS_FIELDS = [
    "carrier_estimated_hz",
    "carrier_offset_hz",
    "carrier_snr",
    "sideband_snr_4k",
    "sideband_snr_8k",
    "carrier_nominal_original_hz",
    "carrier_nominal_effective_hz",
    "carrier_nominal_source",
    "carrier_search_low_hz",
    "carrier_search_high_hz",
    "carrier_search_source",
    "mic_ref_wav_path",
    "hilbert_wav_path",
    "iq_mag_wav_path",
    "h1_i_wav_path",
    "h1_q_wav_path",
    "mic_ref_npy_path",
    "hilbert_npy_path",
    "h1_i_npy_path",
    "h1_q_npy_path",
    "h1_mag_npy_path",
    "h1_audio_3ch_npy_path",
    "visual_waveform_path",
    "visual_spectrum_path",
    "visual_spectrogram_path",
    "visual_comparison_path",
    "delay_samples_16k",
    "delay_seconds",
    "max_corr",
    "corr_waveform",
    "corr_envelope",
    "mel_cosine",
    "lsd",
    "si_sdr",
    "hilbert_corr_waveform",
    "hilbert_corr_envelope",
    "hilbert_mel_cosine",
    "preprocess_status",
    "preprocess_warning",
]

LOG_FIELDS = [
    "case_id",
    "raw_csv_path",
    "scene_id",
    "start_time",
    "end_time",
    "status",
    "warning",
]

FAILED_FIELDS = [
    "case_id",
    "raw_csv_path",
    "stage",
    "error_message",
    "traceback_short",
]


@dataclass
class VoicePreprocessSummary:
    total: int
    success: int
    failed: int
    skipped: int
    manifest_path: Path
    report_path: Path

    def to_console_text(self) -> str:
        return "\n".join(
            [
                f"Voice rows: {self.total}",
                f"preprocess success: {self.success}",
                f"preprocess failed: {self.failed}",
                f"preprocess skipped: {self.skipped}",
                f"preprocess manifest: {self.manifest_path}",
                f"preprocess report: {self.report_path}",
            ]
        )


def prep_output_dirs(config: dict[str, Any]) -> dict[str, Path]:
    paths = output_paths(config)
    root = paths["output_root"]
    dirs = {
        "mic_ref_audio": root / "Audio" / "mic_ref",
        "hilbert_audio": root / "Audio" / "hilbert",
        "iq_mag_audio": root / "Audio" / "iq_mag",
        "h1_i_audio": root / "Audio" / "h1_i",
        "h1_q_audio": root / "Audio" / "h1_q",
        "mic_ref_npy": root / "Features" / "mic_ref_npy",
        "hilbert_npy": root / "Features" / "hilbert_npy",
        "h1_i_npy": root / "Features" / "h1_i_npy",
        "h1_q_npy": root / "Features" / "h1_q_npy",
        "h1_mag_npy": root / "Features" / "h1_mag_npy",
        "h1_audio_3ch_npy": root / "Features" / "h1_audio_3ch_npy",
        "waveform": root / "Visuals" / "waveform",
        "spectrum": root / "Visuals" / "spectrum",
        "spectrogram": root / "Visuals" / "spectrogram",
        "comparison": root / "Visuals" / "comparison",
    }
    for directory in dirs.values():
        directory.mkdir(parents=True, exist_ok=True)
    paths["logs"].mkdir(parents=True, exist_ok=True)
    paths["manifests"].mkdir(parents=True, exist_ok=True)
    paths["reports"].mkdir(parents=True, exist_ok=True)
    return dirs


def case_output_paths(case_id: str, dirs: dict[str, Path]) -> dict[str, Path]:
    return {
        "mic_ref_wav_path": dirs["mic_ref_audio"] / f"{case_id}_mic_ref.wav",
        "hilbert_wav_path": dirs["hilbert_audio"] / f"{case_id}_hilbert.wav",
        "iq_mag_wav_path": dirs["iq_mag_audio"] / f"{case_id}_iq_mag.wav",
        "h1_i_wav_path": dirs["h1_i_audio"] / f"{case_id}_h1_i.wav",
        "h1_q_wav_path": dirs["h1_q_audio"] / f"{case_id}_h1_q.wav",
        "mic_ref_npy_path": dirs["mic_ref_npy"] / f"{case_id}_mic_ref.npy",
        "hilbert_npy_path": dirs["hilbert_npy"] / f"{case_id}_hilbert.npy",
        "h1_i_npy_path": dirs["h1_i_npy"] / f"{case_id}_h1_i.npy",
        "h1_q_npy_path": dirs["h1_q_npy"] / f"{case_id}_h1_q.npy",
        "h1_mag_npy_path": dirs["h1_mag_npy"] / f"{case_id}_h1_mag.npy",
        "h1_audio_3ch_npy_path": dirs["h1_audio_3ch_npy"] / f"{case_id}_h1_audio_3ch.npy",
        "visual_waveform_path": dirs["waveform"] / f"{case_id}_waveform.png",
        "visual_spectrum_path": dirs["spectrum"] / f"{case_id}_spectrum.png",
        "visual_spectrogram_path": dirs["spectrogram"] / f"{case_id}_spectrogram.png",
        "visual_comparison_path": dirs["comparison"] / f"{case_id}_comparison.png",
    }


def required_outputs_exist(paths: dict[str, Path]) -> bool:
    required = ["h1_audio_3ch_npy_path", "mic_ref_npy_path", "iq_mag_wav_path"]
    return all(paths[key].exists() for key in required)


def path_fields_as_text(paths: dict[str, Path]) -> dict[str, str]:
    return {key: str(path) for key, path in paths.items()}


def parse_int(value: Any, default: int | None = None) -> int | None:
    if is_missing(value):
        return default
    try:
        return int(float(str(value)))
    except ValueError:
        return default


def build_scene_fs(rows: list[dict[str, str]]) -> tuple[dict[str, float], float | None]:
    scene_values: dict[str, list[float]] = defaultdict(list)
    all_values: list[float] = []
    for row in rows:
        fs = to_float(row.get("fs"))
        if fs and fs > 0:
            scene_values[row.get("scene_id", "unknown")].append(fs)
            all_values.append(fs)

    scene_fs = {}
    for scene_id, values in scene_values.items():
        rounded = [round(value) for value in values]
        common = Counter(rounded).most_common(1)[0][0]
        scene_fs[scene_id] = float(common)

    global_fs = None
    if all_values:
        common = Counter(round(value) for value in all_values).most_common(1)[0][0]
        global_fs = float(common)
    return scene_fs, global_fs


def resolve_fs(row: dict[str, str], scene_fs: dict[str, float], global_fs: float | None) -> tuple[float, str]:
    fs = to_float(row.get("fs"))
    if fs and fs > 0:
        return fs, ""

    scene_id = row.get("scene_id", "unknown")
    if scene_id in scene_fs:
        return scene_fs[scene_id], "fs_inferred_from_scene"

    if global_fs and abs(global_fs - 2_000_000.0) < 1:
        return 2_000_000.0, "fs_fallback_2MHz"
    if global_fs:
        return global_fs, "fs_inferred_from_global_mode"
    return 2_000_000.0, "fs_fallback_2MHz"


def detect_data_start(path: Path) -> int:
    _, probe_lines = read_probe_line_bytes(path, 200)
    data_start, _ = find_data_start(probe_lines)
    if data_start is None:
        raise ValueError("Could not find a numeric data row with at least two columns.")
    return data_start


def read_voice_csv(row: dict[str, str]) -> tuple[np.ndarray, np.ndarray, int, list[str]]:
    raw_path = Path(row["raw_csv_path"])
    data_start = parse_int(row.get("data_start_line"))
    if data_start is None or data_start < 0:
        data_start = detect_data_start(raw_path)

    try:
        values = np.loadtxt(
            raw_path,
            delimiter=",",
            skiprows=data_start,
            usecols=(0, 1),
            dtype=np.float32,
            comments=None,
        )
        warnings: list[str] = []
    except Exception:
        data_start = detect_data_start(raw_path)
        ch1, ch2, repair_warning = read_voice_csv_tolerant(raw_path, data_start, parse_int(row.get("num_samples")))
        return ch1, ch2, data_start, [repair_warning]

    if values.ndim == 1:
        values = values.reshape(1, -1)
    if values.shape[1] < 2:
        raise ValueError(f"Numeric data has fewer than 2 columns: shape={values.shape}")
    return values[:, 0].astype(np.float32, copy=False), values[:, 1].astype(np.float32, copy=False), data_start, warnings


def parse_float_bytes(token: bytes) -> float:
    text = token.decode("ascii", errors="ignore").strip()
    if not text:
        return float("nan")
    try:
        return float(text)
    except ValueError:
        return float("nan")


def repair_nans_inplace(values: np.ndarray) -> int:
    mask = np.isfinite(values)
    bad_count = int((~mask).sum())
    if bad_count == 0:
        return 0
    if not np.any(mask):
        raise ValueError("All values are invalid after tolerant CSV parsing.")
    x = np.arange(len(values), dtype=np.float64)
    values[~mask] = np.interp(x[~mask], x[mask], values[mask]).astype(np.float32)
    return bad_count


def read_voice_csv_tolerant(path: Path, data_start: int, expected_samples: int | None) -> tuple[np.ndarray, np.ndarray, str]:
    if expected_samples is None or expected_samples <= 0:
        expected_samples = max(1, sum(1 for _ in path.open("rb")) - data_start)

    ch1 = np.empty(expected_samples, dtype=np.float32)
    ch2 = np.empty(expected_samples, dtype=np.float32)
    idx = 0
    nul_rows = 0
    short_rows = 0

    with path.open("rb") as handle:
        for _ in range(data_start):
            handle.readline()
        for raw_line in handle:
            if idx >= len(ch1):
                grow = max(1024, len(ch1) // 10)
                ch1 = np.resize(ch1, len(ch1) + grow)
                ch2 = np.resize(ch2, len(ch2) + grow)
            if b"\x00" in raw_line:
                nul_rows += 1
                raw_line = raw_line.replace(b"\x00", b"")
            parts = raw_line.split(b",", 2)
            if len(parts) < 2:
                short_rows += 1
                ch1[idx] = np.nan
                ch2[idx] = np.nan
            else:
                ch1[idx] = parse_float_bytes(parts[0])
                ch2[idx] = parse_float_bytes(parts[1])
            idx += 1

    ch1 = ch1[:idx]
    ch2 = ch2[:idx]
    bad_ch1 = repair_nans_inplace(ch1)
    bad_ch2 = repair_nans_inplace(ch2)
    repaired = max(bad_ch1, bad_ch2, nul_rows, short_rows)
    return ch1, ch2, f"csv_tolerant_repair_rows_{repaired}"


def safe_db(ratio: float) -> float:
    if ratio <= 0 or not np.isfinite(ratio):
        return float("nan")
    return float(10.0 * np.log10(ratio))


def get_carrier_search_range(
    row: dict[str, Any],
    fs: float,
    nominal_hz: float | None,
    config: dict[str, Any],
) -> tuple[float, float, str]:
    carrier_cfg = config["carrier"]
    case_id = str(row.get("case_id", "unknown"))
    case_overrides = carrier_cfg.get("case_carrier_overrides", {})
    if case_overrides.get("enabled", False):
        rule = case_overrides.get("rules", {}).get(case_id)
        if rule:
            low = float(rule.get("search_low_hz", nominal_hz - float(carrier_cfg["search_margin_hz"]) if nominal_hz else carrier_cfg["fallback_search_low_hz"]))
            high = float(rule.get("search_high_hz", nominal_hz + float(carrier_cfg["search_margin_hz"]) if nominal_hz else carrier_cfg["fallback_search_high_hz"]))
            return max(1.0, low), min(fs / 2.0 - 1.0, high), "case_override"

    scene_id = str(row.get("scene_id", "unknown"))
    overrides = carrier_cfg.get("scene_search_overrides", {})
    if overrides.get("enabled", False):
        rule = overrides.get("rules", {}).get(scene_id)
        if rule:
            low = float(rule["search_low_hz"])
            high = float(rule["search_high_hz"])
            return max(1.0, low), min(fs / 2.0 - 1.0, high), "scene_override"

    if nominal_hz and nominal_hz > 0:
        margin = float(carrier_cfg["search_margin_hz"])
        return max(1.0, nominal_hz - margin), min(fs / 2.0 - 1.0, nominal_hz + margin), "nominal_margin"

    return (
        float(carrier_cfg["fallback_search_low_hz"]),
        min(fs / 2.0 - 1.0, float(carrier_cfg["fallback_search_high_hz"])),
        "fallback_global",
    )


def get_effective_nominal_hz(row: dict[str, Any], original_nominal_hz: float | None, config: dict[str, Any]) -> tuple[float | None, str]:
    case_id = str(row.get("case_id", "unknown"))
    case_overrides = config["carrier"].get("case_carrier_overrides", {})
    if case_overrides.get("enabled", False):
        rule = case_overrides.get("rules", {}).get(case_id)
        if rule and not is_missing(rule.get("nominal_hz")):
            return float(rule["nominal_hz"]), "case_override"
    return original_nominal_hz, "filename_nominal" if original_nominal_hz else "unknown"


def estimate_carrier(
    ch1: np.ndarray,
    fs: float,
    nominal_hz: float | None,
    row: dict[str, Any],
    config: dict[str, Any],
) -> dict[str, Any]:
    carrier_cfg = config["carrier"]
    nperseg = min(int(carrier_cfg.get("welch_nperseg", 262144)), len(ch1))
    nperseg = max(4096, nperseg)
    centered = np.asarray(ch1, dtype=np.float32) - float(np.mean(ch1))
    freqs, psd = signal.welch(
        centered,
        fs=fs,
        window="hann",
        nperseg=nperseg,
        noverlap=nperseg // 2,
        detrend=False,
        scaling="density",
    )

    search_low, search_high, search_source = get_carrier_search_range(row, fs, nominal_hz, config)

    search_mask = (freqs >= search_low) & (freqs <= search_high)
    if not np.any(search_mask):
        raise ValueError(f"Carrier search range has no PSD bins: {search_low}..{search_high} Hz")

    search_psd = psd[search_mask]
    search_freqs = freqs[search_mask]
    peak_idx = int(np.argmax(search_psd))
    carrier_estimated_hz = float(search_freqs[peak_idx])
    peak_power = float(search_psd[peak_idx])

    noise_mask = search_mask & (np.abs(freqs - carrier_estimated_hz) > 200.0)
    noise_power = float(np.median(psd[noise_mask])) if np.any(noise_mask) else float(np.median(search_psd))
    carrier_snr = safe_db(peak_power / max(noise_power, 1e-30))

    sideband_4k = sideband_snr(freqs, psd, carrier_estimated_hz, 4000.0)
    sideband_8k = sideband_snr(freqs, psd, carrier_estimated_hz, 8000.0)
    offset = float("nan") if not nominal_hz else carrier_estimated_hz - nominal_hz

    return {
        "carrier_estimated_hz": carrier_estimated_hz,
        "carrier_offset_hz": offset,
        "carrier_snr": carrier_snr,
        "sideband_snr_4k": sideband_4k,
        "sideband_snr_8k": sideband_8k,
        "carrier_search_low_hz": search_low,
        "carrier_search_high_hz": search_high,
        "carrier_search_source": search_source,
        "spectrum_freqs": freqs.astype(np.float32),
        "spectrum_psd": psd.astype(np.float32),
    }


def sideband_snr(freqs: np.ndarray, psd: np.ndarray, fc: float, band_hz: float) -> float:
    sideband_mask = (
        ((freqs >= fc + 300.0) & (freqs <= fc + band_hz))
        | ((freqs >= fc - band_hz) & (freqs <= fc - 300.0))
    )
    noise_mask = (
        ((freqs >= fc + band_hz + 1000.0) & (freqs <= fc + band_hz + 5000.0))
        | ((freqs >= fc - band_hz - 5000.0) & (freqs <= fc - band_hz - 1000.0))
    )
    if not np.any(sideband_mask):
        return float("nan")
    signal_power = float(np.mean(psd[sideband_mask]))
    if np.any(noise_mask):
        noise_power = float(np.median(psd[noise_mask]))
    else:
        carrier_exclusion = np.abs(freqs - fc) > band_hz
        noise_power = float(np.median(psd[carrier_exclusion])) if np.any(carrier_exclusion) else float(np.median(psd))
    return safe_db(signal_power / max(noise_power, 1e-30))


def butter_sos(kind: str, fs: float, cutoff: float | tuple[float, float], order: int = 6) -> np.ndarray:
    nyq = fs / 2.0
    if isinstance(cutoff, tuple):
        low = max(1.0, cutoff[0])
        high = min(nyq * 0.98, cutoff[1])
        if high <= low:
            raise ValueError(f"Invalid bandpass cutoff: {cutoff} for fs={fs}")
        return signal.butter(order, (low, high), btype=kind, fs=fs, output="sos")
    fixed = min(max(1.0, float(cutoff)), nyq * 0.98)
    return signal.butter(order, fixed, btype=kind, fs=fs, output="sos")


def sos_filter(sos: np.ndarray, x: np.ndarray) -> np.ndarray:
    return signal.sosfilt(sos, x).astype(np.float32, copy=False)


def resample_to_target(x: np.ndarray, fs: float, target_fs: int) -> np.ndarray:
    fs_i = int(round(fs))
    if abs(fs_i - fs) < 1e-6:
        gcd = math.gcd(fs_i, target_fs)
        up = target_fs // gcd
        down = fs_i // gcd
        return signal.resample_poly(x, up, down).astype(np.float32, copy=False)
    target_len = int(round(len(x) * target_fs / fs))
    return signal.resample(x, target_len).astype(np.float32, copy=False)


def normalize_audio(x: np.ndarray, config: dict[str, Any]) -> np.ndarray:
    audio_cfg = config["audio"]
    y = np.asarray(x, dtype=np.float32)
    y = y - float(np.mean(y))
    rms = float(np.sqrt(np.mean(np.square(y))) + 1e-12)
    target_rms = float(audio_cfg.get("target_rms", 0.1))
    if rms > 1e-9:
        y = y * (target_rms / rms)
    peak = float(np.max(np.abs(y)) + 1e-12)
    peak_limit = float(audio_cfg.get("peak_limit", 0.98))
    if peak > peak_limit:
        y = y * (peak_limit / peak)
    return y.astype(np.float32, copy=False)


def write_float_wav(path: Path, sample_rate: int, audio: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(audio, -1.0, 1.0)
    wavfile.write(path, sample_rate, (clipped * 32767.0).astype(np.int16))


def preprocess_signals(
    ch1: np.ndarray,
    ch2: np.ndarray,
    fs: float,
    carrier_hz: float,
    config: dict[str, Any],
) -> dict[str, np.ndarray]:
    carrier_cfg = config["carrier"]
    audio_cfg = config["audio"]
    target_fs = int(audio_cfg["analysis_sample_rate"])

    band_width = float(carrier_cfg["bandpass_width_hz"])
    bp_sos = butter_sos("bandpass", fs, (carrier_hz - band_width / 2.0, carrier_hz + band_width / 2.0), order=4)
    ch1_centered = ch1.astype(np.float32, copy=False) - float(np.mean(ch1))
    ch1_bp = sos_filter(bp_sos, ch1_centered)

    envelope = np.abs(signal.hilbert(ch1_bp)).astype(np.float32, copy=False)
    envelope = envelope - float(np.mean(envelope))
    voice_lpf = min(float(audio_cfg["voice_lpf_hz"]), target_fs * 0.49)
    env_lpf_sos = butter_sos("lowpass", fs, voice_lpf, order=6)
    hilbert_high = sos_filter(env_lpf_sos, envelope)
    hilbert_16k = normalize_audio(resample_to_target(hilbert_high, fs, target_fs), config)

    n = len(ch1_bp)
    t = np.arange(n, dtype=np.float32) / np.float32(fs)
    phase = (2.0 * np.pi * np.float32(carrier_hz)) * t
    i_high = 2.0 * ch1_bp * np.cos(phase)
    q_high = -2.0 * ch1_bp * np.sin(phase)
    iq_lpf_sos = butter_sos("lowpass", fs, voice_lpf, order=6)
    i_base = sos_filter(iq_lpf_sos, i_high.astype(np.float32, copy=False))
    q_base = sos_filter(iq_lpf_sos, q_high.astype(np.float32, copy=False))
    i_16k = normalize_audio(resample_to_target(i_base, fs, target_fs), config)
    q_16k = normalize_audio(resample_to_target(q_base, fs, target_fs), config)
    mag_base = np.sqrt(np.square(i_base) + np.square(q_base)).astype(np.float32, copy=False)
    h1_mag_16k = normalize_audio(resample_to_target(mag_base, fs, target_fs), config)

    mic_16k_raw = resample_to_target(ch2.astype(np.float32, copy=False) - float(np.mean(ch2)), fs, target_fs)
    mic_hp = butter_sos("highpass", target_fs, float(audio_cfg["mic_highpass_hz"]), order=4)
    mic_processed = sos_filter(mic_hp, mic_16k_raw)
    mic_lpf_hz = min(float(audio_cfg["mic_lowpass_hz"]), target_fs * 0.49)
    mic_lp = butter_sos("lowpass", target_fs, mic_lpf_hz, order=6)
    mic_processed = sos_filter(mic_lp, mic_processed)
    mic_ref_16k = normalize_audio(mic_processed, config)

    min_len = min(len(mic_ref_16k), len(hilbert_16k), len(i_16k), len(q_16k), len(h1_mag_16k))
    return {
        "mic_ref": mic_ref_16k[:min_len].astype(np.float32, copy=False),
        "hilbert": hilbert_16k[:min_len].astype(np.float32, copy=False),
        "h1_i": i_16k[:min_len].astype(np.float32, copy=False),
        "h1_q": q_16k[:min_len].astype(np.float32, copy=False),
        "h1_mag": h1_mag_16k[:min_len].astype(np.float32, copy=False),
    }


def standardize_for_corr(x: np.ndarray) -> np.ndarray:
    y = np.asarray(x, dtype=np.float64)
    y = y - float(np.mean(y))
    std = float(np.sqrt(np.mean(np.square(y))) + 1e-12)
    return y / std


def estimate_delay(h1_mag: np.ndarray, mic_ref: np.ndarray, sample_rate: int, config: dict[str, Any]) -> tuple[int, float, float]:
    a = standardize_for_corr(h1_mag)
    b = standardize_for_corr(mic_ref)
    corr = signal.correlate(a, b, mode="full", method="fft")
    lags = signal.correlation_lags(len(a), len(b), mode="full")
    max_lag = int(float(config["metrics"].get("max_lag_seconds", 1.0)) * sample_rate)
    mask = np.abs(lags) <= max_lag
    corr = corr[mask]
    lags = lags[mask]
    idx = int(np.argmax(np.abs(corr)))
    lag = int(lags[idx])
    max_corr = float(abs(corr[idx]) / max(len(a), len(b)))
    return lag, lag / float(sample_rate), max_corr


def align_by_delay(candidate: np.ndarray, reference: np.ndarray, delay_samples: int) -> tuple[np.ndarray, np.ndarray]:
    if delay_samples > 0:
        candidate_aligned = candidate[delay_samples:]
        reference_aligned = reference[: len(candidate_aligned)]
    elif delay_samples < 0:
        reference_aligned = reference[-delay_samples:]
        candidate_aligned = candidate[: len(reference_aligned)]
    else:
        n = min(len(candidate), len(reference))
        candidate_aligned = candidate[:n]
        reference_aligned = reference[:n]
    n = min(len(candidate_aligned), len(reference_aligned))
    return candidate_aligned[:n], reference_aligned[:n]


def pearson_corr(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3 or len(b) < 3:
        return float("nan")
    aa = standardize_for_corr(a)
    bb = standardize_for_corr(b)
    return float(np.mean(aa[: len(bb)] * bb[: len(aa)]))


def hz_to_mel(hz: np.ndarray | float) -> np.ndarray | float:
    return 2595.0 * np.log10(1.0 + np.asarray(hz) / 700.0)


def mel_to_hz(mel: np.ndarray | float) -> np.ndarray | float:
    return 700.0 * (10.0 ** (np.asarray(mel) / 2595.0) - 1.0)


def mel_filterbank(sample_rate: int, n_fft: int, n_mels: int = 40, fmin: float = 50.0, fmax: float | None = None) -> np.ndarray:
    fmax = fmax or sample_rate / 2.0
    mel_points = np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2)
    hz_points = mel_to_hz(mel_points)
    bins = np.floor((n_fft + 1) * hz_points / sample_rate).astype(int)
    bins = np.clip(bins, 0, n_fft // 2)
    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for i in range(1, n_mels + 1):
        left, center, right = bins[i - 1], bins[i], bins[i + 1]
        if center > left:
            fb[i - 1, left:center] = (np.arange(left, center) - left) / (center - left)
        if right > center:
            fb[i - 1, center:right] = (right - np.arange(center, right)) / (right - center)
    return fb


def stft_power(x: np.ndarray, sample_rate: int, n_fft: int, hop_length: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    freqs, times, zxx = signal.stft(
        x,
        fs=sample_rate,
        nperseg=n_fft,
        noverlap=max(0, n_fft - hop_length),
        boundary=None,
        padded=False,
    )
    return freqs, times, np.square(np.abs(zxx)).astype(np.float32, copy=False)


def log_mel(x: np.ndarray, sample_rate: int, n_fft: int, hop_length: int) -> np.ndarray:
    _, _, power = stft_power(x, sample_rate, n_fft, hop_length)
    fb = mel_filterbank(sample_rate, n_fft)
    mel = fb @ power
    return np.log10(mel + 1e-10).astype(np.float32, copy=False)


def cosine_flat(a: np.ndarray, b: np.ndarray) -> float:
    n_frames = min(a.shape[-1], b.shape[-1])
    if n_frames <= 0:
        return float("nan")
    aa = a[:, :n_frames].ravel().astype(np.float64)
    bb = b[:, :n_frames].ravel().astype(np.float64)
    aa = aa - float(np.mean(aa))
    bb = bb - float(np.mean(bb))
    denom = float(np.linalg.norm(aa) * np.linalg.norm(bb) + 1e-12)
    return float(np.dot(aa, bb) / denom)


def lsd_metric(a: np.ndarray, b: np.ndarray, sample_rate: int, n_fft: int, hop_length: int) -> float:
    _, _, pa = stft_power(a, sample_rate, n_fft, hop_length)
    _, _, pb = stft_power(b, sample_rate, n_fft, hop_length)
    n_frames = min(pa.shape[-1], pb.shape[-1])
    if n_frames <= 0:
        return float("nan")
    la = 10.0 * np.log10(pa[:, :n_frames] + 1e-10)
    lb = 10.0 * np.log10(pb[:, :n_frames] + 1e-10)
    return float(np.sqrt(np.mean(np.square(la - lb))))


def si_sdr_metric(estimate: np.ndarray, reference: np.ndarray) -> float:
    if len(estimate) < 3 or len(reference) < 3:
        return float("nan")
    est = estimate.astype(np.float64) - float(np.mean(estimate))
    ref = reference.astype(np.float64) - float(np.mean(reference))
    scale = float(np.dot(est, ref) / (np.dot(ref, ref) + 1e-12))
    target = scale * ref
    noise = est - target
    return float(10.0 * np.log10((np.sum(target**2) + 1e-12) / (np.sum(noise**2) + 1e-12)))


def compute_metrics(signals: dict[str, np.ndarray], sample_rate: int, config: dict[str, Any]) -> dict[str, float]:
    metrics_cfg = config["metrics"]
    visuals_cfg = config["visuals"]
    n_fft = int(visuals_cfg.get("n_fft", 1024))
    hop = int(visuals_cfg.get("hop_length", 256))

    delay_samples, delay_seconds, max_corr = estimate_delay(signals["h1_mag"], signals["mic_ref"], sample_rate, config)
    h1_aligned, mic_aligned = align_by_delay(signals["h1_mag"], signals["mic_ref"], delay_samples)
    hilbert_aligned, mic_for_hilbert = align_by_delay(signals["hilbert"], signals["mic_ref"], delay_samples)

    out: dict[str, float] = {
        "delay_samples_16k": float(delay_samples),
        "delay_seconds": delay_seconds,
        "max_corr": max_corr,
        "corr_waveform": pearson_corr(h1_aligned, mic_aligned) if metrics_cfg.get("compute_corr", True) else float("nan"),
        "hilbert_corr_waveform": pearson_corr(hilbert_aligned, mic_for_hilbert) if metrics_cfg.get("compute_corr", True) else float("nan"),
    }

    h1_env = np.abs(signal.hilbert(h1_aligned)).astype(np.float32, copy=False)
    mic_env = np.abs(signal.hilbert(mic_aligned)).astype(np.float32, copy=False)
    hilbert_env = np.abs(signal.hilbert(hilbert_aligned)).astype(np.float32, copy=False)
    mic_hilbert_env = np.abs(signal.hilbert(mic_for_hilbert)).astype(np.float32, copy=False)
    out["corr_envelope"] = pearson_corr(h1_env, mic_env)
    out["hilbert_corr_envelope"] = pearson_corr(hilbert_env, mic_hilbert_env)

    if metrics_cfg.get("compute_mel_cosine", True):
        mic_mel = log_mel(mic_aligned, sample_rate, n_fft, hop)
        h1_mel = log_mel(h1_aligned, sample_rate, n_fft, hop)
        hilbert_mel = log_mel(hilbert_aligned, sample_rate, n_fft, hop)
        out["mel_cosine"] = cosine_flat(h1_mel, mic_mel)
        out["hilbert_mel_cosine"] = cosine_flat(hilbert_mel, mic_mel)
    else:
        out["mel_cosine"] = float("nan")
        out["hilbert_mel_cosine"] = float("nan")

    out["lsd"] = lsd_metric(h1_aligned, mic_aligned, sample_rate, n_fft, hop) if metrics_cfg.get("compute_lsd", True) else float("nan")
    out["si_sdr"] = si_sdr_metric(h1_aligned, mic_aligned) if metrics_cfg.get("compute_si_sdr", True) else float("nan")
    return out


def save_audio_and_features(paths: dict[str, Path], signals: dict[str, np.ndarray], sample_rate: int) -> None:
    np.save(paths["mic_ref_npy_path"], signals["mic_ref"].astype(np.float32, copy=False))
    np.save(paths["hilbert_npy_path"], signals["hilbert"].astype(np.float32, copy=False))
    np.save(paths["h1_i_npy_path"], signals["h1_i"].astype(np.float32, copy=False))
    np.save(paths["h1_q_npy_path"], signals["h1_q"].astype(np.float32, copy=False))
    np.save(paths["h1_mag_npy_path"], signals["h1_mag"].astype(np.float32, copy=False))
    three_ch = np.stack([signals["h1_i"], signals["h1_q"], signals["h1_mag"]], axis=0).astype(np.float32, copy=False)
    np.save(paths["h1_audio_3ch_npy_path"], three_ch)

    write_float_wav(paths["mic_ref_wav_path"], sample_rate, signals["mic_ref"])
    write_float_wav(paths["hilbert_wav_path"], sample_rate, signals["hilbert"])
    write_float_wav(paths["h1_i_wav_path"], sample_rate, signals["h1_i"])
    write_float_wav(paths["h1_q_wav_path"], sample_rate, signals["h1_q"])
    write_float_wav(paths["iq_mag_wav_path"], sample_rate, signals["h1_mag"])


def spectrogram_db(x: np.ndarray, sample_rate: int, n_fft: int, hop: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    freqs, times, power = stft_power(x, sample_rate, n_fft, hop)
    return freqs, times, 10.0 * np.log10(power + 1e-10)


def plot_waveform(paths: dict[str, Path], signals: dict[str, np.ndarray], sample_rate: int, config: dict[str, Any]) -> None:
    max_seconds = float(config["visuals"].get("max_plot_seconds", 8))
    n = min(len(signals["mic_ref"]), int(max_seconds * sample_rate))
    t = np.arange(n) / sample_rate
    fig, axes = plt.subplots(5, 1, figsize=(12, 8), sharex=True)
    for ax, key, title in zip(
        axes,
        ["mic_ref", "hilbert", "h1_i", "h1_q", "h1_mag"],
        ["mic_ref", "hilbert", "H1_I", "H1_Q", "H1_mag"],
    ):
        ax.plot(t, signals[key][:n], linewidth=0.7)
        ax.set_ylabel(title)
        ax.grid(True, alpha=0.25)
    axes[-1].set_xlabel("Time (s)")
    fig.tight_layout()
    fig.savefig(paths["visual_waveform_path"], dpi=130)
    plt.close(fig)


def plot_spectrum(
    paths: dict[str, Path],
    spectrum: dict[str, Any],
    nominal_hz: float | None,
    config: dict[str, Any],
) -> None:
    freqs = spectrum["spectrum_freqs"]
    psd = spectrum["spectrum_psd"]
    fc = float(spectrum["carrier_estimated_hz"])
    offset = spectrum["carrier_offset_hz"]
    zoom_width = float(config["carrier"].get("zoom_width_hz", 10000))
    db = 10.0 * np.log10(psd + 1e-30)

    fig, axes = plt.subplots(2, 1, figsize=(12, 7))
    full_mask = freqs <= min(100000.0, float(freqs[-1]))
    axes[0].plot(freqs[full_mask], db[full_mask], linewidth=0.8)
    axes[0].set_title("CH1 spectrum")
    axes[0].set_xlabel("Frequency (Hz)")
    axes[0].set_ylabel("PSD (dB)")
    axes[0].grid(True, alpha=0.25)

    zoom_mask = (freqs >= fc - zoom_width) & (freqs <= fc + zoom_width)
    axes[1].plot(freqs[zoom_mask], db[zoom_mask], linewidth=0.8)
    axes[1].axvline(fc, color="tab:red", linestyle="--", label=f"estimated {fc:.1f} Hz")
    if nominal_hz:
        axes[1].axvline(nominal_hz, color="tab:green", linestyle=":", label=f"nominal {nominal_hz:.1f} Hz")
    axes[1].set_title(f"H01 zoom, offset={format_numeric(offset, 3)} Hz")
    axes[1].set_xlabel("Frequency (Hz)")
    axes[1].set_ylabel("PSD (dB)")
    axes[1].legend(loc="best")
    axes[1].grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(paths["visual_spectrum_path"], dpi=130)
    plt.close(fig)


def plot_spectrogram(paths: dict[str, Path], signals: dict[str, np.ndarray], sample_rate: int, config: dict[str, Any]) -> None:
    n_fft = int(config["visuals"].get("n_fft", 1024))
    hop = int(config["visuals"].get("hop_length", 256))
    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    for ax, key, title in zip(axes, ["mic_ref", "hilbert", "h1_mag"], ["mic_ref", "hilbert", "H1_mag"]):
        freqs, times, db = spectrogram_db(signals[key], sample_rate, n_fft, hop)
        image = ax.pcolormesh(times, freqs, db, shading="auto", cmap="magma")
        ax.set_ylabel(f"{title}\nHz")
        fig.colorbar(image, ax=ax, pad=0.01)
    axes[-1].set_xlabel("Time (s)")
    fig.tight_layout()
    fig.savefig(paths["visual_spectrogram_path"], dpi=130)
    plt.close(fig)


def plot_comparison(
    paths: dict[str, Path],
    signals: dict[str, np.ndarray],
    sample_rate: int,
    metrics: dict[str, float],
    config: dict[str, Any],
) -> None:
    max_seconds = float(config["visuals"].get("max_plot_seconds", 8))
    n = min(len(signals["mic_ref"]), int(max_seconds * sample_rate))
    t = np.arange(n) / sample_rate
    n_fft = int(config["visuals"].get("n_fft", 1024))
    hop = int(config["visuals"].get("hop_length", 256))

    fig, axes = plt.subplots(4, 1, figsize=(12, 10))
    axes[0].plot(t, signals["mic_ref"][:n], label="mic_ref", linewidth=0.7)
    axes[0].plot(t, signals["hilbert"][:n], label="hilbert", linewidth=0.7, alpha=0.8)
    axes[0].plot(t, signals["h1_mag"][:n], label="H1_mag", linewidth=0.7, alpha=0.8)
    axes[0].legend(loc="upper right")
    axes[0].grid(True, alpha=0.25)
    axes[0].set_title(
        "mic_ref vs hilbert vs H1_mag | "
        f"delay={format_numeric(metrics.get('delay_seconds'), 4)}s "
        f"mel={format_numeric(metrics.get('mel_cosine'), 4)} "
        f"corr_env={format_numeric(metrics.get('corr_envelope'), 4)}"
    )
    for ax, key, title in zip(axes[1:], ["mic_ref", "hilbert", "h1_mag"], ["mic_ref mel-ish spectrogram", "hilbert", "H1_mag"]):
        freqs, times, db = spectrogram_db(signals[key], sample_rate, n_fft, hop)
        image = ax.pcolormesh(times, freqs, db, shading="auto", cmap="viridis")
        ax.set_ylabel(title)
        fig.colorbar(image, ax=ax, pad=0.01)
    axes[-1].set_xlabel("Time (s)")
    fig.tight_layout()
    fig.savefig(paths["visual_comparison_path"], dpi=130)
    plt.close(fig)


def save_visuals(
    paths: dict[str, Path],
    signals: dict[str, np.ndarray],
    sample_rate: int,
    spectrum: dict[str, Any],
    nominal_hz: float | None,
    metrics: dict[str, float],
    config: dict[str, Any],
) -> None:
    plot_waveform(paths, signals, sample_rate, config)
    plot_spectrum(paths, spectrum, nominal_hz, config)
    plot_spectrogram(paths, signals, sample_rate, config)
    plot_comparison(paths, signals, sample_rate, metrics, config)


def numeric_text(value: Any, decimals: int = 6) -> str:
    number = to_float(value)
    if number is None or not np.isfinite(number):
        return "NaN"
    return f"{number:.{decimals}f}".rstrip("0").rstrip(".")


def process_one_voice(
    row: dict[str, str],
    dirs: dict[str, Path],
    scene_fs: dict[str, float],
    global_fs: float | None,
    config: dict[str, Any],
    make_visuals: bool,
) -> dict[str, Any]:
    case_id = row["case_id"]
    paths = case_output_paths(case_id, dirs)
    fs, fs_warning = resolve_fs(row, scene_fs, global_fs)
    nominal_hz = to_float(row.get("carrier_nominal_hz"))
    if nominal_hz is None:
        carrier_khz = to_float(row.get("carrier_khz_from_name"))
        nominal_hz = carrier_khz * 1000.0 if carrier_khz else None
    original_nominal_hz = nominal_hz
    nominal_hz, nominal_source = get_effective_nominal_hz(row, original_nominal_hz, config)

    ch1, ch2, data_start, csv_warnings = read_voice_csv(row)
    spectrum = estimate_carrier(ch1, fs, nominal_hz, row, config)
    carrier_hz = float(spectrum["carrier_estimated_hz"])
    signals = preprocess_signals(ch1, ch2, fs, carrier_hz, config)
    sample_rate = int(config["audio"]["analysis_sample_rate"])
    metrics = compute_metrics(signals, sample_rate, config) if config["metrics"].get("enabled", True) else {}
    save_audio_and_features(paths, signals, sample_rate)
    if make_visuals and config["visuals"].get("enabled", True):
        save_visuals(paths, signals, sample_rate, spectrum, nominal_hz, metrics, config)

    warnings = [fs_warning] if fs_warning else []
    warnings.extend(csv_warnings)
    if nominal_source == "case_override":
        warnings.append("carrier_nominal_case_override")
    if data_start != parse_int(row.get("data_start_line"), data_start):
        warnings.append("data_start_line_auto_detected")

    out = dict(row)
    out.update(path_fields_as_text(paths))
    out.update(
        {
            "carrier_estimated_hz": numeric_text(spectrum["carrier_estimated_hz"], 6),
            "carrier_offset_hz": numeric_text(spectrum["carrier_offset_hz"], 6),
            "carrier_snr": numeric_text(spectrum["carrier_snr"], 6),
            "sideband_snr_4k": numeric_text(spectrum["sideband_snr_4k"], 6),
            "sideband_snr_8k": numeric_text(spectrum["sideband_snr_8k"], 6),
            "carrier_nominal_original_hz": numeric_text(original_nominal_hz, 6),
            "carrier_nominal_effective_hz": numeric_text(nominal_hz, 6),
            "carrier_nominal_source": nominal_source,
            "carrier_search_low_hz": numeric_text(spectrum["carrier_search_low_hz"], 6),
            "carrier_search_high_hz": numeric_text(spectrum["carrier_search_high_hz"], 6),
            "carrier_search_source": spectrum["carrier_search_source"],
            "preprocess_status": "success",
            "preprocess_warning": ";".join(warnings),
        }
    )
    if nominal_source == "case_override" and nominal_hz:
        out["carrier_nominal_hz"] = numeric_text(nominal_hz, 6)
    for key in [
        "delay_samples_16k",
        "delay_seconds",
        "max_corr",
        "corr_waveform",
        "corr_envelope",
        "mel_cosine",
        "lsd",
        "si_sdr",
        "hilbert_corr_waveform",
        "hilbert_corr_envelope",
        "hilbert_mel_cosine",
    ]:
        out[key] = numeric_text(metrics.get(key), 6)
    return out


def load_previous_preprocess(path: Path) -> dict[str, dict[str, str]]:
    if not path.exists():
        return {}
    rows = read_csv_rows(path)
    return {row.get("case_id", ""): row for row in rows if row.get("case_id")}


def empty_preprocess_row(row: dict[str, str], dirs: dict[str, Path], status: str, warning: str) -> dict[str, Any]:
    out = dict(row)
    out.update(path_fields_as_text(case_output_paths(row["case_id"], dirs)))
    for field in PREPROCESS_FIELDS:
        out.setdefault(field, "NaN")
    out["preprocess_status"] = status
    out["preprocess_warning"] = warning
    return out


def output_time_span(rows: list[dict[str, Any]]) -> tuple[str, str]:
    mtimes = []
    for row in rows:
        path_text = row.get("h1_audio_3ch_npy_path")
        if not path_text or is_missing(path_text):
            continue
        path = Path(str(path_text))
        if path.exists():
            mtimes.append(path.stat().st_mtime)
    if not mtimes:
        return "", ""
    start = datetime.fromtimestamp(min(mtimes)).astimezone().isoformat(timespec="seconds")
    end = datetime.fromtimestamp(max(mtimes)).astimezone().isoformat(timespec="seconds")
    return start, end


def generate_voice_preprocess_report(rows: list[dict[str, Any]], config: dict[str, Any], start_time: str, end_time: str) -> Path:
    paths = output_paths(config)
    report_path = paths["voice_preprocess_report"]
    success_statuses = {"success", "skipped_existing"}
    success_rows = [row for row in rows if row.get("preprocess_status") in success_statuses]
    failed_rows = [row for row in rows if row.get("preprocess_status") == "failed"]
    skipped_rows = [
        row
        for row in rows
        if str(row.get("preprocess_status", "")).startswith("skipped")
        and row.get("preprocess_status") not in success_statuses
    ]
    output_start, output_end = output_time_span(success_rows)
    effective_start = output_start or start_time
    effective_end = output_end or end_time

    overview = markdown_table(
        ["指标", "数值"],
        [
            ["voice 总数", len(rows)],
            ["成功处理数", len(success_rows)],
            ["失败数", len(failed_rows)],
            ["跳过数", len(skipped_rows)],
            ["处理开始时间", effective_start],
            ["处理结束时间", effective_end],
            ["报告生成时间", end_time],
        ],
    )

    scene_table = scene_stats_table(rows)
    speaker_table = speaker_stats_table(rows)
    carrier_table = carrier_stats_table(rows)
    h1_quality = h1_quality_section(rows)
    judgement = training_judgement(rows)

    report = f"""# Voice 预处理质量报告

## 1. 处理概况

{overview}

## 2. 按 scene_id 统计

{scene_table}

## 3. 按 speaker_id 统计

{speaker_table}

## 4. 载波估计统计

{carrier_table}

## 5. H1 解调质量统计

{h1_quality}

## 6. 训练可用性判断

{judgement}
"""
    report_path.write_text(report, encoding="utf-8")
    return report_path


def mean_std(values: list[float]) -> tuple[float, float]:
    clean = np.array([value for value in values if np.isfinite(value)], dtype=np.float64)
    if len(clean) == 0:
        return float("nan"), float("nan")
    return float(np.mean(clean)), float(np.std(clean))


def row_float(row: dict[str, Any], key: str) -> float:
    value = to_float(row.get(key))
    return value if value is not None else float("nan")


def scene_stats_table(rows: list[dict[str, Any]]) -> str:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[str(row.get("scene_id", "unknown"))].append(row)
    table_rows = []
    for scene_id in sorted(groups):
        scene_rows = groups[scene_id]
        success_rows = [row for row in scene_rows if row.get("preprocess_status") in {"success", "skipped_existing"}]
        failed_count = sum(1 for row in scene_rows if row.get("preprocess_status") == "failed")
        mean_fc, _ = mean_std([row_float(row, "carrier_estimated_hz") for row in success_rows])
        mean_offset, _ = mean_std([row_float(row, "carrier_offset_hz") for row in success_rows])
        mean_snr, _ = mean_std([row_float(row, "sideband_snr_4k") for row in success_rows])
        mean_mel, _ = mean_std([row_float(row, "mel_cosine") for row in success_rows])
        mean_corr, _ = mean_std([row_float(row, "corr_envelope") for row in success_rows])
        table_rows.append(
            [
                scene_id,
                len(scene_rows),
                len(success_rows),
                failed_count,
                format_numeric(mean_fc, 3),
                format_numeric(mean_offset, 3),
                format_numeric(mean_snr, 3),
                format_numeric(mean_mel, 4),
                format_numeric(mean_corr, 4),
            ]
        )
    return markdown_table(
        [
            "scene_id",
            "voice_count",
            "success_count",
            "failed_count",
            "mean_carrier_estimated_hz",
            "mean_offset_hz",
            "mean_sideband_snr_4k",
            "mean_mel_cosine",
            "mean_corr_envelope",
        ],
        table_rows,
    )


def speaker_stats_table(rows: list[dict[str, Any]]) -> str:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[str(row.get("speaker_id", "unknown"))].append(row)
    table_rows = []
    for speaker in ["m1", "m2", "w1", "w2", "man1", "man2", "woman1", "woman2", "unknown"]:
        speaker_rows = groups.get(speaker, [])
        success_rows = [row for row in speaker_rows if row.get("preprocess_status") in {"success", "skipped_existing"}]
        mean_mel, _ = mean_std([row_float(row, "mel_cosine") for row in success_rows])
        mean_corr, _ = mean_std([row_float(row, "corr_envelope") for row in success_rows])
        table_rows.append([speaker, len(speaker_rows), len(success_rows), format_numeric(mean_mel, 4), format_numeric(mean_corr, 4)])
    return markdown_table(["speaker_id", "count", "success_count", "mean_mel_cosine", "mean_corr_envelope"], table_rows)


def carrier_stats_table(rows: list[dict[str, Any]]) -> str:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[str(row.get("scene_id", "unknown"))].append(row)
    table_rows = []
    for scene_id in sorted(groups):
        scene_rows = [row for row in groups[scene_id] if row.get("preprocess_status") in {"success", "skipped_existing"}]
        nominal = groups[scene_id][0].get("carrier_nominal_hz", "NaN")
        mean_fc, std_fc = mean_std([row_float(row, "carrier_estimated_hz") for row in scene_rows])
        mean_offset, std_offset = mean_std([row_float(row, "carrier_offset_hz") for row in scene_rows])
        table_rows.append(
            [
                scene_id,
                nominal,
                format_numeric(mean_fc, 3),
                format_numeric(std_fc, 3),
                format_numeric(mean_offset, 3),
                format_numeric(std_offset, 3),
            ]
        )
    return markdown_table(
        [
            "scene_id",
            "carrier_nominal_hz",
            "carrier_estimated_hz_mean",
            "carrier_estimated_hz_std",
            "carrier_offset_hz_mean",
            "carrier_offset_hz_std",
        ],
        table_rows,
    )


def cases_rank_table(rows: list[dict[str, Any]], reverse: bool) -> str:
    success_rows = [row for row in rows if row.get("preprocess_status") in {"success", "skipped_existing"}]
    success_rows.sort(
        key=lambda row: (
            str(row.get("scene_id", "unknown")),
            row_float(row, "mel_cosine") if np.isfinite(row_float(row, "mel_cosine")) else (-999 if reverse else 999),
        ),
        reverse=reverse,
    )
    per_scene_counts: Counter[str] = Counter()
    selected = []
    for row in success_rows:
        scene_id = str(row.get("scene_id", "unknown"))
        if per_scene_counts[scene_id] >= 10:
            continue
        per_scene_counts[scene_id] += 1
        selected.append(
            [
                scene_id,
                row.get("case_id", ""),
                row.get("speaker_id", ""),
                row.get("take_id", ""),
                format_numeric(row.get("mel_cosine"), 4),
                format_numeric(row.get("corr_envelope"), 4),
                format_numeric(row.get("sideband_snr_4k"), 3),
            ]
        )
    return markdown_table(
        ["scene_id", "case_id", "speaker_id", "take_id", "mel_cosine", "corr_envelope", "sideband_snr_4k"],
        selected,
    )


def h1_quality_section(rows: list[dict[str, Any]]) -> str:
    success_rows = [row for row in rows if row.get("preprocess_status") in {"success", "skipped_existing"}]
    mean_h1_mel, _ = mean_std([row_float(row, "mel_cosine") for row in success_rows])
    mean_h1_corr, _ = mean_std([row_float(row, "corr_envelope") for row in success_rows])
    mean_hilbert_mel, _ = mean_std([row_float(row, "hilbert_mel_cosine") for row in success_rows])
    mean_hilbert_corr, _ = mean_std([row_float(row, "hilbert_corr_envelope") for row in success_rows])
    summary = markdown_table(
        ["指标", "平均值"],
        [
            ["H1_mag vs mic_ref mean_mel_cosine", format_numeric(mean_h1_mel, 4)],
            ["H1_mag vs mic_ref mean_corr_envelope", format_numeric(mean_h1_corr, 4)],
            ["Hilbert vs mic_ref mean_mel_cosine", format_numeric(mean_hilbert_mel, 4)],
            ["Hilbert vs mic_ref mean_corr_envelope", format_numeric(mean_hilbert_corr, 4)],
        ],
    )
    return (
        f"{summary}\n\n"
        "### 各 scene 中最差的 case\n\n"
        f"{cases_rank_table(rows, reverse=False)}\n\n"
        "### 各 scene 中最好的 case\n\n"
        f"{cases_rank_table(rows, reverse=True)}"
    )


def training_judgement(rows: list[dict[str, Any]]) -> str:
    success_rows = [row for row in rows if row.get("preprocess_status") in {"success", "skipped_existing"}]
    scene_counts: Counter[str] = Counter(row.get("scene_id", "unknown") for row in success_rows)
    weak_scenes = []
    for scene_id in sorted(scene_counts):
        scene_rows = [row for row in success_rows if row.get("scene_id") == scene_id]
        mean_corr, _ = mean_std([row_float(row, "corr_envelope") for row in scene_rows])
        if np.isfinite(mean_corr) and mean_corr < 0.05:
            weak_scenes.append(scene_id)

    parts = []
    if len(success_rows) >= 500:
        parts.append(f"成功处理 voice 数为 {len(success_rows)}，数量上可以启动 H1 baseline 训练。")
    else:
        parts.append(f"成功处理 voice 数为 {len(success_rows)}，数量上暂未达到 500 个的 H1 baseline 初步门槛。")

    if scene_counts and min(scene_counts.values()) >= 50:
        parts.append("所有 scene 都有较充足的 voice 样本，可以进行 leave-one-scene-out 初步验证。")
    else:
        parts.append("部分 scene 的成功 voice 样本较少，leave-one-scene-out 验证需要谨慎。")

    if weak_scenes:
        parts.append("以下 scene 的 H1_mag 与 mic_ref 相关性较低，后续训练时需要单独关注，可能需要 chirp 条件或补采数据：" + ", ".join(weak_scenes))
    else:
        parts.append("当前未发现按 scene 平均 corr_envelope 极低的场景；后续仍建议结合听感和可视化继续检查。")
    return "\n\n".join(parts)


def carrier_override_baseline_path(config: dict[str, Any], scene_id: str) -> Path:
    paths = output_paths(config)
    if scene_id == "15cm_block_02_41.4kHz_65dB_15cms":
        return paths["manifests"] / "manifest_voice_preprocessed_before_15cm_block_02_override.csv"
    safe_scene = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in scene_id)
    return paths["manifests"] / f"manifest_voice_preprocessed_before_{safe_scene}_override.csv"


def load_baseline_rows(config: dict[str, Any], scene_id: str, fallback_rows: dict[str, dict[str, str]]) -> dict[str, dict[str, str]]:
    baseline_path = carrier_override_baseline_path(config, scene_id)
    if baseline_path.exists():
        rows = read_csv_rows(baseline_path)
        return {row.get("case_id", ""): row for row in rows if row.get("case_id")}
    return fallback_rows


def rows_for_scene(rows: list[dict[str, Any]] | dict[str, dict[str, Any]], scene_id: str) -> list[dict[str, Any]]:
    if isinstance(rows, dict):
        materialized = rows.values()
    else:
        materialized = rows
    return [row for row in materialized if row.get("scene_id") == scene_id]


def metric_mean(rows: list[dict[str, Any]], key: str) -> float:
    mean, _ = mean_std([row_float(row, key) for row in rows])
    return mean


def metric_std(rows: list[dict[str, Any]], key: str) -> float:
    _, std = mean_std([row_float(row, key) for row in rows])
    return std


def generate_carrier_range_override_report(
    scene_id: str,
    config: dict[str, Any],
    old_rows_by_case: dict[str, dict[str, Any]],
    new_rows: list[dict[str, Any]],
) -> Path:
    paths = output_paths(config)
    report_path = paths["carrier_range_override_report"]
    old_scene_rows = rows_for_scene(old_rows_by_case, scene_id)
    new_scene_rows = rows_for_scene(new_rows, scene_id)
    new_by_case = {row.get("case_id", ""): row for row in new_scene_rows}
    case_rules = {
        case_id: rule
        for case_id, rule in config["carrier"].get("case_carrier_overrides", {}).get("rules", {}).items()
        if case_id in new_by_case
    }
    scene_rule = config["carrier"].get("scene_search_overrides", {}).get("rules", {}).get(scene_id, {})
    rule = next(iter(case_rules.values()), scene_rule)
    search_low = rule.get("search_low_hz", "unknown")
    search_high = rule.get("search_high_hz", "unknown")
    corrected_nominal = rule.get("nominal_hz", "unknown")
    reason = rule.get("reason", "")

    carrier_compare = markdown_table(
        [
            "scene_id",
            "old_mean_carrier_estimated_hz",
            "old_std_carrier_estimated_hz",
            "new_mean_carrier_estimated_hz",
            "new_std_carrier_estimated_hz",
            "old_mean_offset_hz",
            "new_mean_offset_hz",
        ],
        [
            [
                scene_id,
                format_numeric(metric_mean(old_scene_rows, "carrier_estimated_hz"), 3),
                format_numeric(metric_std(old_scene_rows, "carrier_estimated_hz"), 3),
                format_numeric(metric_mean(new_scene_rows, "carrier_estimated_hz"), 3),
                format_numeric(metric_std(new_scene_rows, "carrier_estimated_hz"), 3),
                format_numeric(metric_mean(old_scene_rows, "carrier_offset_hz"), 3),
                format_numeric(metric_mean(new_scene_rows, "carrier_offset_hz"), 3),
            ]
        ],
    )

    metric_compare = markdown_table(
        [
            "scene_id",
            "old_mean_sideband_snr_4k",
            "new_mean_sideband_snr_4k",
            "old_mean_mel_cosine",
            "new_mean_mel_cosine",
            "old_mean_corr_envelope",
            "new_mean_corr_envelope",
        ],
        [
            [
                scene_id,
                format_numeric(metric_mean(old_scene_rows, "sideband_snr_4k"), 3),
                format_numeric(metric_mean(new_scene_rows, "sideband_snr_4k"), 3),
                format_numeric(metric_mean(old_scene_rows, "mel_cosine"), 4),
                format_numeric(metric_mean(new_scene_rows, "mel_cosine"), 4),
                format_numeric(metric_mean(old_scene_rows, "corr_envelope"), 4),
                format_numeric(metric_mean(new_scene_rows, "corr_envelope"), 4),
            ]
        ],
    )

    focus_suffixes = [f"w2_{idx:03d}" for idx in range(13, 28)]
    focus_rows = []
    for suffix in focus_suffixes:
        case = next((case_id for case_id in new_by_case if case_id.endswith(suffix)), "")
        if not case:
            continue
        old = old_rows_by_case.get(case, {})
        new = new_by_case[case]
        focus_rows.append(
            [
                case,
                format_numeric(old.get("carrier_estimated_hz"), 3),
                format_numeric(new.get("carrier_estimated_hz"), 3),
                format_numeric(old.get("mel_cosine"), 4),
                format_numeric(new.get("mel_cosine"), 4),
                format_numeric(old.get("corr_envelope"), 4),
                format_numeric(new.get("corr_envelope"), 4),
                new.get("visual_spectrum_path", ""),
            ]
        )
    focus_table = markdown_table(
        [
            "case_id",
            "old_carrier_estimated_hz",
            "new_carrier_estimated_hz",
            "old_mel_cosine",
            "new_mel_cosine",
            "old_corr_envelope",
            "new_corr_envelope",
            "spectrum_path",
        ],
        focus_rows,
    )

    new_carriers = [row_float(row, "carrier_estimated_hz") for row in new_scene_rows]
    target_case_ids = set(case_rules)
    target_rows = [row for row in new_scene_rows if row.get("case_id") in target_case_ids]
    non_target_rows = [row for row in new_scene_rows if row.get("case_id") not in target_case_ids]
    old_std = metric_std(old_scene_rows, "carrier_estimated_hz")
    new_std = metric_std(new_scene_rows, "carrier_estimated_hz")
    count_392 = sum(1 for value in new_carriers if np.isfinite(value) and 39000 <= value <= 39500)
    target_count_45_46 = sum(
        1 for row in target_rows if 45000 <= row_float(row, "carrier_estimated_hz") <= 46000
    )
    non_target_count_41 = sum(
        1 for row in non_target_rows if 41000 <= row_float(row, "carrier_estimated_hz") <= 42000
    )
    all_target_override = all(row.get("carrier_search_source") == "case_override" for row in target_rows)
    all_non_target_default = all(row.get("carrier_search_source") in {"nominal_margin", ""} for row in non_target_rows)
    proceed = (
        count_392 == 0
        and target_rows
        and target_count_45_46 == len(target_rows)
        and non_target_count_41 >= int(0.8 * len(non_target_rows))
        and all_target_override
    )

    conclusion = "\n\n".join(
        [
            f"39.2 kHz 附近的新估计数量：{count_392}。",
            f"特殊 case 中 45–46 kHz 范围内的新估计数量：{target_count_45_46} / {len(target_rows)}。",
            f"非特殊 case 中 41–42 kHz 范围内的新估计数量：{non_target_count_41} / {len(non_target_rows)}。",
            f"scene 内 carrier std：old={format_numeric(old_std, 3)} Hz，new={format_numeric(new_std, 3)} Hz；由于该 scene 现在包含 41.4 kHz 和 45.6 kHz 两个载波簇，std 不再作为单峰稳定性判断。",
            "特殊 case 均使用 case_override 搜索范围。" if all_target_override else "仍有特殊 case 未使用 case_override，需要复查。",
            "非特殊 case 保持默认 nominal_margin 搜索范围。" if all_non_target_default else "部分非特殊 case 没有保持默认搜索范围，需要复查。",
            "可以继续进入 Dataset Builder 阶段。" if proceed else "暂不建议直接进入 Dataset Builder，需要继续复查 carrier 估计或收紧搜索范围。",
        ]
    )

    report = f"""# 15cm_block_02 载波搜索范围修正报告

## 1. 修正原因

15cm_block_02 中多数样本的 H01 仍位于 41.4 kHz 附近，但 `w2_013`–`w2_027` 这一段更特殊，实际强峰位于 45–46 kHz。为避免误改整个 scene，本轮只对这些特殊 case 使用 {format_numeric(search_low, 0)}–{format_numeric(search_high, 0)} Hz 的 case-specific 搜索范围，并将有效 nominal 修正为 {format_numeric(corrected_nominal, 0)} Hz，使 offset 以 45.6 kHz 为参考。

配置原因：{reason}

## 2. 修正前后 carrier 对比

{carrier_compare}

## 3. 指标对比

{metric_compare}

## 4. 重点 case 检查

{focus_table}

## 5. 结论

{conclusion}
"""
    report_path.write_text(report, encoding="utf-8")
    return report_path


def preprocess_voice_dataset(
    config: dict[str, Any],
    overwrite: bool = False,
    limit: int | None = None,
    case_id: str | None = None,
    scene_id: str | None = None,
) -> VoicePreprocessSummary:
    paths = output_paths(config)
    voice_manifest = paths["manifest_voice"]
    if not voice_manifest.exists():
        raise FileNotFoundError(f"Voice manifest not found: {voice_manifest}. Run python main.py --scan first.")

    dirs = prep_output_dirs(config)
    rows = read_csv_rows(voice_manifest)
    previous_rows = load_previous_preprocess(paths["manifest_voice_preprocessed"])
    scene_fs, global_fs = build_scene_fs(rows)
    max_visual_cases = config["visuals"].get("max_visual_cases")
    visual_limit = None if max_visual_cases is None else int(max_visual_cases)

    output_rows: list[dict[str, Any]] = []
    log_rows: list[dict[str, Any]] = []
    failed_rows: list[dict[str, Any]] = []
    start_time = now_local_iso()
    processed_count = 0
    visual_count = 0
    use_filter = bool(case_id or scene_id)
    target_case_id = case_id
    target_scene_id = scene_id

    for index, row in enumerate(rows):
        row_case_id = row["case_id"]
        item_start = now_local_iso()
        paths_for_case = case_output_paths(row_case_id, dirs)
        is_target = True
        if use_filter:
            is_target = True
            if target_case_id is not None and row.get("case_id") != target_case_id:
                is_target = False
            if target_scene_id is not None and row.get("scene_id") != target_scene_id:
                is_target = False

        if use_filter and not is_target:
            previous = previous_rows.get(row_case_id)
            if previous:
                out = dict(previous)
            else:
                out = empty_preprocess_row(row, dirs, "not_target_preserved_missing_previous", "not_target_preserved_missing_previous")
            output_rows.append(out)
            log_rows.append(
                {
                    "case_id": row_case_id,
                    "raw_csv_path": row.get("raw_csv_path"),
                    "scene_id": row.get("scene_id"),
                    "start_time": item_start,
                    "end_time": now_local_iso(),
                    "status": "not_target_preserved",
                    "warning": "",
                }
            )
            continue

        if limit is not None and index >= limit:
            previous = previous_rows.get(row_case_id)
            if previous and previous.get("preprocess_status") in {"success", "skipped_existing"}:
                out = dict(previous)
                out["preprocess_status"] = "skipped_limit"
                out["preprocess_warning"] = "skipped_by_limit_previous_outputs_exist"
            else:
                out = empty_preprocess_row(row, dirs, "skipped_limit", "skipped_by_limit")
            output_rows.append(out)
            log_rows.append(
                {
                    "case_id": row_case_id,
                    "raw_csv_path": row.get("raw_csv_path"),
                    "scene_id": row.get("scene_id"),
                    "start_time": item_start,
                    "end_time": now_local_iso(),
                    "status": "skipped_limit",
                    "warning": out.get("preprocess_warning", ""),
                }
            )
            continue

        if not overwrite and required_outputs_exist(paths_for_case):
            previous = previous_rows.get(row_case_id)
            if previous:
                out = dict(previous)
                if previous.get("preprocess_status") in {"success", "skipped_existing"}:
                    out["preprocess_status"] = "success"
                else:
                    out["preprocess_status"] = "skipped_existing"
                out["preprocess_warning"] = remove_warning(previous.get("preprocess_warning", ""), "skipped_existing_outputs")
            else:
                out = empty_preprocess_row(row, dirs, "skipped_existing", "skipped_existing_outputs")
            output_rows.append(out)
            log_rows.append(
                {
                    "case_id": row_case_id,
                    "raw_csv_path": row.get("raw_csv_path"),
                    "scene_id": row.get("scene_id"),
                    "start_time": item_start,
                    "end_time": now_local_iso(),
                    "status": out.get("preprocess_status", "success"),
                    "warning": merge_warning(out.get("preprocess_warning", ""), "skipped_existing_outputs"),
                }
            )
            continue

        make_visuals = config["visuals"].get("enabled", True) and (visual_limit is None or visual_count < visual_limit)
        try:
            out = process_one_voice(row, dirs, scene_fs, global_fs, config, make_visuals=make_visuals)
            if make_visuals:
                visual_count += 1
            processed_count += 1
            output_rows.append(out)
            log_rows.append(
                {
                    "case_id": row_case_id,
                    "raw_csv_path": row.get("raw_csv_path"),
                    "scene_id": row.get("scene_id"),
                    "start_time": item_start,
                    "end_time": now_local_iso(),
                    "status": out.get("preprocess_status", "success"),
                    "warning": out.get("preprocess_warning", ""),
                }
            )
        except Exception as exc:  # noqa: BLE001 - one failed CSV must not stop the global run.
            failed = empty_preprocess_row(row, dirs, "failed", "preprocess_exception")
            output_rows.append(failed)
            failed_rows.append(
                {
                    "case_id": row_case_id,
                    "raw_csv_path": row.get("raw_csv_path"),
                    "stage": "preprocess_one_voice",
                    "error_message": str(exc),
                    "traceback_short": traceback.format_exc(limit=4).replace("\n", " | "),
                }
            )
            log_rows.append(
                {
                    "case_id": row_case_id,
                    "raw_csv_path": row.get("raw_csv_path"),
                    "scene_id": row.get("scene_id"),
                    "start_time": item_start,
                    "end_time": now_local_iso(),
                    "status": "failed",
                    "warning": str(exc),
                }
            )

    base_fields = list(rows[0].keys()) if rows else []
    fieldnames = base_fields + [field for field in PREPROCESS_FIELDS if field not in base_fields]
    write_csv_rows(paths["manifest_voice_preprocessed"], output_rows, fieldnames)
    write_csv_rows(paths["preprocess_voice_log"], log_rows, LOG_FIELDS)
    write_csv_rows(paths["failed_preprocess_voice"], failed_rows, FAILED_FIELDS)
    end_time = now_local_iso()
    report_path = generate_voice_preprocess_report(output_rows, config, start_time, end_time)
    if target_scene_id:
        baseline_rows = load_baseline_rows(config, target_scene_id, previous_rows)
        generate_carrier_range_override_report(target_scene_id, config, baseline_rows, output_rows)

    success = sum(1 for row in output_rows if row.get("preprocess_status") in {"success", "skipped_existing"})
    failed = sum(1 for row in output_rows if row.get("preprocess_status") == "failed")
    skipped = len(output_rows) - success - failed
    return VoicePreprocessSummary(
        total=len(output_rows),
        success=success,
        failed=failed,
        skipped=skipped,
        manifest_path=paths["manifest_voice_preprocessed"],
        report_path=report_path,
    )


def merge_warning(existing: Any, warning: str) -> str:
    parts = [part for part in str(existing or "").split(";") if part]
    if warning not in parts:
        parts.append(warning)
    return ";".join(parts)


def remove_warning(existing: Any, warning: str) -> str:
    return ";".join(part for part in str(existing or "").split(";") if part and part != warning)
