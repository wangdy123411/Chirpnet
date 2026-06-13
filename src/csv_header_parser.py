from __future__ import annotations

import csv
import os
import re
from pathlib import Path
from typing import Any

from .utils import is_missing


FLOAT_RE = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
PURE_FLOAT_RE = re.compile(rf"^\s*{FLOAT_RE}\s*$")


def read_probe_line_bytes(path: Path, max_lines: int) -> tuple[list[bytes], list[str]]:
    raw_lines: list[bytes] = []
    lines: list[str] = []
    with path.open("rb") as handle:
        for _ in range(max_lines):
            raw_line = handle.readline()
            if raw_line == b"":
                break
            raw_lines.append(raw_line)
            lines.append(raw_line.decode("utf-8-sig", errors="replace").rstrip("\r\n"))
    return raw_lines, lines


def numeric_cells_from_line(line: str) -> list[float]:
    cells: list[str]
    try:
        cells = next(csv.reader([line]))
    except csv.Error:
        cells = re.split(r"[,;\t ]+", line)

    values: list[float] = []
    for cell in cells:
        text = cell.strip()
        if text and PURE_FLOAT_RE.fullmatch(text):
            try:
                values.append(float(text))
            except ValueError:
                continue
    return values


def find_data_start(lines: list[str]) -> tuple[int | None, int]:
    for idx, line in enumerate(lines):
        numeric_values = numeric_cells_from_line(line)
        if len(numeric_values) >= 2:
            return idx, len(numeric_values)
    return None, 0


def convert_dt_to_seconds(value: float, unit: str | None) -> float:
    if not unit:
        return value
    unit_l = unit.lower().replace("μ", "u").replace("µ", "u")
    factors = {
        "s": 1.0,
        "sec": 1.0,
        "secs": 1.0,
        "second": 1.0,
        "seconds": 1.0,
        "ms": 1e-3,
        "us": 1e-6,
        "ns": 1e-9,
    }
    return value * factors.get(unit_l, 1.0)


def convert_fs_to_hz(value: float, unit: str | None) -> float:
    if not unit:
        return value
    unit_l = unit.lower().replace("μ", "u").replace("µ", "u")
    unit_l = unit_l.replace("samples/s", "s/s").replace("sample/s", "s/s")
    factors = {
        "hz": 1.0,
        "khz": 1e3,
        "mhz": 1e6,
        "ghz": 1e9,
        "s/s": 1.0,
        "ks/s": 1e3,
        "ms/s": 1e6,
        "gs/s": 1e9,
        "sa/s": 1.0,
        "ksa/s": 1e3,
        "msa/s": 1e6,
        "gsa/s": 1e9,
    }
    return value * factors.get(unit_l, 1.0)


def parse_sampling_info(header_text: str) -> tuple[str, str, str, str]:
    dt_patterns = [
        rf"(?P<label>t\s*inc|tinc|t_inc|time\s*inc(?:rement)?|sample\s*interval|sampling\s*interval|dt|delta\s*t)\s*[:=]?\s*(?P<value>{FLOAT_RE})\s*(?P<unit>ns|us|µs|μs|ms|s|sec|secs|second|seconds)?",
    ]
    for pattern in dt_patterns:
        match = re.search(pattern, header_text, flags=re.I)
        if match:
            raw = match.group(0).strip()
            dt = convert_dt_to_seconds(float(match.group("value")), match.group("unit"))
            if dt > 0:
                fs = 1.0 / dt
                return "parsed_from_dt", f"{fs:.12g}", f"{dt:.12g}", raw

    fs_patterns = [
        rf"(?P<label>sample\s*rate|sampling\s*rate|samplerate|sample\s*freq(?:uency)?|sampling\s*freq(?:uency)?|fs)\s*[:=]?\s*(?P<value>{FLOAT_RE})\s*(?P<unit>hz|khz|mhz|ghz|s/s|ks/s|ms/s|gs/s|sa/s|ksa/s|msa/s|gsa/s|samples/s|sample/s)?",
        rf"(?P<value>{FLOAT_RE})\s*(?P<unit>hz|khz|mhz|ghz|ks/s|ms/s|gs/s|ksa/s|msa/s|gsa/s)\s*(?P<label>sample\s*rate|sampling\s*rate|samplerate|fs)?",
    ]
    for pattern in fs_patterns:
        match = re.search(pattern, header_text, flags=re.I)
        if match:
            raw = match.group(0).strip()
            fs = convert_fs_to_hz(float(match.group("value")), match.group("unit"))
            if fs > 0:
                dt = 1.0 / fs
                return "parsed_from_samplerate", f"{fs:.12g}", f"{dt:.12g}", raw

    return "failed", "NaN", "NaN", ""


def clean_preview_line(line: str, max_chars: int = 300) -> tuple[str, bool, bool]:
    contains_nul = "\x00" in line
    cleaned = line.replace("\x00", "\\0").strip()
    truncated = len(cleaned) > max_chars
    if truncated:
        cleaned = cleaned[:max_chars] + "...[truncated]"
    return cleaned, contains_nul, truncated


def count_lines_binary(path: Path) -> int:
    size = path.stat().st_size
    if size == 0:
        return 0

    count = 0
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            count += chunk.count(b"\n")
        handle.seek(-1, os.SEEK_END)
        if handle.read(1) != b"\n":
            count += 1
    return count


def infer_num_samples_from_fixed_row_bytes(
    path: Path,
    raw_probe_lines: list[bytes],
    data_start_line: int,
) -> int | None:
    if data_start_line >= len(raw_probe_lines):
        return None
    data_offset = sum(len(line) for line in raw_probe_lines[:data_start_line])
    first_data_row_len = len(raw_probe_lines[data_start_line])
    if first_data_row_len <= 0:
        return None

    remaining_bytes = path.stat().st_size - data_offset
    if remaining_bytes < 0:
        return None
    if remaining_bytes % first_data_row_len != 0:
        return None
    return remaining_bytes // first_data_row_len


def parse_csv_header_and_counts(path: Path, config: dict[str, Any]) -> dict[str, Any]:
    csv_cfg = config["csv"]
    max_header = int(csv_cfg.get("max_header_lines_to_inspect", 10))
    max_probe = int(csv_cfg.get("max_data_start_probe_lines", max(200, max_header)))
    raw_probe_lines, probe_lines = read_probe_line_bytes(path, max_probe)
    data_start_line, num_columns = find_data_start(probe_lines)

    if data_start_line is None:
        header_lines = probe_lines[:max_header]
    else:
        header_lines = probe_lines[: min(data_start_line, max_header)]

    warnings: list[str] = []
    header_preview_parts: list[str] = []
    for line in header_lines[:3]:
        cleaned, contains_nul, truncated = clean_preview_line(line)
        if contains_nul:
            warnings.append("header_contains_nul")
        if truncated:
            warnings.append("header_preview_truncated")
        if cleaned:
            header_preview_parts.append(cleaned)
    csv_header_preview = " | ".join(header_preview_parts)
    header_text = "\n".join(header_lines or probe_lines[:max_header])
    fs_parse_status, fs, dt, header_time_info_raw = parse_sampling_info(header_text)

    if fs_parse_status == "failed":
        fallback_fs = csv_cfg.get("fallback_sample_rate")
        if fallback_fs:
            fs = str(fallback_fs)
            dt = f"{1.0 / float(fallback_fs):.12g}"
            fs_parse_status = "fallback"
            warnings.append("fs_parse_fallback_used")
        else:
            warnings.append("fs_parse_failed")

    if data_start_line is None:
        warnings.append("data_start_not_found")
        return {
            "csv_header_preview": csv_header_preview,
            "header_time_info_raw": header_time_info_raw,
            "fs_parse_status": fs_parse_status,
            "fs": fs,
            "dt": dt,
            "data_start_line": "NaN",
            "num_columns": "NaN",
            "num_samples": "NaN",
            "duration_sec": "NaN",
            "ch1_column_index": csv_cfg["ch1_index"],
            "ch2_column_index": csv_cfg["ch2_index"],
            "csv_warning": ";".join(warnings),
            "csv_failed": True,
        }

    inferred_samples = infer_num_samples_from_fixed_row_bytes(path, raw_probe_lines, data_start_line)
    if inferred_samples is None:
        total_lines = count_lines_binary(path)
        num_samples = max(0, total_lines - data_start_line)
    else:
        num_samples = inferred_samples
    duration_sec = "NaN"
    if not is_missing(fs):
        duration_sec = f"{num_samples / float(fs):.12g}"

    if num_columns < 2:
        warnings.append("numeric_columns_less_than_2")
    if num_samples <= 0:
        warnings.append("no_numeric_samples")
    min_duration_sec = csv_cfg.get("min_duration_sec")
    if min_duration_sec and not is_missing(duration_sec) and float(duration_sec) < float(min_duration_sec):
        warnings.append("duration_too_short")

    return {
        "csv_header_preview": csv_header_preview,
        "header_time_info_raw": header_time_info_raw,
        "fs_parse_status": fs_parse_status,
        "fs": fs,
        "dt": dt,
        "data_start_line": data_start_line,
        "num_columns": num_columns,
        "num_samples": num_samples,
        "duration_sec": duration_sec,
        "ch1_column_index": csv_cfg["ch1_index"],
        "ch2_column_index": csv_cfg["ch2_index"],
        "csv_warning": ";".join(warnings),
        "csv_failed": num_columns < 2 or num_samples <= 0,
    }
