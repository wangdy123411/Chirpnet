from __future__ import annotations

import traceback
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .csv_header_parser import parse_csv_header_and_counts
from .parse_metadata import parse_metadata
from .utils import (
    append_warning,
    assert_can_write,
    ensure_output_dirs,
    is_missing,
    join_warnings,
    make_scene_id,
    output_paths,
    safe_id_part,
    write_csv_rows,
    format_take_id,
)


MANIFEST_FIELDS = [
    "case_id",
    "scene_id",
    "data_type",
    "raw_csv_path",
    "relative_path",
    "file_name",
    "parent_folder",
    "concrete_group",
    "carrier_khz_from_name",
    "carrier_nominal_hz",
    "level_db",
    "position_raw",
    "speaker_id",
    "take_id",
    "csv_header_preview",
    "header_time_info_raw",
    "fs_parse_status",
    "fs",
    "dt",
    "data_start_line",
    "num_columns",
    "num_samples",
    "duration_sec",
    "ch1_column_index",
    "ch2_column_index",
    "parse_status",
    "status",
    "warning",
]

SCAN_LOG_FIELDS = [
    "raw_csv_path",
    "status",
    "data_type",
    "case_id",
    "scene_id",
    "warning",
]

FAILED_SCAN_FIELDS = [
    "raw_csv_path",
    "stage",
    "error_message",
    "traceback_short",
]


@dataclass
class ScanSummary:
    total: int
    type_counts: Counter[str]
    ok_count: int
    failed_count: int
    manifest_path: Path
    report_ready: bool = False

    def to_console_text(self) -> str:
        return "\n".join(
            [
                f"Scanned CSV files: {self.total}",
                f"voice: {self.type_counts.get('voice', 0)}",
                f"chirp: {self.type_counts.get('chirp', 0)}",
                f"silence: {self.type_counts.get('silence', 0)}",
                f"unknown: {self.type_counts.get('unknown', 0)}",
                f"parse ok/warning: {self.ok_count}",
                f"parse failed: {self.failed_count}",
                f"manifest: {self.manifest_path}",
            ]
        )


def discover_csv_files(config: dict[str, Any]) -> list[Path]:
    data_root = Path(config["data_root"])
    exclude_dirs = {str(item).lower() for item in config.get("exclude_dirs", [])}
    files: list[Path] = []
    for path in data_root.rglob("*.csv"):
        relative_parts = {part.lower() for part in path.relative_to(data_root).parts[:-1]}
        if relative_parts & exclude_dirs:
            continue
        files.append(path)
    return sorted(files, key=lambda p: str(p).lower())


def build_initial_row(csv_path: Path, data_root: Path, config: dict[str, Any]) -> dict[str, Any]:
    metadata = parse_metadata(csv_path, data_root, config)
    csv_info = parse_csv_header_and_counts(csv_path, config)

    warnings = []
    for key in ("metadata_warning", "csv_warning"):
        if metadata.get(key):
            warnings.extend(str(metadata[key]).split(";"))
        if csv_info.get(key):
            warnings.extend(str(csv_info[key]).split(";"))

    failed = bool(csv_info.get("csv_failed"))
    row = {
        **metadata,
        **csv_info,
        "case_id": "unknown",
        "scene_id": "unknown",
        "parse_status": "failed" if failed else ("warning" if warnings else "success"),
        "status": "failed" if failed else ("warning" if warnings else "ok"),
        "warning": join_warnings(warnings),
    }
    row.pop("metadata_warning", None)
    row.pop("csv_warning", None)
    row.pop("csv_failed", None)
    row.pop("parse_hint", None)
    return row


def infer_missing_levels(rows: list[dict[str, Any]], config: dict[str, Any]) -> None:
    if not config.get("scene", {}).get("infer_missing_level_from_voice_scene", True):
        return

    levels_by_key: dict[tuple[str, str, str], set[str]] = defaultdict(set)
    for row in rows:
        if row.get("data_type") != "voice":
            continue
        if is_missing(row.get("level_db")):
            continue
        key = (
            str(row.get("concrete_group", "unknown")),
            str(row.get("carrier_khz_from_name", "NaN")),
            str(row.get("position_raw", "unknown")),
        )
        levels_by_key[key].add(str(row["level_db"]))

    for row in rows:
        if not is_missing(row.get("level_db")):
            continue
        key = (
            str(row.get("concrete_group", "unknown")),
            str(row.get("carrier_khz_from_name", "NaN")),
            str(row.get("position_raw", "unknown")),
        )
        levels = sorted(levels_by_key.get(key, set()))
        if len(levels) == 1:
            row["level_db"] = levels[0]
            append_warning(row, "level_db_inferred_from_voice_scene")


def assign_scene_and_case_ids(rows: list[dict[str, Any]]) -> None:
    for row in rows:
        row["scene_id"] = make_scene_id(row)

    per_scene_type_counter: Counter[tuple[str, str]] = Counter()
    used_case_ids: set[str] = set()
    duplicate_counter: Counter[str] = Counter()

    for row in rows:
        data_type = str(row.get("data_type", "unknown"))
        scene_id = str(row.get("scene_id", "unknown"))
        if data_type == "voice":
            speaker = safe_id_part(row.get("speaker_id"))
            take = format_take_id(row.get("take_id"))
            base_case_id = f"{scene_id}_{speaker}_{take}"
        else:
            key = (scene_id, data_type)
            per_scene_type_counter[key] += 1
            base_case_id = f"{scene_id}_{safe_id_part(data_type)}_{per_scene_type_counter[key]:03d}"

        case_id = base_case_id
        if case_id in used_case_ids:
            duplicate_counter[base_case_id] += 1
            case_id = f"{base_case_id}_dup{duplicate_counter[base_case_id]:03d}"
            append_warning(row, "case_id_duplicate")
        used_case_ids.add(case_id)
        row["case_id"] = case_id


def scan_dataset(config: dict[str, Any], overwrite: bool = False) -> ScanSummary:
    paths = output_paths(config)
    ensure_output_dirs(config)
    for key in (
        "manifest_all",
        "manifest_voice",
        "manifest_chirp",
        "manifest_silence",
        "manifest_unknown",
        "scan_log",
        "failed_scan",
    ):
        assert_can_write(paths[key], overwrite)

    data_root = Path(config["data_root"])
    csv_files = discover_csv_files(config)
    rows: list[dict[str, Any]] = []
    failed_scan_rows: list[dict[str, str]] = []

    for csv_path in csv_files:
        try:
            row = build_initial_row(csv_path, data_root, config)
            rows.append(row)
            if row["status"] == "failed":
                failed_scan_rows.append(
                    {
                        "raw_csv_path": str(csv_path),
                        "stage": "csv_parse",
                        "error_message": row.get("warning", "parse_failed"),
                        "traceback_short": "",
                    }
                )
        except Exception as exc:  # noqa: BLE001 - per-file failures must not stop the scan.
            failed_scan_rows.append(
                {
                    "raw_csv_path": str(csv_path),
                    "stage": "scan_one_file",
                    "error_message": str(exc),
                    "traceback_short": traceback.format_exc(limit=3).replace("\n", " | "),
                }
            )
            rows.append(
                {
                    "case_id": "unknown",
                    "scene_id": "unknown",
                    "data_type": "unknown",
                    "raw_csv_path": str(csv_path),
                    "relative_path": str(csv_path.relative_to(data_root)),
                    "file_name": csv_path.name,
                    "parent_folder": csv_path.parent.name,
                    "concrete_group": csv_path.relative_to(data_root).parts[0],
                    "carrier_khz_from_name": "NaN",
                    "carrier_nominal_hz": "NaN",
                    "level_db": "NaN",
                    "position_raw": "unknown",
                    "speaker_id": "unknown",
                    "take_id": "unknown",
                    "csv_header_preview": "",
                    "header_time_info_raw": "",
                    "fs_parse_status": "unknown",
                    "fs": "NaN",
                    "dt": "NaN",
                    "data_start_line": "NaN",
                    "num_columns": "NaN",
                    "num_samples": "NaN",
                    "duration_sec": "NaN",
                    "ch1_column_index": config["csv"]["ch1_index"],
                    "ch2_column_index": config["csv"]["ch2_index"],
                    "parse_status": "failed",
                    "status": "failed",
                    "warning": "scan_exception",
                }
            )

    infer_missing_levels(rows, config)
    assign_scene_and_case_ids(rows)

    write_csv_rows(paths["manifest_all"], rows, MANIFEST_FIELDS)
    for data_type in ("voice", "chirp", "silence", "unknown"):
        write_csv_rows(
            paths[f"manifest_{data_type}"],
            [row for row in rows if row.get("data_type") == data_type],
            MANIFEST_FIELDS,
        )

    scan_log_rows = [
        {
            "raw_csv_path": row.get("raw_csv_path"),
            "status": row.get("status"),
            "data_type": row.get("data_type"),
            "case_id": row.get("case_id"),
            "scene_id": row.get("scene_id"),
            "warning": row.get("warning"),
        }
        for row in rows
    ]
    write_csv_rows(paths["scan_log"], scan_log_rows, SCAN_LOG_FIELDS)
    write_csv_rows(paths["failed_scan"], failed_scan_rows, FAILED_SCAN_FIELDS)

    type_counts: Counter[str] = Counter(str(row.get("data_type", "unknown")) for row in rows)
    failed_count = sum(1 for row in rows if row.get("status") == "failed")
    return ScanSummary(
        total=len(rows),
        type_counts=type_counts,
        ok_count=len(rows) - failed_count,
        failed_count=failed_count,
        manifest_path=paths["manifest_all"],
    )
