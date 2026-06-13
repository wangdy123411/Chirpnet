from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

from .utils import (
    assert_can_write,
    format_duration,
    format_numeric,
    is_missing,
    markdown_table,
    now_local_iso,
    output_paths,
    read_csv_rows,
    to_float,
)


def type_count(rows: Iterable[dict[str, Any]], data_type: str) -> int:
    return sum(1 for row in rows if row.get("data_type") == data_type)


def row_duration(row: dict[str, Any]) -> float:
    return to_float(row.get("duration_sec")) or 0.0


def sorted_numeric_strings(values: Iterable[Any]) -> list[str]:
    present = [str(value) for value in values if not is_missing(value)]
    return sorted(set(present), key=lambda item: (to_float(item) is None, to_float(item) or 0.0, item))


def count_by_type(rows: list[dict[str, Any]]) -> Counter[str]:
    return Counter(str(row.get("data_type", "unknown")) for row in rows)


def aggregate_group(rows: list[dict[str, Any]]) -> str:
    groups: dict[str, Counter[str]] = defaultdict(Counter)
    for row in rows:
        groups[str(row.get("concrete_group", "unknown"))][str(row.get("data_type", "unknown"))] += 1

    table_rows = []
    for group in sorted(groups):
        counts = groups[group]
        total = sum(counts.values())
        table_rows.append(
            [
                group,
                counts.get("voice", 0),
                counts.get("chirp", 0),
                counts.get("silence", 0),
                counts.get("unknown", 0),
                total,
            ]
        )
    return markdown_table(
        ["concrete_group", "voice_count", "chirp_count", "silence_count", "unknown_count", "total_count"],
        table_rows,
    )


def aggregate_scene(rows: list[dict[str, Any]]) -> tuple[str, dict[str, dict[str, Any]]]:
    scenes: dict[str, dict[str, Any]] = {}
    for row in rows:
        scene_id = str(row.get("scene_id", "unknown"))
        scene = scenes.setdefault(
            scene_id,
            {
                "concrete_group": row.get("concrete_group", "unknown"),
                "carrier_khz": row.get("carrier_khz_from_name", "NaN"),
                "level_db": row.get("level_db", "NaN"),
                "position_raw": row.get("position_raw", "unknown"),
                "counts": Counter(),
                "duration": 0.0,
                "fs_unknown": False,
            },
        )
        scene["counts"][str(row.get("data_type", "unknown"))] += 1
        scene["duration"] += row_duration(row)
        if row.get("fs_parse_status") not in {"parsed_from_dt", "parsed_from_samplerate", "fallback"}:
            scene["fs_unknown"] = True

    table_rows = []
    for scene_id in sorted(scenes):
        scene = scenes[scene_id]
        counts = scene["counts"]
        table_rows.append(
            [
                scene_id,
                scene["concrete_group"],
                scene["carrier_khz"],
                scene["level_db"],
                scene["position_raw"],
                counts.get("voice", 0),
                counts.get("chirp", 0),
                counts.get("silence", 0),
                format_duration(scene["duration"]),
            ]
        )
    return (
        markdown_table(
            [
                "scene_id",
                "concrete_group",
                "carrier_khz",
                "level_db",
                "position_raw",
                "voice_count",
                "chirp_count",
                "silence_count",
                "total_duration_sec",
            ],
            table_rows,
        ),
        scenes,
    )


def aggregate_speaker(rows: list[dict[str, Any]]) -> str:
    speakers = ["m1", "m2", "w1", "w2", "man1", "man2", "woman1", "woman2", "unknown"]
    stats = {speaker: {"count": 0, "duration": 0.0} for speaker in speakers}
    for row in rows:
        if row.get("data_type") != "voice":
            continue
        speaker = str(row.get("speaker_id", "unknown"))
        if speaker not in stats:
            speaker = "unknown"
        stats[speaker]["count"] += 1
        stats[speaker]["duration"] += row_duration(row)

    return markdown_table(
        ["speaker_id", "voice_count", "total_duration_sec"],
        [[speaker, stats[speaker]["count"], format_duration(stats[speaker]["duration"])] for speaker in speakers],
    )


def aggregate_carrier(rows: list[dict[str, Any]]) -> str:
    stats: dict[str, dict[str, Any]] = defaultdict(lambda: {"counts": Counter(), "scenes": set()})
    for row in rows:
        carrier = str(row.get("carrier_khz_from_name", "NaN"))
        stats[carrier]["counts"][str(row.get("data_type", "unknown"))] += 1
        stats[carrier]["scenes"].add(str(row.get("scene_id", "unknown")))

    table_rows = []
    for carrier in sorted(stats, key=lambda item: (to_float(item) is None, to_float(item) or 0.0, item)):
        counts = stats[carrier]["counts"]
        table_rows.append(
            [
                carrier,
                counts.get("voice", 0),
                counts.get("chirp", 0),
                counts.get("silence", 0),
                len(stats[carrier]["scenes"]),
            ]
        )
    return markdown_table(
        ["carrier_khz", "voice_count", "chirp_count", "silence_count", "scene_count"],
        table_rows,
    )


def aggregate_position(rows: list[dict[str, Any]]) -> str:
    stats: dict[str, dict[str, Any]] = defaultdict(lambda: {"counts": Counter(), "scenes": set()})
    for row in rows:
        position = str(row.get("position_raw", "unknown"))
        stats[position]["counts"][str(row.get("data_type", "unknown"))] += 1
        stats[position]["scenes"].add(str(row.get("scene_id", "unknown")))

    table_rows = []
    for position in sorted(stats):
        counts = stats[position]["counts"]
        table_rows.append(
            [
                position,
                counts.get("voice", 0),
                counts.get("chirp", 0),
                counts.get("silence", 0),
                len(stats[position]["scenes"]),
            ]
        )
    return markdown_table(
        ["position_raw", "voice_count", "chirp_count", "silence_count", "scene_count"],
        table_rows,
    )


def scene_integrity_table(scenes: dict[str, dict[str, Any]], config: dict[str, Any]) -> str:
    threshold = int(config["report"].get("too_few_voice_threshold", 10))
    rows = []
    for scene_id in sorted(scenes):
        scene = scenes[scene_id]
        counts = scene["counts"]
        voice_count = counts.get("voice", 0)
        chirp_count = counts.get("chirp", 0)
        silence_count = counts.get("silence", 0)
        warnings = []
        if voice_count <= 0:
            warnings.append("no_voice")
        if chirp_count <= 0:
            warnings.append("no_chirp")
        if silence_count <= 0:
            warnings.append("no_silence")
        if voice_count < threshold:
            warnings.append("too_few_voice")
        if scene["fs_unknown"]:
            warnings.append("unknown_fs")
        rows.append(
            [
                scene_id,
                voice_count,
                chirp_count,
                silence_count,
                str(voice_count > 0).lower(),
                str(chirp_count > 0).lower(),
                str(silence_count > 0).lower(),
                ";".join(warnings),
            ]
        )
    return markdown_table(
        [
            "scene_id",
            "voice_count",
            "chirp_count",
            "silence_count",
            "has_voice",
            "has_chirp",
            "has_silence",
            "warning",
        ],
        rows,
    )


def anomaly_table(rows: list[dict[str, Any]], max_examples: int) -> str:
    anomaly_rows = []
    for row in rows:
        warning = str(row.get("warning", ""))
        is_anomaly = bool(warning)
        is_anomaly = is_anomaly or row.get("status") == "failed"
        is_anomaly = is_anomaly or row.get("data_type") == "unknown"
        is_anomaly = is_anomaly or row.get("fs_parse_status") in {"failed", "unknown"}
        if is_anomaly:
            anomaly_rows.append(
                [
                    row.get("raw_csv_path", ""),
                    row.get("data_type", "unknown"),
                    row.get("parse_status", "unknown"),
                    warning,
                ]
            )
        if len(anomaly_rows) >= max_examples:
            break
    return markdown_table(["raw_csv_path", "data_type", "parse_status", "warning"], anomaly_rows)


def generate_training_judgement(rows: list[dict[str, Any]], scenes: dict[str, dict[str, Any]], config: dict[str, Any]) -> str:
    voice_count = type_count(rows, "voice")
    scene_count = len(scenes)
    scenes_with_chirp = sum(1 for scene in scenes.values() if scene["counts"].get("chirp", 0) > 0)
    ratio = scenes_with_chirp / scene_count if scene_count else 0.0
    needed_ratio = float(config["report"].get("most_scenes_have_chirp_ratio", 0.6))

    if voice_count >= 500:
        h1_text = f"voice 文件数为 {voice_count}，数量上已达到启动 H1 baseline 训练的初步门槛。"
    else:
        h1_text = f"voice 文件数为 {voice_count}，数量上暂未达到 500 个的 H1 baseline 初步门槛。"

    if scene_count >= 10 and ratio >= needed_ratio:
        film_text = (
            f"scene 数为 {scene_count}，其中 {scenes_with_chirp} 个 scene 有 chirp "
            f"({ratio:.1%})，数量上可启动初版 H1-ChirpNet-FiLM 验证。"
        )
    else:
        film_text = (
            f"scene 数为 {scene_count}，其中 {scenes_with_chirp} 个 scene 有 chirp "
            f"({ratio:.1%})；如果 scene 数较少或 chirp 缺失较多，建议先补采 chirp "
            "或补充重新耦合场景。"
        )
    return h1_text + "\n\n" + film_text + "\n\n以上只是基于数量和 manifest 的初步判断，不代表最终训练结论。"


def generate_report(config: dict[str, Any], overwrite: bool = False) -> Path:
    paths = output_paths(config)
    manifest_path = paths["manifest_all"]
    report_path = paths["report_zh"]
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}. Run python main.py --scan first.")
    assert_can_write(report_path, overwrite)

    rows = read_csv_rows(manifest_path)
    counts = count_by_type(rows)
    parse_failed_count = sum(1 for row in rows if row.get("status") == "failed")
    parse_ok_count = len(rows) - parse_failed_count
    fs_parsed_count = sum(
        1
        for row in rows
        if row.get("fs_parse_status") in {"parsed_from_dt", "parsed_from_samplerate", "fallback"}
    )
    fs_failed_count = len(rows) - fs_parsed_count
    fs_values = sorted_numeric_strings(row.get("fs") for row in rows)
    dt_values = sorted_numeric_strings(row.get("dt") for row in rows)
    group_count = len({row.get("concrete_group", "unknown") for row in rows})

    scene_table, scenes = aggregate_scene(rows)
    scene_count = len(scenes)

    overview_table = markdown_table(
        ["指标", "数值"],
        [
            ["数据根目录", config["data_root"]],
            ["扫描时间", now_local_iso()],
            ["CSV 总数", len(rows)],
            ["voice 数量", counts.get("voice", 0)],
            ["chirp 数量", counts.get("chirp", 0)],
            ["silence 数量", counts.get("silence", 0)],
            ["unknown 数量", counts.get("unknown", 0)],
            ["解析成功数量", parse_ok_count],
            ["解析失败数量", parse_failed_count],
            ["concrete_group 数量", group_count],
            ["scene_id 数量", scene_count],
        ],
    )

    fs_table = markdown_table(
        ["指标", "数值"],
        [
            ["成功解析 fs 的文件数", fs_parsed_count],
            ["未能解析 fs 的文件数", fs_failed_count],
            ["fs 的不同取值列表", ", ".join(format_numeric(value) for value in fs_values) or "无"],
            ["dt 的不同取值列表", ", ".join(format_numeric(value) for value in dt_values) or "无"],
            ["data_start_line 约定", "0-based 行号；样例中首行 header、第二行数据会记录为 1。"],
        ],
    )

    report = f"""# 6-05 新声音数据集统计报告

## 1. 数据集概况

{overview_table}

## 2. CSV 格式确认

本数据集 CSV 表头包含时间/采样信息；数值数据只有两列；第 1 列为 CH1 接收端；第 2 列为 CH2 麦克风端；本轮只扫描和统计，不做解调处理。

{fs_table}

## 3. 按混凝土组统计

{aggregate_group(rows)}

## 4. 按 scene_id 统计

scene_id 不包含 speaker_id 和 take_id；后续 chirp FiLM 网络会按 scene_id 将 voice 与 chirp 对齐。

{scene_table}

## 5. 按说话人统计

{aggregate_speaker(rows)}

## 6. 按载波频率统计

{aggregate_carrier(rows)}

## 7. 按 position_raw 统计

{aggregate_position(rows)}

## 8. 每个 scene 的数据完整性检查

{scene_integrity_table(scenes, config)}

## 9. 解析异常列表

以下列出前 {int(config["report"].get("max_error_examples", 50))} 个异常文件。异常包括文件名解析失败、采样率解析失败、数值列不足 2 列、duration 过短、unknown 类型和 case_id 重复等。

{anomaly_table(rows, int(config["report"].get("max_error_examples", 50)))}

## 10. 是否足够进行后续训练的初步判断

{generate_training_judgement(rows, scenes, config)}
"""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report, encoding="utf-8")
    return report_path
