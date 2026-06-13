from __future__ import annotations

import csv
import math
import re
import string
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.io import wavfile

from src.evaluation.baseline_compare import finite_mean
from src.utils.report_writer import markdown_table, now_text, write_text


ASR_METHODS = ["H1_mag", "Hilbert", "Old_H1_UNet_Baseline", "H1_RestoreNet_v2", "target_mic_ref"]
PUNCT_TABLE = str.maketrans("", "", string.punctuation + "，。！？；：、“”‘’（）【】《》—…·～￥")


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def wav_duration(path: Path) -> float:
    try:
        sample_rate, audio = wavfile.read(path)
        return float(len(audio) / sample_rate)
    except Exception:
        return float("nan")


def normalize_cer_text(text: str) -> str:
    value = unicodedata.normalize("NFKC", text or "").lower()
    value = re.sub(r"<\|.*?\|>", "", value)
    value = value.translate(PUNCT_TABLE)
    value = re.sub(r"\s+", "", value)
    return value


def normalize_wer_tokens(text: str) -> list[str]:
    value = unicodedata.normalize("NFKC", text or "").lower()
    value = re.sub(r"<\|.*?\|>", "", value)
    value = value.translate(PUNCT_TABLE)
    if re.search(r"[\u4e00-\u9fff]", value):
        return [ch for ch in re.sub(r"\s+", "", value) if ch]
    return [tok for tok in re.split(r"\s+", value.strip()) if tok]


def edit_distance(ref: list[str], hyp: list[str]) -> int:
    if not ref:
        return 0 if not hyp else len(hyp)
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, start=1):
        cur = [i]
        for j, h in enumerate(hyp, start=1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (0 if r == h else 1)))
        prev = cur
    return prev[-1]


def cer(reference: str, hypothesis: str) -> float:
    ref = list(normalize_cer_text(reference))
    hyp = list(normalize_cer_text(hypothesis))
    if not ref:
        return float("nan")
    return float(edit_distance(ref, hyp) / len(ref))


def wer(reference: str, hypothesis: str) -> float:
    ref = normalize_wer_tokens(reference)
    hyp = normalize_wer_tokens(hypothesis)
    if not ref:
        return float("nan")
    return float(edit_distance(ref, hyp) / len(ref))


class WhisperASR:
    def __init__(self, model_name: str, language: str, device: str | None = None) -> None:
        if model_name in {"local_whisper_or_existing_asr", "", "none", None}:
            model_name = "tiny"
        self.model_name = str(model_name)
        self.language = language
        self.device = device or "cuda"
        import whisper

        self.model = whisper.load_model(self.model_name, device=self.device)

    def transcribe(self, wav_path: Path) -> tuple[str, str]:
        try:
            result = self.model.transcribe(
                str(wav_path),
                language=self.language if self.language else None,
                fp16=self.device == "cuda",
                verbose=False,
            )
            text = str(result.get("text", "")).strip()
            if not text:
                return "", "empty"
            if len(normalize_cer_text(text)) <= 1:
                return text, "too_short"
            return text, "ok"
        except Exception as exc:
            return f"ASR_FAILED: {exc}", "failed"


def load_asr(cfg: dict[str, Any]):
    asr_cfg = cfg.get("asr_eval", {})
    model_name = str(asr_cfg.get("asr_model", "tiny"))
    language = str(asr_cfg.get("language", "zh"))
    device_value = asr_cfg.get("device")
    device = str(device_value) if device_value else str(cfg.get("train", {}).get("device", "cuda"))
    try:
        return WhisperASR(model_name, language, device=device), "openai-whisper:" + (model_name or "tiny")
    except Exception as exc:
        return None, f"asr_unavailable:{exc}"


def aggregate_asr(rows: list[dict[str, Any]], methods: list[str] | None = None) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get("method", "unknown"))].append(row)
    out = []
    for method in methods or ASR_METHODS:
        group = grouped.get(method, [])
        if not group:
            continue
        valid = [
            row
            for row in group
            if row.get("asr_status") == "ok"
            and row.get("reference_asr_status") == "ok"
            and math.isfinite(float(row.get("cer", float("nan"))))
        ]
        wers = [float(row["wer"]) for row in valid if math.isfinite(float(row.get("wer", float("nan"))))]
        cers = [float(row["cer"]) for row in valid if math.isfinite(float(row.get("cer", float("nan"))))]
        out.append(
            {
                "method": method,
                "count": len(group),
                "valid_count": len(valid),
                "empty_reference_count": sum(1 for row in group if row.get("reference_asr_status") in {"empty", "too_short"}),
                "empty_hypothesis_count": sum(1 for row in group if row.get("asr_status") in {"empty", "too_short"}),
                "mean_wer": float(np.mean(wers)) if wers else float("nan"),
                "median_wer": float(np.median(wers)) if wers else float("nan"),
                "std_wer": float(np.std(wers)) if wers else float("nan"),
                "mean_cer": float(np.mean(cers)) if cers else float("nan"),
                "median_cer": float(np.median(cers)) if cers else float("nan"),
                "std_cer": float(np.std(cers)) if cers else float("nan"),
            }
        )
    lookup = {row["method"]: row for row in out}
    old = lookup.get("Old_H1_UNet_Baseline", {})
    v2 = lookup.get("H1_RestoreNet_v2", {})
    if old and v2:
        for row in out:
            row["old_unet_mean_wer"] = old.get("mean_wer")
            row["v2_mean_wer"] = v2.get("mean_wer")
            row["v2_minus_old_wer"] = float(v2.get("mean_wer", float("nan"))) - float(old.get("mean_wer", float("nan")))
            row["old_unet_mean_cer"] = old.get("mean_cer")
            row["v2_mean_cer"] = v2.get("mean_cer")
            row["v2_minus_old_cer"] = float(v2.get("mean_cer", float("nan"))) - float(old.get("mean_cer", float("nan")))
    return out


def prediction_wav(experiment_dir: Path, sample_id: str, method: str) -> Path:
    return experiment_dir / "predictions" / "wav" / method / f"{sample_id}_{method}.wav"


def build_reference_rows(
    experiment_dir: Path,
    sample_rows: list[dict[str, str]],
    cfg: dict[str, Any],
    force: bool,
) -> list[dict[str, Any]]:
    ref_path = experiment_dir / "metrics" / "asr_reference_text_test.csv"
    if ref_path.exists() and not force:
        return read_csv_rows(ref_path)

    asr, asr_model_name = load_asr(cfg)
    language = str(cfg.get("asr_eval", {}).get("language", "zh"))
    rows: list[dict[str, Any]] = []
    for row in sample_rows:
        sample_id = row["sample_id"]
        wav_path = prediction_wav(experiment_dir, sample_id, "target_mic_ref")
        duration = wav_duration(wav_path)
        if not wav_path.exists():
            text, status = "", "failed"
        elif not math.isfinite(duration) or duration < 0.2:
            text, status = "", "too_short"
        elif asr is None:
            text, status = "", "failed"
        else:
            text, status = asr.transcribe(wav_path)
        rows.append(
            {
                "sample_id": sample_id,
                "scene_id": row.get("scene_id", ""),
                "speaker_id": row.get("speaker_id", ""),
                "target_wav_path": str(wav_path),
                "reference_text": text if status != "failed" else "",
                "reference_asr_model": asr_model_name,
                "language": language,
                "duration_s": duration,
                "asr_status": status,
            }
        )
    write_csv(
        ref_path,
        rows,
        [
            "sample_id",
            "scene_id",
            "speaker_id",
            "target_wav_path",
            "reference_text",
            "reference_asr_model",
            "language",
            "duration_s",
            "asr_status",
        ],
    )
    return rows


def run_asr_consistency(
    experiment_dir: str | Path,
    sample_rows: list[dict[str, str]],
    cfg: dict[str, Any],
    *,
    methods: list[str] | None = None,
    force_retranscribe_reference: bool = False,
) -> dict[str, Path]:
    experiment = Path(experiment_dir)
    metrics_dir = experiment / "metrics"
    reports_dir = experiment / "reports"
    visuals_dir = experiment / "visuals" / "summary"
    asr_cfg = cfg.get("asr_eval", {})
    methods = methods or list(asr_cfg.get("methods") or ASR_METHODS)
    force_reference = force_retranscribe_reference or bool(asr_cfg.get("force_retranscribe_reference", False))
    reference_rows = build_reference_rows(experiment, sample_rows, cfg, force_reference)
    reference_by_sample = {row["sample_id"]: row for row in reference_rows}
    asr, asr_model_name = load_asr(cfg)

    sample_level: list[dict[str, Any]] = []
    for row in sample_rows:
        sample_id = row["sample_id"]
        ref = reference_by_sample.get(sample_id, {})
        reference_text = str(ref.get("reference_text", ""))
        reference_status = str(ref.get("asr_status", "failed"))
        for method in methods:
            wav_path = prediction_wav(experiment, sample_id, method)
            if method == "target_mic_ref":
                asr_text = reference_text
                status = reference_status
            elif not wav_path.exists():
                asr_text = ""
                status = "failed"
            elif asr is None:
                asr_text = ""
                status = "failed"
            else:
                asr_text, status = asr.transcribe(wav_path)
            sample_level.append(
                {
                    "sample_id": sample_id,
                    "scene_id": row.get("scene_id", ""),
                    "speaker_id": row.get("speaker_id", ""),
                    "method": method,
                    "wav_path": str(wav_path),
                    "reference_text": reference_text,
                    "asr_text": asr_text if status != "failed" else "",
                    "wer": 0.0 if method == "target_mic_ref" and reference_status == "ok" else wer(reference_text, asr_text),
                    "cer": 0.0 if method == "target_mic_ref" and reference_status == "ok" else cer(reference_text, asr_text),
                    "asr_status": status,
                    "reference_asr_status": reference_status,
                    "is_mic_ref_reference": True,
                }
            )

    sample_fields = [
        "sample_id",
        "scene_id",
        "speaker_id",
        "method",
        "wav_path",
        "reference_text",
        "asr_text",
        "wer",
        "cer",
        "asr_status",
        "reference_asr_status",
        "is_mic_ref_reference",
    ]
    sample_path = metrics_dir / "asr_wer_cer_test.csv"
    write_csv(sample_path, sample_level, sample_fields)
    summary_rows = aggregate_asr(sample_level, methods)
    summary_path = metrics_dir / "asr_summary.csv"
    summary_fields = [
        "method",
        "count",
        "valid_count",
        "empty_reference_count",
        "empty_hypothesis_count",
        "mean_wer",
        "median_wer",
        "std_wer",
        "mean_cer",
        "median_cer",
        "std_cer",
        "old_unet_mean_wer",
        "v2_mean_wer",
        "v2_minus_old_wer",
        "old_unet_mean_cer",
        "v2_mean_cer",
        "v2_minus_old_cer",
    ]
    write_csv(summary_path, summary_rows, summary_fields)
    ref_report_path = reports_dir / "mic_ref_asr_reference_texts_zh.md"
    asr_report_path = reports_dir / "asr_eval_report_zh.md"
    write_reference_report(ref_report_path, reference_rows)
    write_asr_report(asr_report_path, summary_rows, sample_level, asr_model_name, cfg)
    make_asr_visuals(visuals_dir, summary_rows, sample_level)
    return {
        "reference_csv": metrics_dir / "asr_reference_text_test.csv",
        "sample_csv": sample_path,
        "summary_csv": summary_path,
        "reference_report": ref_report_path,
        "asr_report": asr_report_path,
    }


def fmt(value: Any, digits: int = 4) -> str:
    try:
        number = float(value)
    except Exception:
        return "NaN"
    if not math.isfinite(number):
        return "NaN"
    return f"{number:.{digits}f}"


def write_reference_report(path: Path, rows: list[dict[str, Any]]) -> None:
    table_rows = [
        [
            row.get("scene_id", ""),
            row.get("speaker_id", ""),
            row.get("sample_id", ""),
            row.get("reference_text", ""),
            row.get("target_wav_path", ""),
            row.get("asr_status", ""),
        ]
        for row in rows
    ]
    report = f"""# 麦克风参考 ASR 文本清单

报告时间：{now_text()}

reference_text 由 target_mic_ref 麦克风参考语音经 ASR 自动生成，用作后续恢复音频的文本一致性参考，不等价于人工真实转写文本。

{markdown_table(["scene_id", "speaker_id", "sample_id", "reference_text", "target_wav_path", "asr_status"], table_rows)}
"""
    write_text(path, report)


def write_asr_report(path: Path, summary_rows: list[dict[str, Any]], sample_rows: list[dict[str, Any]], asr_model: str, cfg: dict[str, Any]) -> None:
    summary_table = markdown_table(
        ["method", "count", "valid", "mean_wer", "median_wer", "mean_cer", "median_cer", "empty_ref", "empty_hyp"],
        [
            [
                row["method"],
                row["count"],
                row["valid_count"],
                fmt(row.get("mean_wer")),
                fmt(row.get("median_wer")),
                fmt(row.get("mean_cer")),
                fmt(row.get("median_cer")),
                row.get("empty_reference_count", 0),
                row.get("empty_hypothesis_count", 0),
            ]
            for row in summary_rows
        ],
    )
    by_method = {row["method"]: row for row in summary_rows}
    old = by_method.get("Old_H1_UNet_Baseline", {})
    v2 = by_method.get("H1_RestoreNet_v2", {})
    v2_better_wer = float(v2.get("mean_wer", float("nan"))) < float(old.get("mean_wer", float("nan")))
    v2_better_cer = float(v2.get("mean_cer", float("nan"))) < float(old.get("mean_cer", float("nan")))

    paired = paired_asr_delta(sample_rows)
    by_cer = sorted(paired, key=lambda row: float(row.get("v2_minus_old_cer", float("nan"))))
    by_wer = sorted(paired, key=lambda row: float(row.get("v2_minus_old_wer", float("nan"))))
    report = f"""# 麦克风参考 ASR 一致性评估报告

## 1. 说明

| 项目 | 内容 |
| --- | --- |
| 报告时间 | {now_text()} |
| ASR 模型 | {asr_model} |
| 语言设置 | {cfg.get("asr_eval", {}).get("language", "zh")} |
| reference_text 来源 | ASR(target_mic_ref.wav) |
| 是否使用人工真实文本标注 | 否 |
| 是否使用麦克风 ASR 文本作为参考 | 是 |

本实验未使用人工真实文本标注，而是先对 target_mic_ref 麦克风参考语音进行 ASR，得到 reference_text，再计算各方法 ASR 文本与 reference_text 的 WER/CER。因此该指标反映 restored speech 与麦克风参考语音在识别文本层面的接近程度，属于 Mic-ref ASR consistency WER/CER，不等价于严格真实转写 WER/CER。

## 2. 方法汇总

{summary_table}

## 3. V2 相对旧 U-Net 判断

- mean WER 是否低于旧 U-Net：{"是" if v2_better_wer else "否"}
- mean CER 是否低于旧 U-Net：{"是" if v2_better_cer else "否"}
- v2_minus_old_wer：{fmt(v2.get("v2_minus_old_wer"))}
- v2_minus_old_cer：{fmt(v2.get("v2_minus_old_cer"))}

## 4. CER 改善最大样本

{asr_delta_table(by_cer[:10])}

## 5. CER 变差最大样本

{asr_delta_table(by_cer[-10:][::-1])}

## 6. WER 改善最大样本

{asr_delta_table(by_wer[:10])}

## 7. WER 变差最大样本

{asr_delta_table(by_wer[-10:][::-1])}

## 8. ASR 异常样本

{markdown_table(["sample_id", "method", "asr_status", "reference_asr_status"], [[row["sample_id"], row["method"], row["asr_status"], row["reference_asr_status"]] for row in sample_rows if row.get("asr_status") != "ok" or row.get("reference_asr_status") != "ok"][:80])}
"""
    write_text(path, report)


def paired_asr_delta(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        grouped[row["sample_id"]][row["method"]] = row
    out = []
    for sample_id, methods in grouped.items():
        old = methods.get("Old_H1_UNet_Baseline")
        v2 = methods.get("H1_RestoreNet_v2")
        if not old or not v2:
            continue
        out.append(
            {
                "sample_id": sample_id,
                "scene_id": v2.get("scene_id", ""),
                "speaker_id": v2.get("speaker_id", ""),
                "old_unet_mic_ref_asr_wer": old.get("wer"),
                "v2_mic_ref_asr_wer": v2.get("wer"),
                "v2_minus_old_wer": float(v2.get("wer", float("nan"))) - float(old.get("wer", float("nan"))),
                "old_unet_mic_ref_asr_cer": old.get("cer"),
                "v2_mic_ref_asr_cer": v2.get("cer"),
                "v2_minus_old_cer": float(v2.get("cer", float("nan"))) - float(old.get("cer", float("nan"))),
                "reference_text": v2.get("reference_text", ""),
                "old_unet_asr_text": old.get("asr_text", ""),
                "v2_asr_text": v2.get("asr_text", ""),
            }
        )
    return [row for row in out if math.isfinite(float(row.get("v2_minus_old_cer", float("nan"))))]


def asr_delta_table(rows: list[dict[str, Any]]) -> str:
    return markdown_table(
        [
            "sample_id",
            "scene_id",
            "speaker_id",
            "old_wer",
            "v2_wer",
            "v2_minus_old_wer",
            "old_cer",
            "v2_cer",
            "v2_minus_old_cer",
            "reference_text",
            "old_unet_asr_text",
            "v2_asr_text",
        ],
        [
            [
                row["sample_id"],
                row["scene_id"],
                row["speaker_id"],
                fmt(row["old_unet_mic_ref_asr_wer"]),
                fmt(row["v2_mic_ref_asr_wer"]),
                fmt(row["v2_minus_old_wer"]),
                fmt(row["old_unet_mic_ref_asr_cer"]),
                fmt(row["v2_mic_ref_asr_cer"]),
                fmt(row["v2_minus_old_cer"]),
                row.get("reference_text", ""),
                row.get("old_unet_asr_text", ""),
                row.get("v2_asr_text", ""),
            ]
            for row in rows
        ],
    )


def make_asr_visuals(visuals_dir: Path, summary_rows: list[dict[str, Any]], sample_rows: list[dict[str, Any]]) -> None:
    visuals_dir.mkdir(parents=True, exist_ok=True)
    methods = [row["method"] for row in summary_rows]
    mean_wer = [float(row.get("mean_wer", float("nan"))) for row in summary_rows]
    mean_cer = [float(row.get("mean_cer", float("nan"))) for row in summary_rows]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    axes[0].bar(methods, mean_wer, color="#6f8ab7")
    axes[0].set_title("Mic-ref ASR WER")
    axes[0].tick_params(axis="x", rotation=20)
    axes[1].bar(methods, mean_cer, color="#c1735d")
    axes[1].set_title("Mic-ref ASR CER")
    axes[1].tick_params(axis="x", rotation=20)
    fig.savefig(visuals_dir / "asr_wer_cer_comparison.png", dpi=150)
    plt.close(fig)

    paired = paired_asr_delta(sample_rows)
    speakers = sorted({row["speaker_id"] for row in paired})
    if speakers:
        values = [finite_mean([row for row in paired if row["speaker_id"] == speaker], "v2_minus_old_cer") for speaker in speakers]
        fig, ax = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
        ax.bar(speakers, values, color="#89a56f")
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_title("V2 - Old U-Net CER by speaker")
        fig.savefig(visuals_dir / "asr_cer_by_speaker.png", dpi=150)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(10, 4.5), constrained_layout=True)
        ax.bar(range(len(paired)), [row["v2_minus_old_cer"] for row in paired], color="#8a7fb2")
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_title("Sample CER delta: V2 - Old U-Net")
        ax.set_xlabel("test samples")
        fig.savefig(visuals_dir / "asr_cer_delta_v2_vs_old.png", dpi=150)
        plt.close(fig)

    empty_ref = sum(1 for row in sample_rows if row.get("reference_asr_status") in {"empty", "too_short"})
    empty_hyp = sum(1 for row in sample_rows if row.get("asr_status") in {"empty", "too_short"})
    failed = sum(1 for row in sample_rows if row.get("asr_status") == "failed")
    fig, ax = plt.subplots(figsize=(7, 4.5), constrained_layout=True)
    ax.bar(["empty_ref", "empty_hyp", "failed"], [empty_ref, empty_hyp, failed], color=["#6f8ab7", "#c1735d", "#8a7fb2"])
    ax.set_title("ASR empty / failed text statistics")
    fig.savefig(visuals_dir / "asr_empty_text_statistics.png", dpi=150)
    plt.close(fig)
