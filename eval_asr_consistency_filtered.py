from __future__ import annotations

import argparse
import csv
import math
import re
import string
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

from src.utils.report_writer import markdown_table, now_text, write_text


DEFAULT_METHODS = ["H1_mag", "Hilbert", "Old_H1_UNet_Baseline", "H1_RestoreNet_v2"]
PREFERRED_METHODS = [
    "H1_mag",
    "Hilbert",
    "Old_H1_UNet_Baseline",
    "H1_RestoreNet_v2",
    "H1_RestoreNet_v2_original",
    "H1_RestoreNet_v2_stable",
    "H1_RestoreNet_v2_ChirpAdapter",
]
PUNCT_TABLE = str.maketrans("", "", string.punctuation)


@dataclass
class ASRResult:
    text: str
    status: str
    language: str = ""
    avg_logprob: str | float = ""
    no_speech_prob: str | float = ""
    compression_ratio: str | float = ""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Filtered mic-ref ASR consistency WER/CER evaluation.")
    parser.add_argument("--experiment-dir", required=True)
    parser.add_argument("--old-unet-experiment-dir", required=True)
    parser.add_argument("--split", default="test", choices=["test", "val", "train"])
    parser.add_argument("--language", default="en")
    parser.add_argument("--text-mode", default="english", choices=["english", "mixed"])
    parser.add_argument("--asr-model", default="tiny")
    parser.add_argument("--asr-device", default=None)
    parser.add_argument("--reference-from-target-mic", action="store_true")
    parser.add_argument("--valid-reference-filter", action="store_true")
    parser.add_argument("--force-retranscribe-reference", action="store_true")
    parser.add_argument("--force-retranscribe-methods", action="store_true")
    parser.add_argument("--save-review-report", action="store_true")
    parser.add_argument("--methods", default=None)
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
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


def finite_float(value: Any, default: float = float("nan")) -> float:
    try:
        number = float(value)
    except Exception:
        return default
    return number if math.isfinite(number) else default


def fmt(value: Any, digits: int = 4) -> str:
    number = finite_float(value)
    if not math.isfinite(number):
        return "NaN"
    return f"{number:.{digits}f}"


def mean(values: list[float]) -> float:
    finite = [value for value in values if math.isfinite(value)]
    return float(np.mean(finite)) if finite else float("nan")


def median(values: list[float]) -> float:
    finite = [value for value in values if math.isfinite(value)]
    return float(np.median(finite)) if finite else float("nan")


def normalize_asr_text(text: str) -> str:
    value = unicodedata.normalize("NFKC", text or "").lower()
    value = re.sub(r"<\|.*?\|>", " ", value)
    value = value.translate(PUNCT_TABLE)
    value = re.sub(r"[^0-9a-z\u4e00-\u9fff\s]", " ", value)
    value = re.sub(r"\s+", " ", value).strip()
    return value


def char_tokens(norm_text: str) -> list[str]:
    return [ch for ch in norm_text.replace(" ", "")]


def word_tokens(norm_text: str) -> list[str]:
    if not norm_text:
        return []
    tokens: list[str] = []
    for part in norm_text.split():
        cjk = [ch for ch in part if "\u4e00" <= ch <= "\u9fff"]
        latin = re.findall(r"[a-z0-9]+", part)
        tokens.extend(cjk if cjk and not latin else latin or [part])
    return tokens


def edit_counts(ref: list[str], hyp: list[str]) -> tuple[int, int, int, int]:
    rows = len(ref) + 1
    cols = len(hyp) + 1
    dp = [[(0, 0, 0, 0) for _ in range(cols)] for _ in range(rows)]
    for i in range(1, rows):
        prev = dp[i - 1][0]
        dp[i][0] = (prev[0] + 1, prev[1], prev[2] + 1, prev[3])
    for j in range(1, cols):
        prev = dp[0][j - 1]
        dp[0][j] = (prev[0] + 1, prev[1] + 1, prev[2], prev[3])
    for i in range(1, rows):
        for j in range(1, cols):
            if ref[i - 1] == hyp[j - 1]:
                candidates = [dp[i - 1][j - 1]]
            else:
                sub = dp[i - 1][j - 1]
                candidates = [(sub[0] + 1, sub[1], sub[2], sub[3] + 1)]
            delete = dp[i - 1][j]
            insert = dp[i][j - 1]
            candidates.extend(
                [
                    (delete[0] + 1, delete[1], delete[2] + 1, delete[3]),
                    (insert[0] + 1, insert[1] + 1, insert[2], insert[3]),
                ]
            )
            dp[i][j] = min(candidates, key=lambda item: (item[0], item[3], item[2], item[1]))
    return dp[-1][-1]


def metric_for_text(reference_norm: str, hypothesis_norm: str) -> dict[str, Any]:
    ref_chars = char_tokens(reference_norm)
    hyp_chars = char_tokens(hypothesis_norm)
    ref_words = word_tokens(reference_norm)
    hyp_words = word_tokens(hypothesis_norm)
    char_dist, ins_c, del_c, sub_c = edit_counts(ref_chars, hyp_chars)
    word_dist, ins_w, del_w, sub_w = edit_counts(ref_words, hyp_words)
    ref_char_den = max(len(ref_chars), 1)
    ref_word_den = max(len(ref_words), 1)
    hyp_ref_char_ratio = len(hyp_chars) / ref_char_den
    hyp_ref_word_ratio = len(hyp_words) / ref_word_den
    wer = word_dist / ref_word_den
    cer = char_dist / ref_char_den
    return {
        "ref_char_len": len(ref_chars),
        "ref_word_len": len(ref_words),
        "hyp_char_len": len(hyp_chars),
        "hyp_word_len": len(hyp_words),
        "hyp_ref_char_ratio": hyp_ref_char_ratio,
        "hyp_ref_word_ratio": hyp_ref_word_ratio,
        "wer": wer,
        "cer": cer,
        "wer_capped_3": min(wer, 3.0),
        "cer_capped_3": min(cer, 3.0),
        "insertion_count": ins_c,
        "deletion_count": del_c,
        "substitution_count": sub_c,
        "word_insertion_count": ins_w,
        "word_deletion_count": del_w,
        "word_substitution_count": sub_w,
        "is_over_generation": str(hyp_ref_char_ratio > 3.0 or hyp_ref_word_ratio > 3.0).lower(),
    }


def is_valid_reference(reference_text: str, asr_meta: dict[str, Any], text_mode: str) -> tuple[bool, str]:
    norm = normalize_asr_text(reference_text)
    words = word_tokens(norm)
    chars = char_tokens(norm)
    if not norm:
        return False, "empty"
    if text_mode == "english" and len(words) < 3:
        return False, "too_short_english"
    if text_mode != "english" and len(words) < 3 and len(chars) < 6:
        return False, "too_short"
    no_speech = finite_float(asr_meta.get("no_speech_prob"))
    if math.isfinite(no_speech) and no_speech >= 0.6:
        return False, "high_no_speech_prob"
    avg_logprob = finite_float(asr_meta.get("avg_logprob"))
    if math.isfinite(avg_logprob) and avg_logprob <= -1.2:
        return False, "low_logprob"
    compression = finite_float(asr_meta.get("compression_ratio"))
    if math.isfinite(compression) and compression >= 2.8:
        return False, "high_compression_ratio"
    return True, ""


def discover_methods(experiment_dir: Path, methods_arg: str | None = None) -> list[str]:
    if methods_arg:
        return [part.strip() for part in methods_arg.split(",") if part.strip()]
    wav_root = experiment_dir / "predictions" / "wav"
    if not wav_root.exists():
        return list(DEFAULT_METHODS)
    discovered = {path.name for path in wav_root.iterdir() if path.is_dir() and path.name != "target_mic_ref"}
    ordered = [method for method in PREFERRED_METHODS if method in discovered]
    ordered.extend(sorted(discovered - set(ordered)))
    return ordered or list(DEFAULT_METHODS)


def primary_model_method(methods: list[str]) -> str:
    for method in ("H1_RestoreNet_v2_ChirpAdapter", "H1_RestoreNet_v2", "H1_RestoreNet_v2_original"):
        if method in methods:
            return method
    return methods[-1] if methods else "H1_RestoreNet_v2"


def sample_rows_from_metrics(experiment_dir: Path, split: str) -> list[dict[str, str]]:
    rows = read_csv(experiment_dir / "metrics" / f"{split}_metrics.csv")
    seen = set()
    out = []
    for row in rows:
        sample_id = row.get("sample_id", "")
        if not sample_id or sample_id in seen:
            continue
        seen.add(sample_id)
        out.append(
            {
                "sample_id": sample_id,
                "case_id": row.get("case_id", ""),
                "scene_id": row.get("scene_id", ""),
                "speaker_id": row.get("speaker_id", ""),
            }
        )
    return out


def prediction_wav(experiment_dir: Path, sample_id: str, method: str) -> Path:
    return experiment_dir / "predictions" / "wav" / method / f"{sample_id}_{method}.wav"


def old_unet_wav(experiment_dir: Path, old_dir: Path, sample_id: str) -> Path:
    candidates = [
        experiment_dir / "predictions" / "wav" / "Old_H1_UNet_Baseline" / f"{sample_id}_Old_H1_UNet_Baseline.wav",
        old_dir / "predictions" / "wav" / "Old_H1_UNet_Baseline" / f"{sample_id}_Old_H1_UNet_Baseline.wav",
        old_dir / "predictions" / "wav" / "model_restored" / f"{sample_id}_model_restored.wav",
    ]
    for path in candidates:
        if path.exists():
            return path
    return candidates[0]


def method_wav(experiment_dir: Path, old_dir: Path, sample_id: str, method: str) -> Path:
    if method == "Old_H1_UNet_Baseline":
        return old_unet_wav(experiment_dir, old_dir, sample_id)
    return prediction_wav(experiment_dir, sample_id, method)


def read_audio_for_asr(path: Path, sample_rate_out: int = 16000) -> tuple[int, np.ndarray]:
    sample_rate, audio = wavfile.read(path)
    arr = np.asarray(audio)
    if arr.ndim > 1:
        arr = arr.mean(axis=1)
    if np.issubdtype(arr.dtype, np.integer):
        arr = arr.astype(np.float32) / max(float(np.iinfo(arr.dtype).max), 1.0)
    else:
        arr = arr.astype(np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    if sample_rate != sample_rate_out and len(arr):
        frac = Fraction(sample_rate_out, sample_rate).limit_denominator(1000)
        arr = resample_poly(arr, frac.numerator, frac.denominator).astype(np.float32)
    if len(arr):
        arr = arr - float(np.mean(arr))
        peak = float(np.max(np.abs(arr)))
        if peak > 0:
            arr = arr / peak * 0.95
    return sample_rate_out, arr.astype(np.float32)


def prepare_audio_cache(src: Path, cache_path: Path) -> Path:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    sample_rate, audio = read_audio_for_asr(src)
    wavfile.write(cache_path, sample_rate, np.clip(audio, -1.0, 1.0).astype(np.float32))
    return cache_path


class WhisperASR:
    def __init__(self, model_name: str, language: str, device: str | None = None) -> None:
        import whisper

        self.language = "" if language in {"auto", "", "none", None} else language
        self.device = device or "cuda"
        self.model_name = "tiny" if model_name in {"local_whisper_or_existing_asr", "", "none", None} else model_name
        self.decode_params = {
            "temperature": 0,
            "beam_size": 5,
            "condition_on_previous_text": False,
            "no_speech_threshold": 0.6,
            "compression_ratio_threshold": 2.4,
            "logprob_threshold": -1.0,
        }
        self.model = whisper.load_model(self.model_name, device=self.device)

    @property
    def label(self) -> str:
        return f"openai-whisper:{self.model_name}"

    def transcribe(self, wav_path: Path) -> ASRResult:
        try:
            result = self.model.transcribe(
                str(wav_path),
                language=self.language or None,
                fp16=self.device == "cuda",
                verbose=False,
                **self.decode_params,
            )
            text = str(result.get("text", "")).strip()
            segments = result.get("segments") or []
            avg = mean([finite_float(seg.get("avg_logprob")) for seg in segments])
            no_speech = mean([finite_float(seg.get("no_speech_prob")) for seg in segments])
            compression = max([finite_float(seg.get("compression_ratio")) for seg in segments if math.isfinite(finite_float(seg.get("compression_ratio")))], default=float("nan"))
            return ASRResult(
                text=text,
                status="ok" if normalize_asr_text(text) else "empty",
                language=str(result.get("language", self.language or "auto")),
                avg_logprob="" if not math.isfinite(avg) else avg,
                no_speech_prob="" if not math.isfinite(no_speech) else no_speech,
                compression_ratio="" if not math.isfinite(compression) else compression,
            )
        except Exception as exc:
            return ASRResult(f"ASR_FAILED: {exc}", "failed", self.language or "auto")


def load_asr(args: argparse.Namespace) -> tuple[WhisperASR | None, str, dict[str, Any]]:
    try:
        asr = WhisperASR(args.asr_model, args.language, args.asr_device or "cuda")
        return asr, asr.label, asr.decode_params
    except Exception as exc:
        return None, f"asr_unavailable:{exc}", {}


def transcribe_wav(asr: WhisperASR | None, src_wav: Path, cache_wav: Path) -> ASRResult:
    if not src_wav.exists():
        return ASRResult("", "missing_wav")
    try:
        prepared = prepare_audio_cache(src_wav, cache_wav)
    except Exception as exc:
        return ASRResult(f"PREPARE_FAILED: {exc}", "failed")
    if asr is None:
        return ASRResult("", "failed")
    return asr.transcribe(prepared)


def build_reference_rows(
    experiment_dir: Path,
    old_dir: Path,
    sample_rows: list[dict[str, str]],
    args: argparse.Namespace,
    asr: WhisperASR | None,
    asr_model: str,
) -> list[dict[str, Any]]:
    path = experiment_dir / "metrics" / "asr_reference_text_test_filtered.csv"
    if path.exists() and not args.force_retranscribe_reference:
        return read_csv(path)
    rows = []
    for row in sample_rows:
        sample_id = row["sample_id"]
        wav_path = prediction_wav(experiment_dir, sample_id, "target_mic_ref")
        result = transcribe_wav(asr, wav_path, experiment_dir / "cache" / "asr_filtered_audio" / "target_mic_ref" / f"{sample_id}_target_mic_ref_16k.wav")
        norm = normalize_asr_text(result.text if result.status != "failed" else "")
        meta = {
            "avg_logprob": result.avg_logprob,
            "no_speech_prob": result.no_speech_prob,
            "compression_ratio": result.compression_ratio,
        }
        valid, reason = is_valid_reference(result.text, meta, args.text_mode) if args.valid_reference_filter else (True, "")
        rows.append(
            {
                "sample_id": sample_id,
                "scene_id": row.get("scene_id", ""),
                "speaker_id": row.get("speaker_id", ""),
                "target_wav_path": str(wav_path),
                "reference_text_raw": "" if result.status == "failed" else result.text,
                "reference_text_norm": norm,
                "reference_asr_language": result.language or args.language,
                "reference_asr_model": asr_model,
                "avg_logprob": result.avg_logprob,
                "no_speech_prob": result.no_speech_prob,
                "compression_ratio": result.compression_ratio,
                "reference_char_len": len(char_tokens(norm)),
                "reference_word_len": len(word_tokens(norm)),
                "reference_valid": str(bool(valid)).lower(),
                "reference_invalid_reason": reason,
                "asr_status": result.status,
            }
        )
    write_csv(
        path,
        rows,
        [
            "sample_id",
            "scene_id",
            "speaker_id",
            "target_wav_path",
            "reference_text_raw",
            "reference_text_norm",
            "reference_asr_language",
            "reference_asr_model",
            "avg_logprob",
            "no_speech_prob",
            "compression_ratio",
            "reference_char_len",
            "reference_word_len",
            "reference_valid",
            "reference_invalid_reason",
            "asr_status",
        ],
    )
    return rows


def build_sample_level_rows(
    experiment_dir: Path,
    old_dir: Path,
    sample_rows: list[dict[str, str]],
    reference_rows: list[dict[str, Any]],
    args: argparse.Namespace,
    asr: WhisperASR | None,
    methods: list[str],
) -> list[dict[str, Any]]:
    path = experiment_dir / "metrics" / "asr_wer_cer_test_filtered.csv"
    if path.exists() and not args.force_retranscribe_methods and not args.force_retranscribe_reference:
        return read_csv(path)
    ref_by_id = {row["sample_id"]: row for row in reference_rows}
    rows = []
    for row in sample_rows:
        sample_id = row["sample_id"]
        ref = ref_by_id[sample_id]
        reference_norm = str(ref.get("reference_text_norm", ""))
        for method in methods:
            wav_path = method_wav(experiment_dir, old_dir, sample_id, method)
            result = transcribe_wav(asr, wav_path, experiment_dir / "cache" / "asr_filtered_audio" / method / f"{sample_id}_{method}_16k.wav")
            hyp_norm = normalize_asr_text(result.text if result.status != "failed" else "")
            rows.append(
                {
                    "sample_id": sample_id,
                    "scene_id": row.get("scene_id", ""),
                    "speaker_id": row.get("speaker_id", ""),
                    "method": method,
                    "wav_path": str(wav_path),
                    "reference_text_raw": ref.get("reference_text_raw", ""),
                    "reference_text_norm": reference_norm,
                    "reference_valid": ref.get("reference_valid", "false"),
                    "reference_invalid_reason": ref.get("reference_invalid_reason", ""),
                    "asr_text_raw": "" if result.status == "failed" else result.text,
                    "asr_text_norm": hyp_norm,
                    "asr_status": result.status,
                    "asr_language": result.language,
                    **metric_for_text(reference_norm, hyp_norm),
                }
            )
    fields = [
        "sample_id",
        "scene_id",
        "speaker_id",
        "method",
        "wav_path",
        "reference_text_raw",
        "reference_text_norm",
        "reference_valid",
        "reference_invalid_reason",
        "asr_text_raw",
        "asr_text_norm",
        "asr_status",
        "asr_language",
        "ref_char_len",
        "ref_word_len",
        "hyp_char_len",
        "hyp_word_len",
        "hyp_ref_char_ratio",
        "hyp_ref_word_ratio",
        "wer",
        "cer",
        "wer_capped_3",
        "cer_capped_3",
        "insertion_count",
        "deletion_count",
        "substitution_count",
        "word_insertion_count",
        "word_deletion_count",
        "word_substitution_count",
        "is_over_generation",
    ]
    write_csv(path, rows, fields)
    return rows


def aggregate_summary(sample_rows: list[dict[str, Any]], methods: list[str]) -> list[dict[str, Any]]:
    out = []
    for scope in ["raw_all_samples", "valid_reference_only"]:
        scoped = sample_rows
        if scope == "valid_reference_only":
            scoped = [row for row in sample_rows if str(row.get("reference_valid", "")).lower() == "true"]
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in scoped:
            grouped[str(row["method"])].append(row)
        for method in methods:
            rows = grouped.get(method, [])
            values = {key: [finite_float(row.get(key)) for row in rows] for key in ["wer", "cer", "wer_capped_3", "cer_capped_3"]}
            out.append(
                {
                    "scope": scope,
                    "method": method,
                    "count": len(rows),
                    "valid_reference_count": sum(1 for row in rows if str(row.get("reference_valid", "")).lower() == "true"),
                    "invalid_reference_count": sum(1 for row in rows if str(row.get("reference_valid", "")).lower() != "true"),
                    "empty_hypothesis_count": sum(1 for row in rows if int(float(row.get("hyp_char_len", 0) or 0)) == 0),
                    "over_generation_count": sum(1 for row in rows if str(row.get("is_over_generation", "")).lower() == "true"),
                    "mean_wer": mean(values["wer"]),
                    "median_wer": median(values["wer"]),
                    "mean_cer": mean(values["cer"]),
                    "median_cer": median(values["cer"]),
                    "mean_wer_capped_3": mean(values["wer_capped_3"]),
                    "median_wer_capped_3": median(values["wer_capped_3"]),
                    "mean_cer_capped_3": mean(values["cer_capped_3"]),
                    "median_cer_capped_3": median(values["cer_capped_3"]),
                }
            )
    return out


def write_summary_outputs(experiment_dir: Path, summary_rows: list[dict[str, Any]]) -> None:
    fields = [
        "scope",
        "method",
        "count",
        "valid_reference_count",
        "invalid_reference_count",
        "empty_hypothesis_count",
        "over_generation_count",
        "mean_wer",
        "median_wer",
        "mean_cer",
        "median_cer",
        "mean_wer_capped_3",
        "median_wer_capped_3",
        "mean_cer_capped_3",
        "median_cer_capped_3",
    ]
    write_csv(experiment_dir / "metrics" / "asr_summary_filtered.csv", summary_rows, fields)


def write_pair_summary(experiment_dir: Path, summary_rows: list[dict[str, Any]], methods: list[str]) -> list[dict[str, Any]]:
    lookup = {(row["scope"], row["method"]): row for row in summary_rows}
    primary = primary_model_method(methods)
    rows = []
    for scope in ["raw_all_samples", "valid_reference_only"]:
        old = lookup.get((scope, "Old_H1_UNet_Baseline"), {})
        model = lookup.get((scope, primary), {})
        for metric in ["mean_wer", "median_wer", "mean_cer", "median_cer", "mean_wer_capped_3", "mean_cer_capped_3"]:
            old_value = finite_float(old.get(metric))
            model_value = finite_float(model.get(metric))
            delta = model_value - old_value
            rows.append(
                {
                    "scope": scope,
                    "metric": metric,
                    "old_unet": old.get(metric, ""),
                    "primary_method": primary,
                    "primary_value": model.get(metric, ""),
                    "delta": delta,
                    "conclusion": "primary_better" if delta < 0 else "primary_worse" if delta > 0 else "tie",
                }
            )
    write_csv(
        experiment_dir / "metrics" / "asr_primary_vs_old_unet_filtered.csv",
        rows,
        ["scope", "metric", "old_unet", "primary_method", "primary_value", "delta", "conclusion"],
    )
    return rows


def write_reference_report(experiment_dir: Path, reference_rows: list[dict[str, Any]]) -> None:
    reason_counts = Counter(row.get("reference_invalid_reason", "") or "valid" for row in reference_rows)
    text = f"""# Mic-ref ASR Reference Texts Filtered

报告时间：{now_text()}

## 概况

| 项目 | 数量 |
| --- | ---: |
| 总样本数 | {len(reference_rows)} |
| valid reference | {sum(1 for row in reference_rows if str(row.get("reference_valid", "")).lower() == "true")} |
| invalid reference | {sum(1 for row in reference_rows if str(row.get("reference_valid", "")).lower() != "true")} |

## Invalid Reason

{markdown_table(["reason", "count"], [[reason, count] for reason, count in reason_counts.most_common()])}

## Reference Text

{markdown_table(["sample_id", "speaker_id", "valid", "reason", "reference_text"], [[row.get("sample_id", ""), row.get("speaker_id", ""), row.get("reference_valid", ""), row.get("reference_invalid_reason", ""), row.get("reference_text_raw", "")] for row in reference_rows])}
"""
    write_text(experiment_dir / "reports" / "mic_ref_asr_reference_texts_filtered_zh.md", text)


def write_asr_report(
    experiment_dir: Path,
    summary_rows: list[dict[str, Any]],
    reference_rows: list[dict[str, Any]],
    pair_rows: list[dict[str, Any]],
    methods: list[str],
    asr_model: str,
    decode_params: dict[str, Any],
    args: argparse.Namespace,
) -> None:
    primary = primary_model_method(methods)
    valid_count = sum(1 for row in reference_rows if str(row.get("reference_valid", "")).lower() == "true")
    invalid_count = len(reference_rows) - valid_count
    summary_table = markdown_table(
        [
            "scope",
            "method",
            "count",
            "valid_ref",
            "invalid_ref",
            "empty_hyp",
            "over_gen",
            "mean_wer",
            "mean_cer",
            "mean_wer_cap3",
            "mean_cer_cap3",
        ],
        [
            [
                row["scope"],
                row["method"],
                row["count"],
                row["valid_reference_count"],
                row["invalid_reference_count"],
                row["empty_hypothesis_count"],
                row["over_generation_count"],
                fmt(row["mean_wer"]),
                fmt(row["mean_cer"]),
                fmt(row["mean_wer_capped_3"]),
                fmt(row["mean_cer_capped_3"]),
            ]
            for row in summary_rows
        ],
    )
    pair_table = markdown_table(
        ["scope", "metric", "old_unet", "primary_method", "primary_value", "delta", "conclusion"],
        [[row["scope"], row["metric"], fmt(row["old_unet"]), row["primary_method"], fmt(row["primary_value"]), fmt(row["delta"]), row["conclusion"]] for row in pair_rows],
    )
    text = f"""# Filtered Mic-ref ASR Consistency Report

报告时间：{now_text()}

## 1. 说明

本评估使用 `target_mic_ref` 的 ASR 文本作为 reference，再计算各恢复方法相对该 reference 的 WER/CER。当前语料按英文处理，`valid_reference_only` 是主要参考，raw all-sample 只作辅助。

| 项目 | 内容 |
| --- | --- |
| experiment | `{experiment_dir}` |
| ASR model | {asr_model} |
| language | {args.language} |
| text mode | {args.text_mode} |
| methods | {", ".join(methods)} |
| primary method | {primary} |
| decode params | {decode_params} |
| valid reference | {valid_count} |
| invalid reference | {invalid_count} |

## 2. WER/CER 汇总

{summary_table}

## 3. Primary vs Old U-Net

{pair_table}

## 4. 初步判断

负的 delta 表示 primary method 的 WER/CER 低于 Old U-Net。该指标仍依赖 ASR 自动 reference，建议作为辅助一致性指标，不作为论文主表的唯一依据。
"""
    write_text(experiment_dir / "reports" / "asr_eval_report_filtered_zh.md", text)
    write_text(experiment_dir / "reports" / "restorenet_v2_loso_report_asr_filtered_zh.md", text)


def make_visuals(experiment_dir: Path, reference_rows: list[dict[str, Any]], summary_rows: list[dict[str, Any]], methods: list[str]) -> None:
    out = experiment_dir / "visuals" / "asr_filtered"
    out.mkdir(parents=True, exist_ok=True)
    valid = sum(1 for row in reference_rows if str(row.get("reference_valid", "")).lower() == "true")
    invalid = len(reference_rows) - valid
    fig, ax = plt.subplots(figsize=(5, 5), constrained_layout=True)
    ax.pie([valid, invalid], labels=["valid", "invalid"], autopct="%1.1f%%")
    ax.set_title("Reference validity")
    fig.savefig(out / "reference_validity_pie.png", dpi=150)
    plt.close(fig)

    lookup = {(row["scope"], row["method"]): row for row in summary_rows}
    primary = primary_model_method(methods)
    plot_methods = [method for method in ["Old_H1_UNet_Baseline", primary] if method in methods]
    for metric in ["mean_wer_capped_3", "mean_cer_capped_3"]:
        fig, ax = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
        values = [finite_float(lookup.get(("valid_reference_only", method), {}).get(metric)) for method in plot_methods]
        ax.bar(plot_methods, values)
        ax.set_title(f"valid-reference-only {metric}")
        ax.tick_params(axis="x", rotation=15)
        fig.savefig(out / f"valid_{metric}.png", dpi=150)
        plt.close(fig)


def run(args: argparse.Namespace) -> None:
    experiment_dir = Path(args.experiment_dir)
    old_dir = Path(args.old_unet_experiment_dir)
    methods = discover_methods(experiment_dir, args.methods)
    sample_rows = sample_rows_from_metrics(experiment_dir, args.split)
    if not sample_rows:
        raise RuntimeError(f"No sample rows found in {experiment_dir / 'metrics' / f'{args.split}_metrics.csv'}")
    asr, asr_model, decode_params = load_asr(args)
    reference_rows = build_reference_rows(experiment_dir, old_dir, sample_rows, args, asr, asr_model)
    sample_level = build_sample_level_rows(experiment_dir, old_dir, sample_rows, reference_rows, args, asr, methods)
    summary_rows = aggregate_summary(sample_level, methods)
    write_summary_outputs(experiment_dir, summary_rows)
    pair_rows = write_pair_summary(experiment_dir, summary_rows, methods)
    if args.save_review_report:
        write_reference_report(experiment_dir, reference_rows)
    write_asr_report(experiment_dir, summary_rows, reference_rows, pair_rows, methods, asr_model, decode_params, args)
    make_visuals(experiment_dir, reference_rows, summary_rows, methods)
    print(f"filtered reference csv: {experiment_dir / 'metrics' / 'asr_reference_text_test_filtered.csv'}")
    print(f"filtered sample csv: {experiment_dir / 'metrics' / 'asr_wer_cer_test_filtered.csv'}")
    print(f"filtered summary: {experiment_dir / 'metrics' / 'asr_summary_filtered.csv'}")
    print(f"filtered report: {experiment_dir / 'reports' / 'asr_eval_report_filtered_zh.md'}")


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
