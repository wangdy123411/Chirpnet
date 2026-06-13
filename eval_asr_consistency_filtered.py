from __future__ import annotations

import argparse
import csv
import math
import random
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


METHODS = ["H1_mag", "Hilbert", "Old_H1_UNet_Baseline", "H1_RestoreNet_v2"]
OPTIONAL_METHODS = ["H1_RestoreNet_v2_stable"]
PUNCT = string.punctuation + "，。！？；：、“”‘’（）【】《》—…·～￥「」『』·"
PUNCT_TABLE = str.maketrans("", "", PUNCT)
BAD_SINGLE_TOKENS = {
    "b",
    "mt",
    "vice",
    "hour",
    "alone",
    "dd",
    "来",
    "呃",
    "啊",
    "嗯",
    "额",
}
SUMMARY_SCENES = [
    ("20cm", "H1_RestoreNet_v2_loso_20cm"),
    ("25cm", "H1_RestoreNet_v2_loso_25cm"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Filtered mic-ref ASR consistency WER/CER evaluation.")
    parser.add_argument("--experiment-dir", required=True)
    parser.add_argument("--old-unet-experiment-dir", required=True)
    parser.add_argument("--split", default="test", choices=["test", "val", "train"])
    parser.add_argument("--language", default="auto")
    parser.add_argument("--text-mode", default=None, choices=["english", "mixed"], help="Text normalization/filter mode. Defaults to english when --language is en/english, otherwise mixed.")
    parser.add_argument("--asr-model", default="local_whisper_or_existing_asr")
    parser.add_argument("--asr-device", default=None)
    parser.add_argument("--reference-from-target-mic", action="store_true")
    parser.add_argument("--valid-reference-filter", action="store_true")
    parser.add_argument("--force-retranscribe-reference", action="store_true")
    parser.add_argument("--force-retranscribe-methods", action="store_true")
    parser.add_argument("--save-review-report", action="store_true")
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
    finite = [v for v in values if math.isfinite(v)]
    return float(np.mean(finite)) if finite else float("nan")


def median(values: list[float]) -> float:
    finite = [v for v in values if math.isfinite(v)]
    return float(np.median(finite)) if finite else float("nan")


def normalize_asr_text(text: str, mode: str = "mixed") -> str:
    value = unicodedata.normalize("NFKC", text or "").lower()
    value = re.sub(r"<\|.*?\|>", " ", value)
    value = "".join(ch for ch in value if unicodedata.category(ch)[0] != "C")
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
        if cjk and not latin:
            tokens.extend(cjk)
        else:
            tokens.extend(latin or [part])
    return tokens


def edit_counts(ref: list[str], hyp: list[str]) -> tuple[int, int, int, int]:
    # returns distance, insertions, deletions, substitutions
    rows = len(ref) + 1
    cols = len(hyp) + 1
    dp: list[list[tuple[int, int, int, int]]] = [[(0, 0, 0, 0) for _ in range(cols)] for _ in range(rows)]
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


def abnormal_symbol_ratio(text: str) -> float:
    if not text:
        return 0.0
    bad = 0
    total = 0
    for ch in text:
        total += 1
        if ch.isspace() or ch in PUNCT:
            continue
        if "\u4e00" <= ch <= "\u9fff" or ch.isascii() and ch.isalnum():
            continue
        bad += 1
    return bad / max(total, 1)


def repeated_hallucination(norm_text: str) -> bool:
    compact = norm_text.replace(" ", "")
    if len(compact) < 6:
        return False
    counts = Counter(compact)
    if counts and counts.most_common(1)[0][1] / len(compact) > 0.65:
        return True
    words = word_tokens(norm_text)
    if len(words) >= 6:
        top = Counter(words).most_common(1)[0][1]
        return top / len(words) > 0.65
    return False


def text_mode_from_args(args: argparse.Namespace) -> str:
    if args.text_mode:
        return args.text_mode
    return "english" if str(args.language).lower() in {"en", "eng", "english"} else "mixed"


def is_valid_reference(reference_text: str, asr_meta: dict[str, Any], text_mode: str = "mixed") -> tuple[bool, str]:
    norm = normalize_asr_text(reference_text)
    chars = char_tokens(norm)
    words = word_tokens(norm)
    raw = reference_text or ""
    if not raw.strip() or not norm:
        return False, "empty"
    if not chars and raw.strip():
        return False, "punctuation_only"
    if raw.count("�") >= 1 or abnormal_symbol_ratio(raw) > 0.25:
        return False, "garbled"
    if text_mode == "english" and len(words) < 3:
        return False, "too_short"
    if text_mode != "english" and len(chars) < 6 and len(words) < 3:
        return False, "too_short"
    if text_mode == "english" and len(words) == 1:
        return False, "single_token"
    if len(words) == 1 and words[0] in BAD_SINGLE_TOKENS:
        return False, "single_token"
    if norm.replace(" ", "") in BAD_SINGLE_TOKENS:
        return False, "single_token"
    if repeated_hallucination(norm):
        return False, "non_speech_or_hallucination"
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


def read_audio_for_asr(path: Path, sample_rate_out: int = 16000) -> tuple[int, np.ndarray]:
    sample_rate, audio = wavfile.read(path)
    audio = np.asarray(audio)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if np.issubdtype(audio.dtype, np.integer):
        max_abs = np.iinfo(audio.dtype).max
        audio = audio.astype(np.float32) / max(max_abs, 1)
    else:
        audio = audio.astype(np.float32)
    audio = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0)
    if sample_rate != sample_rate_out and len(audio):
        frac = Fraction(sample_rate_out, sample_rate).limit_denominator(1000)
        audio = resample_poly(audio, frac.numerator, frac.denominator).astype(np.float32)
    if len(audio):
        audio = audio - float(np.mean(audio))
        peak = float(np.max(np.abs(audio)))
        if peak > 0:
            audio = audio / peak * 0.95
    return sample_rate_out, audio.astype(np.float32)


def prepare_audio_cache(src: Path, cache_path: Path) -> Path:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    sample_rate, audio = read_audio_for_asr(src)
    pcm = np.clip(audio, -1.0, 1.0)
    wavfile.write(cache_path, sample_rate, (pcm * 32767.0).astype(np.int16))
    return cache_path


@dataclass
class ASRResult:
    text: str
    status: str
    language: str
    avg_logprob: str
    no_speech_prob: str
    compression_ratio: str


class WhisperASR:
    def __init__(self, model_name: str, language: str, device: str | None = None) -> None:
        if model_name in {"local_whisper_or_existing_asr", "", "none", None}:
            model_name = "tiny"
        self.model_name = str(model_name)
        self.language = "" if language in {"auto", "", "none", None} else language
        self.device = device or "cuda"
        self.decode_params = {
            "temperature": 0,
            "beam_size": 5,
            "condition_on_previous_text": False,
            "no_speech_threshold": 0.6,
            "compression_ratio_threshold": 2.4,
            "logprob_threshold": -1.0,
        }
        import whisper

        self.model = whisper.load_model(self.model_name, device=self.device)

    @property
    def model_label(self) -> str:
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
            avg_values = [finite_float(seg.get("avg_logprob")) for seg in segments]
            no_speech_values = [finite_float(seg.get("no_speech_prob")) for seg in segments]
            compression_values = [finite_float(seg.get("compression_ratio")) for seg in segments]
            avg_logprob = mean(avg_values)
            no_speech_prob = mean(no_speech_values)
            compression_ratio = max([v for v in compression_values if math.isfinite(v)], default=float("nan"))
            status = "ok" if normalize_asr_text(text) else "empty"
            return ASRResult(
                text=text,
                status=status,
                language=str(result.get("language", self.language or "auto")),
                avg_logprob="" if not math.isfinite(avg_logprob) else avg_logprob,
                no_speech_prob="" if not math.isfinite(no_speech_prob) else no_speech_prob,
                compression_ratio="" if not math.isfinite(compression_ratio) else compression_ratio,
            )
        except Exception as exc:
            return ASRResult(f"ASR_FAILED: {exc}", "failed", self.language or "auto", "", "", "")


def load_asr(args: argparse.Namespace) -> tuple[WhisperASR | None, str, dict[str, Any]]:
    try:
        asr = WhisperASR(args.asr_model, args.language, args.asr_device or "cuda")
        return asr, asr.model_label, asr.decode_params
    except Exception as exc:
        return None, f"asr_unavailable:{exc}", {}


def wav_duration(path: Path) -> float:
    try:
        sample_rate, audio = wavfile.read(path)
        return float(len(audio) / sample_rate)
    except Exception:
        return float("nan")


def sample_rows_from_test_metrics(experiment_dir: Path) -> list[dict[str, str]]:
    path = experiment_dir / "metrics" / "test_metrics.csv"
    rows = read_csv(path)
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


def v2_prediction_wav(experiment_dir: Path, sample_id: str, method: str) -> Path:
    return experiment_dir / "predictions" / "wav" / method / f"{sample_id}_{method}.wav"


def old_unet_wav(experiment_dir: Path, old_dir: Path, sample_id: str) -> Path:
    candidates = [
        old_dir / "predictions" / "wav" / "model_restored" / f"{sample_id}_model_restored.wav",
        old_dir / "predictions" / "wav" / "Old_H1_UNet_Baseline" / f"{sample_id}_Old_H1_UNet_Baseline.wav",
        old_dir / "predictions" / "wav" / "H1_UNet_Baseline" / f"{sample_id}_H1_UNet_Baseline.wav",
        experiment_dir / "predictions" / "wav" / "Old_H1_UNet_Baseline" / f"{sample_id}_Old_H1_UNet_Baseline.wav",
    ]
    for path in candidates:
        if path.exists():
            return path
    return candidates[-1]


def method_wav(experiment_dir: Path, old_dir: Path, sample_id: str, method: str) -> Path:
    if method == "Old_H1_UNet_Baseline":
        return old_unet_wav(experiment_dir, old_dir, sample_id)
    return v2_prediction_wav(experiment_dir, sample_id, method)


def detect_methods(experiment_dir: Path, old_dir: Path, sample_rows: list[dict[str, str]]) -> list[str]:
    methods = list(METHODS)
    probe_rows = sample_rows[: min(len(sample_rows), 20)]
    for method in OPTIONAL_METHODS:
        if any(method_wav(experiment_dir, old_dir, row["sample_id"], method).exists() for row in probe_rows):
            methods.append(method)
    return methods


def transcribe_wav(
    asr: WhisperASR | None,
    src_wav: Path,
    cache_wav: Path,
) -> ASRResult:
    if not src_wav.exists():
        return ASRResult("", "missing_wav", "", "", "", "")
    try:
        prepared = prepare_audio_cache(src_wav, cache_wav)
    except Exception as exc:
        return ASRResult(f"PREPARE_FAILED: {exc}", "failed", "", "", "", "")
    if asr is None:
        return ASRResult("", "failed", "", "", "", "")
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
    rows: list[dict[str, Any]] = []
    for row in sample_rows:
        sample_id = row["sample_id"]
        wav_path = v2_prediction_wav(experiment_dir, sample_id, "target_mic_ref")
        result = transcribe_wav(
            asr,
            wav_path,
            experiment_dir / "cache" / "asr_filtered_audio" / "target_mic_ref" / f"{sample_id}_target_mic_ref_16k.wav",
        )
        norm = normalize_asr_text(result.text)
        meta = {
            "avg_logprob": result.avg_logprob,
            "no_speech_prob": result.no_speech_prob,
            "compression_ratio": result.compression_ratio,
        }
        valid, reason = is_valid_reference(result.text, meta, text_mode_from_args(args)) if args.valid_reference_filter else (True, "")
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
                "duration_s": wav_duration(wav_path),
                "avg_logprob": result.avg_logprob,
                "no_speech_prob": result.no_speech_prob,
                "compression_ratio": result.compression_ratio,
                "reference_char_len": len(char_tokens(norm)),
                "reference_word_len": len(word_tokens(norm)),
                "reference_valid": str(bool(valid)).lower(),
                "reference_invalid_reason": reason,
            }
        )
    fields = [
        "sample_id",
        "scene_id",
        "speaker_id",
        "target_wav_path",
        "reference_text_raw",
        "reference_text_norm",
        "reference_asr_language",
        "reference_asr_model",
        "duration_s",
        "avg_logprob",
        "no_speech_prob",
        "compression_ratio",
        "reference_char_len",
        "reference_word_len",
        "reference_valid",
        "reference_invalid_reason",
    ]
    write_csv(path, rows, fields)
    return rows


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
    wer_value = word_dist / ref_word_den
    cer_value = char_dist / ref_char_den
    return {
        "ref_char_len": len(ref_chars),
        "ref_word_len": len(ref_words),
        "hyp_char_len": len(hyp_chars),
        "hyp_word_len": len(hyp_words),
        "hyp_ref_char_ratio": hyp_ref_char_ratio,
        "hyp_ref_word_ratio": hyp_ref_word_ratio,
        "wer": wer_value,
        "cer": cer_value,
        "wer_capped_3": min(wer_value, 3.0),
        "cer_capped_3": min(cer_value, 3.0),
        "insertion_count": ins_c,
        "deletion_count": del_c,
        "substitution_count": sub_c,
        "word_insertion_count": ins_w,
        "word_deletion_count": del_w,
        "word_substitution_count": sub_w,
        "is_over_generation": str(hyp_ref_char_ratio > 3.0 or hyp_ref_word_ratio > 3.0).lower(),
    }


def build_sample_level_rows(
    experiment_dir: Path,
    old_dir: Path,
    sample_rows: list[dict[str, str]],
    reference_rows: list[dict[str, Any]],
    args: argparse.Namespace,
    asr: WhisperASR | None,
) -> list[dict[str, Any]]:
    path = experiment_dir / "metrics" / "asr_wer_cer_test_filtered.csv"
    if path.exists() and not args.force_retranscribe_methods and not args.force_retranscribe_reference:
        return read_csv(path)
    ref_by_id = {row["sample_id"]: row for row in reference_rows}
    rows: list[dict[str, Any]] = []
    for row in sample_rows:
        sample_id = row["sample_id"]
        ref = ref_by_id[sample_id]
        reference_norm = str(ref.get("reference_text_norm", ""))
        for method in METHODS:
            wav_path = method_wav(experiment_dir, old_dir, sample_id, method)
            result = transcribe_wav(
                asr,
                wav_path,
                experiment_dir / "cache" / "asr_filtered_audio" / method / f"{sample_id}_{method}_16k.wav",
            )
            hyp_norm = normalize_asr_text(result.text if result.status != "failed" else "")
            metrics = metric_for_text(reference_norm, hyp_norm)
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
                    **metrics,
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
        "is_over_generation",
    ]
    write_csv(path, rows, fields)
    return rows


def aggregate_summary(sample_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for scope in ["raw_all_samples", "valid_reference_only"]:
        scoped = sample_rows
        if scope == "valid_reference_only":
            scoped = [row for row in sample_rows if str(row.get("reference_valid", "")).lower() == "true"]
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in scoped:
            grouped[str(row["method"])].append(row)
        for method in METHODS:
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


def write_v2_vs_old(experiment_dir: Path, summary_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    lookup = {(row["scope"], row["method"]): row for row in summary_rows}
    rows = []
    for scope in ["raw_all_samples", "valid_reference_only"]:
        old = lookup.get((scope, "Old_H1_UNet_Baseline"), {})
        v2 = lookup.get((scope, "H1_RestoreNet_v2"), {})
        for metric in [
            "mean_wer",
            "median_wer",
            "mean_cer",
            "median_cer",
            "mean_wer_capped_3",
            "mean_cer_capped_3",
            "over_generation_count",
            "empty_hypothesis_count",
        ]:
            old_value = finite_float(old.get(metric))
            v2_value = finite_float(v2.get(metric))
            delta = v2_value - old_value
            lower_better = metric not in {"over_generation_count", "empty_hypothesis_count"} or True
            conclusion = "v2_better" if lower_better and delta < 0 else "v2_worse" if lower_better and delta > 0 else "tie"
            rows.append(
                {
                    "scope": scope,
                    "metric": metric,
                    "old_unet": old.get(metric, ""),
                    "h1_restorenet_v2": v2.get(metric, ""),
                    "delta": delta,
                    "conclusion": conclusion,
                }
            )
    write_csv(
        experiment_dir / "metrics" / "asr_v2_vs_old_unet_filtered.csv",
        rows,
        ["scope", "metric", "old_unet", "h1_restorenet_v2", "delta", "conclusion"],
    )
    return rows


def invalid_reason_counts(reference_rows: list[dict[str, Any]]) -> Counter[str]:
    return Counter(row.get("reference_invalid_reason", "") or "valid" for row in reference_rows)


def garbled_score(row: dict[str, Any]) -> float:
    return abnormal_symbol_ratio(str(row.get("reference_text_raw", "")))


def write_reference_report(experiment_dir: Path, reference_rows: list[dict[str, Any]], save_review: bool) -> None:
    valid_rows = [row for row in reference_rows if str(row.get("reference_valid", "")).lower() == "true"]
    invalid_rows = [row for row in reference_rows if str(row.get("reference_valid", "")).lower() != "true"]
    random.seed(2026)
    valid_sample = random.sample(valid_rows, min(30, len(valid_rows))) if valid_rows else []
    invalid_sample = random.sample(invalid_rows, min(30, len(invalid_rows))) if invalid_rows else []
    reason_table = [[reason, count] for reason, count in invalid_reason_counts(reference_rows).most_common()]
    all_table = [
        [
            row["sample_id"],
            row.get("speaker_id", ""),
            row.get("reference_text_raw", ""),
            row.get("reference_text_norm", ""),
            row.get("reference_char_len", ""),
            row.get("reference_valid", ""),
            row.get("reference_invalid_reason", ""),
        ]
        for row in reference_rows
    ]
    invalid_table = [row for row in all_table if row[5] != "true"]
    shortest = sorted(reference_rows, key=lambda row: int(float(row.get("reference_char_len", 0) or 0)))[:20]
    garbled = sorted(reference_rows, key=garbled_score, reverse=True)[:20]
    report = f"""# Mic-ref ASR Reference 过滤检查报告

报告时间：{now_text()}

## 1. 概况

| 项目 | 数量 |
| --- | ---: |
| 总样本数 | {len(reference_rows)} |
| valid reference 数量 | {len(valid_rows)} |
| invalid reference 数量 | {len(invalid_rows)} |

## 2. Invalid Reason 分布

{markdown_table(["reason", "count"], reason_table)}

## 3. 每条样本 Reference 文本

{markdown_table(["sample_id", "speaker_id", "reference_text_raw", "reference_text_norm", "char_len", "valid", "invalid_reason"], all_table)}

## 4. Invalid Reference 样本清单

{markdown_table(["sample_id", "speaker_id", "reference_text_raw", "reference_text_norm", "char_len", "valid", "invalid_reason"], invalid_table)}

## 5. 最短 Reference Top 20

{markdown_table(["sample_id", "speaker_id", "reference_text_raw", "reference_text_norm", "char_len", "valid", "invalid_reason"], [[row["sample_id"], row.get("speaker_id", ""), row.get("reference_text_raw", ""), row.get("reference_text_norm", ""), row.get("reference_char_len", ""), row.get("reference_valid", ""), row.get("reference_invalid_reason", "")] for row in shortest])}

## 6. 疑似乱码 Reference Top 20

{markdown_table(["sample_id", "speaker_id", "reference_text_raw", "reference_text_norm", "garbled_score", "valid", "invalid_reason"], [[row["sample_id"], row.get("speaker_id", ""), row.get("reference_text_raw", ""), row.get("reference_text_norm", ""), fmt(garbled_score(row)), row.get("reference_valid", ""), row.get("reference_invalid_reason", "")] for row in garbled])}

## 7. 随机抽取 Valid Reference 30 条

{markdown_table(["sample_id", "speaker_id", "reference_text_raw", "reference_text_norm"], [[row["sample_id"], row.get("speaker_id", ""), row.get("reference_text_raw", ""), row.get("reference_text_norm", "")] for row in valid_sample])}

## 8. 随机抽取 Invalid Reference 30 条

{markdown_table(["sample_id", "speaker_id", "reference_text_raw", "reference_text_norm", "invalid_reason"], [[row["sample_id"], row.get("speaker_id", ""), row.get("reference_text_raw", ""), row.get("reference_text_norm", ""), row.get("reference_invalid_reason", "")] for row in invalid_sample])}
"""
    write_text(experiment_dir / "reports" / "mic_ref_asr_reference_texts_filtered_zh.md", report)


def summary_table(summary_rows: list[dict[str, Any]], scope: str) -> str:
    rows = [row for row in summary_rows if row["scope"] == scope]
    return markdown_table(
        [
            "method",
            "count",
            "valid_ref",
            "invalid_ref",
            "empty_hyp",
            "over_gen",
            "mean_wer",
            "median_wer",
            "mean_cer",
            "median_cer",
            "mean_wer_cap3",
            "mean_cer_cap3",
        ],
        [
            [
                row["method"],
                row["count"],
                row["valid_reference_count"],
                row["invalid_reference_count"],
                row["empty_hypothesis_count"],
                row["over_generation_count"],
                fmt(row["mean_wer"]),
                fmt(row["median_wer"]),
                fmt(row["mean_cer"]),
                fmt(row["median_cer"]),
                fmt(row["mean_wer_capped_3"]),
                fmt(row["mean_cer_capped_3"]),
            ]
            for row in rows
        ],
    )


def pair_sample_delta(sample_rows: list[dict[str, Any]], valid_only: bool = True) -> list[dict[str, Any]]:
    grouped: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in sample_rows:
        if valid_only and str(row.get("reference_valid", "")).lower() != "true":
            continue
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
                "old_cer": finite_float(old.get("cer")),
                "v2_cer": finite_float(v2.get("cer")),
                "delta_cer": finite_float(v2.get("cer")) - finite_float(old.get("cer")),
                "old_wer": finite_float(old.get("wer")),
                "v2_wer": finite_float(v2.get("wer")),
                "delta_wer": finite_float(v2.get("wer")) - finite_float(old.get("wer")),
                "reference_text": v2.get("reference_text_raw", ""),
                "old_text": old.get("asr_text_raw", ""),
                "v2_text": v2.get("asr_text_raw", ""),
            }
        )
    return [row for row in out if math.isfinite(row["delta_cer"])]


def delta_table(rows: list[dict[str, Any]]) -> str:
    return markdown_table(
        ["sample_id", "speaker_id", "old_cer", "v2_cer", "delta_cer", "old_wer", "v2_wer", "delta_wer", "reference_text", "old_text", "v2_text"],
        [
            [
                row["sample_id"],
                row["speaker_id"],
                fmt(row["old_cer"]),
                fmt(row["v2_cer"]),
                fmt(row["delta_cer"]),
                fmt(row["old_wer"]),
                fmt(row["v2_wer"]),
                fmt(row["delta_wer"]),
                row.get("reference_text", ""),
                row.get("old_text", ""),
                row.get("v2_text", ""),
            ]
            for row in rows
        ],
    )


def acoustic_asr_mismatch_table(experiment_dir: Path, sample_rows: list[dict[str, Any]]) -> str:
    acoustic = read_csv(experiment_dir / "metrics" / "v2_vs_old_unet.csv")
    acoustic_by_id = {row["sample_id"]: row for row in acoustic}
    asr_delta = {row["sample_id"]: row for row in pair_sample_delta(sample_rows, valid_only=True)}
    rows = []
    for sample_id, arow in acoustic_by_id.items():
        delta = asr_delta.get(sample_id)
        if not delta:
            continue
        mel_good = finite_float(arow.get("v2_minus_old_mel_cosine")) > 0
        cer_bad = delta["delta_cer"] > 0
        if mel_good and cer_bad:
            rows.append(
                [
                    sample_id,
                    arow.get("speaker_id", ""),
                    fmt(arow.get("v2_minus_old_mel_cosine")),
                    fmt(arow.get("v2_minus_old_lsd")),
                    fmt(delta["delta_cer"]),
                    fmt(delta["delta_wer"]),
                    delta.get("reference_text", ""),
                    delta.get("old_text", ""),
                    delta.get("v2_text", ""),
                ]
            )
    return markdown_table(
        ["sample_id", "speaker_id", "delta_mel", "delta_lsd", "delta_valid_cer", "delta_valid_wer", "reference_text", "old_text", "v2_text"],
        rows[:50],
    )


def write_asr_report(
    experiment_dir: Path,
    summary_rows: list[dict[str, Any]],
    sample_rows: list[dict[str, Any]],
    reference_rows: list[dict[str, Any]],
    v2_vs_old: list[dict[str, Any]],
    asr_model: str,
    decode_params: dict[str, Any],
    args: argparse.Namespace,
) -> None:
    valid_count = sum(1 for row in reference_rows if str(row.get("reference_valid", "")).lower() == "true")
    invalid_count = len(reference_rows) - valid_count
    pair_rows = pair_sample_delta(sample_rows, valid_only=True)
    cer_best = sorted(pair_rows, key=lambda row: row["delta_cer"])[:10]
    cer_worst = sorted(pair_rows, key=lambda row: row["delta_cer"], reverse=True)[:10]
    wer_best = sorted(pair_rows, key=lambda row: row["delta_wer"])[:10]
    wer_worst = sorted(pair_rows, key=lambda row: row["delta_wer"], reverse=True)[:10]
    v2_vs_old_table = markdown_table(
        ["scope", "metric", "old_unet", "h1_restorenet_v2", "delta", "conclusion"],
        [[row["scope"], row["metric"], fmt(row["old_unet"]), fmt(row["h1_restorenet_v2"]), fmt(row["delta"]), row["conclusion"]] for row in v2_vs_old],
    )
    valid_lookup = {(row["scope"], row["method"]): row for row in summary_rows}
    valid_old = valid_lookup.get(("valid_reference_only", "Old_H1_UNet_Baseline"), {})
    valid_v2 = valid_lookup.get(("valid_reference_only", "H1_RestoreNet_v2"), {})
    valid_cer_delta = finite_float(valid_v2.get("mean_cer")) - finite_float(valid_old.get("mean_cer"))
    reliable = valid_count >= max(30, int(0.5 * len(reference_rows)))
    report = f"""# ASR Filtered Mic-ref Consistency 评价报告

## 1. 说明

本实验仍未使用人工真实文本标注，而是采用 `target_mic_ref` 的 ASR 输出作为 `reference_text`。由于部分 `reference_text` 过短或异常会显著放大 WER/CER，本轮新增 reference quality filtering，并同时报告 `raw_all_samples` 和 `valid_reference_only` 两套结果。`valid_reference_only` 结果作为主要 ASR 一致性指标。

| 项目 | 内容 |
| --- | --- |
| 报告时间 | {now_text()} |
| 实验目录 | {experiment_dir} |
| ASR 模型 | {asr_model} |
| language | {args.language} |
| text mode | {text_mode_from_args(args)} |
| 解码参数 | {decode_params} |
| reference_text 来源 | ASR(target_mic_ref.wav) |
| target/method ASR 前处理 | mono, 16 kHz, NaN/Inf 清理, peak normalize, 不做降噪 |
| valid reference 数量 | {valid_count} |
| invalid reference 数量 | {invalid_count} |

## 2. Reference 过滤规则

有效 reference 需要满足：归一化后非空、不是纯标点、长度不太短、不含明显乱码、非目标字符比例不过高、非高 no_speech_prob、非低 avg_logprob、非高 compression_ratio、不是孤立词或明显重复幻觉文本。本批语料按英文处理，因此 primary 过滤要求 reference 至少包含 3 个英文词。

## 3. Raw All-sample WER/CER

{summary_table(summary_rows, "raw_all_samples")}

## 4. Valid-reference-only WER/CER

{summary_table(summary_rows, "valid_reference_only")}

## 5. V2 相对旧 U-Net

{v2_vs_old_table}

## 6. CER 改善 Top 10

{delta_table(cer_best)}

## 7. CER 变差 Top 10

{delta_table(cer_worst)}

## 8. WER 改善 Top 10

{delta_table(wer_best)}

## 9. WER 变差 Top 10

{delta_table(wer_worst)}

## 10. 声学指标改善但 ASR 变差样本

{acoustic_asr_mismatch_table(experiment_dir, sample_rows)}

## 11. 结论

1. 原始 raw WER/CER 会受到短 reference 和 ASR 幻觉影响，不能作为模型优劣主结论。
2. valid-reference-only 后，V2 相对旧 U-Net 的 mean CER 变化为 `{fmt(valid_cer_delta)}`，负值代表 V2 更好。
3. 若 raw 与 valid 结论冲突，应优先采用 valid-reference-only。
4. 本 fold 有 `{invalid_count}` 个样本因 reference_text 无效被排除出 primary ASR 统计。
5. 是否需要建立人工 transcript_manifest.csv：{"是，建议下一步建立" if invalid_count > 0 else "仍建议建立，用于论文主表"}。
6. 当前 WER/CER 是否足够可靠放入论文主表：{"否，valid reference 数量不足或仍依赖 ASR reference" if not reliable else "不建议作为主表核心指标，可作为辅助指标"}。
7. 若不可靠，建议只作为附录分析，并以人工试听和声学指标作为当前主判断。
"""
    write_text(experiment_dir / "reports" / "asr_eval_report_filtered_zh.md", report)


def write_loso_asr_filtered_report(experiment_dir: Path, summary_rows: list[dict[str, Any]], reference_rows: list[dict[str, Any]]) -> None:
    acoustic = read_csv(experiment_dir / "metrics" / "baseline_comparison.csv")
    acoustic_lookup = {row["method"]: row for row in acoustic}
    summary_lookup = {(row["scope"], row["method"]): row for row in summary_rows}
    old = acoustic_lookup.get("Old_H1_UNet_Baseline", {})
    v2 = acoustic_lookup.get("H1_RestoreNet_v2", {})
    raw_old = summary_lookup.get(("raw_all_samples", "Old_H1_UNet_Baseline"), {})
    raw_v2 = summary_lookup.get(("raw_all_samples", "H1_RestoreNet_v2"), {})
    valid_old = summary_lookup.get(("valid_reference_only", "Old_H1_UNet_Baseline"), {})
    valid_v2 = summary_lookup.get(("valid_reference_only", "H1_RestoreNet_v2"), {})
    valid_count = sum(1 for row in reference_rows if str(row.get("reference_valid", "")).lower() == "true")
    invalid_count = len(reference_rows) - valid_count
    core_table = markdown_table(
        [
            "method",
            "mel",
            "corr",
            "lsd",
            "si_sdr",
            "raw_wer",
            "raw_cer",
            "valid_wer",
            "valid_cer",
            "valid_ref",
            "invalid_ref",
            "over_gen_valid",
        ],
        [
            [
                method,
                fmt(acoustic_lookup.get(method, {}).get("mel_cosine")),
                fmt(acoustic_lookup.get(method, {}).get("corr_envelope")),
                fmt(acoustic_lookup.get(method, {}).get("lsd")),
                fmt(acoustic_lookup.get(method, {}).get("si_sdr")),
                fmt(summary_lookup.get(("raw_all_samples", method), {}).get("mean_wer")),
                fmt(summary_lookup.get(("raw_all_samples", method), {}).get("mean_cer")),
                fmt(summary_lookup.get(("valid_reference_only", method), {}).get("mean_wer")),
                fmt(summary_lookup.get(("valid_reference_only", method), {}).get("mean_cer")),
                summary_lookup.get(("valid_reference_only", method), {}).get("valid_reference_count", ""),
                invalid_count,
                summary_lookup.get(("valid_reference_only", method), {}).get("over_generation_count", ""),
            ]
            for method in METHODS
        ],
    )
    acoustic_conclusion = "V2 声学指标 mel 更高" if finite_float(v2.get("mel_cosine")) > finite_float(old.get("mel_cosine")) else "V2 声学指标未全面超过旧 U-Net"
    raw_conclusion = "V2 raw CER 更低" if finite_float(raw_v2.get("mean_cer")) < finite_float(raw_old.get("mean_cer")) else "V2 raw CER 未更低"
    valid_conclusion = "V2 valid CER 更低" if finite_float(valid_v2.get("mean_cer")) < finite_float(valid_old.get("mean_cer")) else "V2 valid CER 未更低"
    report = f"""# H1_RestoreNet_v2 LOSO ASR Filtered 补充报告

报告时间：{now_text()}

## 1. 指标汇总

{core_table}

## 2. 结论区分

1. 声学指标结论：{acoustic_conclusion}。
2. raw ASR 指标结论：{raw_conclusion}。raw 结果包含短 reference 和 ASR 幻觉样本，不作为主结论。
3. valid-reference-only ASR 指标结论：{valid_conclusion}。
4. reference 异常影响：本 fold 有 `{invalid_count}` / `{len(reference_rows)}` 个 reference 无效，原始 WER/CER 存在明显不可靠因素。

详细 filtered ASR 报告：`{experiment_dir / "reports" / "asr_eval_report_filtered_zh.md"}`
"""
    write_text(experiment_dir / "reports" / "restorenet_v2_loso_report_asr_filtered_zh.md", report)


def make_visuals(experiment_dir: Path, reference_rows: list[dict[str, Any]], summary_rows: list[dict[str, Any]], sample_rows: list[dict[str, Any]]) -> None:
    out = experiment_dir / "visuals" / "asr_filtered"
    out.mkdir(parents=True, exist_ok=True)
    valid = sum(1 for row in reference_rows if str(row.get("reference_valid", "")).lower() == "true")
    invalid = len(reference_rows) - valid
    fig, ax = plt.subplots(figsize=(5, 5), constrained_layout=True)
    ax.pie([valid, invalid], labels=["valid", "invalid"], autopct="%1.1f%%")
    ax.set_title("Reference validity")
    fig.savefig(out / "reference_validity_pie.png", dpi=150)
    plt.close(fig)

    reasons = invalid_reason_counts(reference_rows)
    fig, ax = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
    ax.bar(list(reasons.keys()), list(reasons.values()))
    ax.tick_params(axis="x", rotation=25)
    ax.set_title("Invalid reason distribution")
    fig.savefig(out / "invalid_reason_bar.png", dpi=150)
    plt.close(fig)

    scopes = ["raw_all_samples", "valid_reference_only"]
    methods = [method for method in METHODS if method in {"Old_H1_UNet_Baseline", "H1_RestoreNet_v2", "H1_RestoreNet_v2_stable"}]
    lookup = {(row["scope"], row["method"]): row for row in summary_rows}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), constrained_layout=True)
    for ax, metric in zip(axes, ["mean_wer_capped_3", "mean_cer_capped_3"]):
        x = np.arange(len(scopes))
        width = 0.8 / max(len(methods), 1)
        for idx, method in enumerate(methods):
            offset = idx - (len(methods) - 1) / 2.0
            ax.bar(x + offset * width, [finite_float(lookup.get((scope, method), {}).get(metric)) for scope in scopes], width, label=method)
        ax.set_xticks(x)
        ax.set_xticklabels(scopes, rotation=15)
        ax.set_title(metric)
        ax.legend(fontsize=8)
    fig.savefig(out / "wer_cer_raw_vs_valid.png", dpi=150)
    plt.close(fig)

    valid_values = [finite_float(lookup.get(("valid_reference_only", method), {}).get("mean_cer")) for method in methods]
    fig, ax = plt.subplots(figsize=(6, 4.5), constrained_layout=True)
    ax.bar(methods, valid_values)
    ax.tick_params(axis="x", rotation=20)
    ax.set_title("Valid-reference-only CER")
    fig.savefig(out / "v2_vs_old_valid_cer.png", dpi=150)
    plt.close(fig)

    paired = pair_sample_delta(sample_rows, valid_only=True)
    fig, ax = plt.subplots(figsize=(10, 4.5), constrained_layout=True)
    ax.bar(range(len(paired)), [row["delta_cer"] for row in paired])
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title("V2 - Old valid CER by sample")
    fig.savefig(out / "v2_minus_old_valid_cer_by_sample.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5), constrained_layout=True)
    ax.bar(methods, [finite_float(lookup.get(("valid_reference_only", method), {}).get("over_generation_count")) for method in methods])
    ax.set_title("Over-generation count")
    fig.savefig(out / "over_generation_count.png", dpi=150)
    plt.close(fig)

    lengths = [int(float(row.get("reference_char_len", 0) or 0)) for row in reference_rows]
    fig, ax = plt.subplots(figsize=(7, 4.5), constrained_layout=True)
    ax.hist(lengths, bins=20)
    ax.set_title("Reference char length distribution")
    fig.savefig(out / "ref_len_distribution.png", dpi=150)
    plt.close(fig)


def write_global_summary_if_ready(experiment_dir: Path) -> None:
    experiments_root = experiment_dir.parent
    rows = []
    ready = True
    for label, name in SUMMARY_SCENES:
        exp = experiments_root / name
        summary_path = exp / "metrics" / "asr_summary_filtered.csv"
        if not summary_path.exists():
            ready = False
            continue
        summary = read_csv(summary_path)
        lookup = {(row["scope"], row["method"]): row for row in summary}
        reference_rows = read_csv(exp / "metrics" / "asr_reference_text_test_filtered.csv")
        valid_count = sum(1 for row in reference_rows if row.get("reference_valid") == "true")
        invalid_count = len(reference_rows) - valid_count
        scene = ""
        acoustic = read_csv(exp / "metrics" / "test_metrics.csv")
        if acoustic:
            scene = acoustic[0].get("scene_id", "")
        for scope in ["raw_all_samples", "valid_reference_only"]:
            old = lookup.get((scope, "Old_H1_UNet_Baseline"), {})
            v2 = lookup.get((scope, "H1_RestoreNet_v2"), {})
            cer_delta = finite_float(v2.get("mean_cer")) - finite_float(old.get("mean_cer"))
            wer_delta = finite_float(v2.get("mean_wer")) - finite_float(old.get("mean_wer"))
            rows.append(
                {
                    "test_scene": scene or label,
                    "scope": scope,
                    "valid_reference_count": valid_count,
                    "invalid_reference_count": invalid_count,
                    "old_unet_mean_wer": old.get("mean_wer", ""),
                    "v2_mean_wer": v2.get("mean_wer", ""),
                    "v2_minus_old_wer": wer_delta,
                    "old_unet_mean_cer": old.get("mean_cer", ""),
                    "v2_mean_cer": v2.get("mean_cer", ""),
                    "v2_minus_old_cer": cer_delta,
                    "old_unet_mean_wer_capped_3": old.get("mean_wer_capped_3", ""),
                    "v2_mean_wer_capped_3": v2.get("mean_wer_capped_3", ""),
                    "v2_minus_old_wer_capped_3": finite_float(v2.get("mean_wer_capped_3")) - finite_float(old.get("mean_wer_capped_3")),
                    "old_unet_mean_cer_capped_3": old.get("mean_cer_capped_3", ""),
                    "v2_mean_cer_capped_3": v2.get("mean_cer_capped_3", ""),
                    "v2_minus_old_cer_capped_3": finite_float(v2.get("mean_cer_capped_3")) - finite_float(old.get("mean_cer_capped_3")),
                    "old_unet_over_generation_count": old.get("over_generation_count", ""),
                    "v2_over_generation_count": v2.get("over_generation_count", ""),
                    "conclusion": "v2_better_cer" if cer_delta < 0 else "v2_worse_cer" if cer_delta > 0 else "tie",
                }
            )
    if not ready:
        return
    summary_dir = experiments_root / "H1_RestoreNet_v2_loso_summary"
    fields = list(rows[0].keys())
    write_csv(summary_dir / "metrics" / "restorenet_v2_loso_asr_filtered_summary.csv", rows, fields)
    table = markdown_table(
        fields,
        [[row.get(field, "") if not isinstance(row.get(field), float) else fmt(row.get(field)) for field in fields] for row in rows],
    )
    report = f"""# H1_RestoreNet_v2 LOSO ASR Filtered 两折汇总

报告时间：{now_text()}

## 1. 汇总表

{table}

## 2. 最终判断

1. 原始 raw WER/CER 是否受短 reference 和 ASR 幻觉影响：是，需与 valid-reference-only 分开看。
2. valid-reference-only 后，V2 相对旧 U-Net 的 WER/CER 是否改善：见上表 `v2_minus_old_wer` / `v2_minus_old_cer`，负值才代表改善。
3. 若 raw 与 valid 结论冲突，应优先采用 valid-reference-only。
4. 样本排除数量见 `invalid_reference_count`。
5. 是否需要建立人工 transcript_manifest.csv：是，若要进入论文主表，这是下一步。
6. 当前 WER/CER 是否足够可靠放入论文主表：不建议；它仍依赖 ASR 生成的 mic-ref reference。
7. 建议定位：filtered ASR 可作为附录或辅助分析，主结论仍优先声学指标与人工试听。
"""
    write_text(summary_dir / "reports" / "restorenet_v2_loso_asr_filtered_summary_zh.md", report)
    make_global_summary_visual(summary_dir, rows)


def make_global_summary_visual(summary_dir: Path, rows: list[dict[str, Any]]) -> None:
    out = summary_dir / "visuals" / "asr_filtered"
    out.mkdir(parents=True, exist_ok=True)
    valid_rows = [row for row in rows if row["scope"] == "valid_reference_only"]
    labels = [row["test_scene"] for row in valid_rows]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
    ax.bar(x - 0.18, [finite_float(row["old_unet_mean_cer"]) for row in valid_rows], 0.36, label="Old U-Net")
    ax.bar(x + 0.18, [finite_float(row["v2_mean_cer"]) for row in valid_rows], 0.36, label="V2")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15)
    ax.set_title("Valid-reference-only CER")
    ax.legend()
    fig.savefig(out / "v2_vs_old_valid_cer.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
    ax.bar(labels, [finite_float(row["v2_minus_old_cer"]) for row in valid_rows])
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title("V2 - Old valid CER")
    fig.savefig(out / "v2_minus_old_valid_cer_by_scene.png", dpi=150)
    plt.close(fig)


def run(args: argparse.Namespace) -> None:
    global METHODS
    experiment_dir = Path(args.experiment_dir)
    old_dir = Path(args.old_unet_experiment_dir)
    sample_rows = sample_rows_from_test_metrics(experiment_dir)
    if not sample_rows:
        raise RuntimeError(f"No sample rows found in {experiment_dir / 'metrics' / 'test_metrics.csv'}")
    METHODS = detect_methods(experiment_dir, old_dir, sample_rows)
    asr, asr_model, decode_params = load_asr(args)
    reference_rows = build_reference_rows(experiment_dir, old_dir, sample_rows, args, asr, asr_model)
    sample_level = build_sample_level_rows(experiment_dir, old_dir, sample_rows, reference_rows, args, asr)
    summary_rows = aggregate_summary(sample_level)
    write_summary_outputs(experiment_dir, summary_rows)
    v2_vs_old = write_v2_vs_old(experiment_dir, summary_rows)
    if args.save_review_report:
        write_reference_report(experiment_dir, reference_rows, args.save_review_report)
    write_asr_report(experiment_dir, summary_rows, sample_level, reference_rows, v2_vs_old, asr_model, decode_params, args)
    write_loso_asr_filtered_report(experiment_dir, summary_rows, reference_rows)
    make_visuals(experiment_dir, reference_rows, summary_rows, sample_level)
    write_global_summary_if_ready(experiment_dir)
    print(f"filtered reference csv: {experiment_dir / 'metrics' / 'asr_reference_text_test_filtered.csv'}")
    print(f"filtered sample csv: {experiment_dir / 'metrics' / 'asr_wer_cer_test_filtered.csv'}")
    print(f"filtered summary: {experiment_dir / 'metrics' / 'asr_summary_filtered.csv'}")
    print(f"filtered report: {experiment_dir / 'reports' / 'asr_eval_report_filtered_zh.md'}")


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
