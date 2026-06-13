from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .utils import is_missing, safe_id_part


PURE_NUMBER_RE = re.compile(r"^[+-]?\d+(?:\.\d+)?$")
TRAILING_DIGITS_RE = re.compile(r"^(.*?)(\d+)$")


def split_tokens(text: str) -> list[str]:
    return [token for token in re.split(r"[\s_]+", text.strip()) if token]


def keyword_in_text(text: str, keyword: str) -> bool:
    lower_text = text.lower()
    lower_keyword = keyword.lower()
    if re.fullmatch(r"[a-z0-9]+", lower_keyword):
        pattern = rf"(?<![a-z0-9]){re.escape(lower_keyword)}(?:\d+)?(?![a-z0-9])"
        return re.search(pattern, lower_text) is not None
    return lower_keyword in lower_text


def detect_speaker(stem_tokens: list[str], path_tokens: list[str], patterns: list[str]) -> tuple[str, str | None]:
    ordered = sorted((p.lower() for p in patterns), key=len, reverse=True)
    short_patterns = [p for p in ordered if p in {"m1", "m2", "w1", "w2"}]

    for idx, token in enumerate(stem_tokens):
        lower = token.lower()
        for speaker in ordered:
            if lower == speaker:
                next_token = stem_tokens[idx + 1] if idx + 1 < len(stem_tokens) else None
                return speaker, next_token if next_token and is_take_like(next_token) else None
            if speaker not in short_patterns and lower.startswith(speaker):
                suffix = lower[len(speaker) :]
                if suffix.isdigit():
                    return speaker, suffix

        for speaker in short_patterns:
            if lower.startswith(speaker):
                suffix = lower[len(speaker) :]
                if suffix.isdigit():
                    return speaker, suffix

    for token in path_tokens:
        lower = token.lower()
        for speaker in ordered:
            if lower == speaker:
                return speaker, None
    return "unknown", None


def is_take_like(token: str) -> bool:
    return bool(re.fullmatch(r"[A-Za-z0-9.-]+", token))


def parse_carrier_khz(tokens: list[str], stem: str) -> tuple[str, int | None]:
    for idx, token in enumerate(tokens):
        if PURE_NUMBER_RE.fullmatch(token) and "." in token:
            value = float(token)
            if 15.0 <= value <= 100.0:
                return normalize_number_text(token), idx

    for idx, token in enumerate(tokens):
        match = re.fullmatch(r"([+-]?\d+(?:\.\d+)?)\s*(?:khz|k)", token.lower())
        if match:
            value = float(match.group(1))
            if 15.0 <= value <= 100.0:
                return normalize_number_text(match.group(1)), idx

    for idx, token in enumerate(tokens):
        if PURE_NUMBER_RE.fullmatch(token):
            value = float(token)
            if 15.0 <= value <= 60.0:
                return normalize_number_text(token), idx

    match = re.search(r"(?<!\d)([+-]?\d+(?:\.\d+)?)\s*(?:khz|k)(?![a-z])", stem, re.I)
    if match:
        value = float(match.group(1))
        if 15.0 <= value <= 100.0:
            return normalize_number_text(match.group(1)), None
    return "NaN", None


def parse_level_db(tokens: list[str], carrier_index: int | None) -> str:
    if carrier_index is None:
        search_tokens = tokens
    else:
        search_tokens = tokens[carrier_index + 1 :]

    for token in search_tokens:
        if PURE_NUMBER_RE.fullmatch(token):
            value = float(token)
            if 20.0 <= value <= 120.0:
                return normalize_number_text(token)
    return "NaN"


def normalize_number_text(text: str) -> str:
    value = float(text)
    if abs(value - round(value)) < 1e-9 and "." not in text:
        return str(int(round(value)))
    if abs(value - round(value)) < 1e-9 and "." in text:
        return f"{value:.1f}"
    return f"{value:.6f}".rstrip("0").rstrip(".")


def cm_position_from_token(token: str) -> str | None:
    lower = token.lower()
    match = re.fullmatch(r"(\d+(?:\.\d+)?)\s*cm(?:s)?\d*", lower)
    if not match:
        return None
    number = normalize_number_text(match.group(1))
    return f"{number}cms"


def pzt_position_from_token(token: str) -> tuple[str, bool] | None:
    lower = token.lower()
    match = re.fullmatch(r"(\d+)pzt", lower)
    if match:
        return f"pzt{int(match.group(1))}", False

    match = re.fullmatch(r"pzt(\d+)", lower)
    if match:
        digits = match.group(1)
        if len(digits) > 1:
            return f"pzt{int(digits[0])}", True
        return f"pzt{int(digits)}", False
    return None


def collect_position_candidates(tokens: list[str]) -> tuple[list[str], list[tuple[str, bool]]]:
    cm_candidates: list[str] = []
    pzt_candidates: list[tuple[str, bool]] = []
    for token in tokens:
        cm_value = cm_position_from_token(token)
        if cm_value:
            cm_candidates.append(cm_value)
            continue
        pzt_value = pzt_position_from_token(token)
        if pzt_value:
            pzt_candidates.append(pzt_value)
    return cm_candidates, pzt_candidates


def parse_position(stem_tokens: list[str], parent_tokens: list[str], relative_tokens: list[str]) -> tuple[str, list[str]]:
    warnings: list[str] = []
    stem_cm, stem_pzt = collect_position_candidates(stem_tokens)
    parent_cm, parent_pzt = collect_position_candidates(parent_tokens)
    rel_cm, rel_pzt = collect_position_candidates(relative_tokens)

    if stem_cm:
        return stem_cm[0], warnings
    if stem_pzt:
        non_ambiguous = [value for value, ambiguous in stem_pzt if not ambiguous]
        if non_ambiguous:
            return non_ambiguous[0], warnings
        if parent_pzt:
            warnings.append("position_pzt_suffix_normalized")
            return parent_pzt[0][0], warnings
        warnings.append("position_pzt_suffix_normalized")
        return stem_pzt[0][0], warnings
    if parent_cm:
        return parent_cm[0], warnings
    if parent_pzt:
        return parent_pzt[0][0], warnings
    if rel_cm:
        return rel_cm[0], warnings
    if rel_pzt:
        return rel_pzt[0][0], warnings
    return "unknown", warnings


def parse_take_id(tokens: list[str], speaker_take: str | None) -> str:
    if speaker_take:
        return speaker_take
    if not tokens:
        return "unknown"

    last = tokens[-1]
    if re.fullmatch(r"\d+", last):
        return last
    match = TRAILING_DIGITS_RE.fullmatch(last)
    if match and match.group(2):
        prefix = match.group(1).lower()
        if prefix and any(key in prefix for key in ["chirp", "sweep", "silence", "slience", "vpp", "pzt"]):
            return match.group(2)[-1] if prefix.endswith("pzt") is False and prefix.startswith("pzt") else match.group(2)[-1]
    return "unknown"


def apply_inferred_voice_rules(
    stem: str,
    parent_folder: str,
    data_type: str,
    speaker_id: str,
    take_id: str,
    metadata_cfg: dict[str, Any],
) -> tuple[str, str, str]:
    for rule in metadata_cfg.get("inferred_voice_rules", []):
        rule_parent = str(rule.get("parent_folder", "")).lower()
        if rule_parent and rule_parent != parent_folder.lower():
            continue

        pattern = rule.get("filename_regex")
        if not pattern:
            continue
        match = re.fullmatch(str(pattern), stem, flags=re.I)
        if not match:
            continue

        inferred_speaker = str(rule.get("speaker_id", "unknown")).lower()
        inferred_take = match.groupdict().get("take_id") or match.groupdict().get("take") or take_id
        return "voice", inferred_speaker, inferred_take
    return data_type, speaker_id, take_id


def parse_metadata(csv_path: Path, data_root: Path, config: dict[str, Any]) -> dict[str, Any]:
    rel_path = csv_path.relative_to(data_root)
    file_name = csv_path.name
    parent_folder = csv_path.parent.name
    concrete_group = rel_path.parts[0] if len(rel_path.parts) > 1 else parent_folder
    stem = csv_path.stem

    stem_tokens = split_tokens(stem)
    parent_tokens = split_tokens(parent_folder)
    relative_tokens = split_tokens(str(rel_path).replace("\\", " ").replace("/", " "))
    path_tokens = relative_tokens

    metadata_cfg = config["metadata"]
    speaker_id, speaker_take = detect_speaker(
        stem_tokens,
        path_tokens,
        metadata_cfg["voice_speaker_patterns"],
    )

    classification_text = f"{stem} {rel_path}".replace("_", " ")
    if any(keyword_in_text(classification_text, key) for key in metadata_cfg["chirp_keywords"]):
        data_type = "chirp"
    elif any(keyword_in_text(classification_text, key) for key in metadata_cfg["silence_keywords"]):
        data_type = "silence"
    elif speaker_id != "unknown":
        data_type = "voice"
    else:
        data_type = "unknown"

    carrier_khz, carrier_index = parse_carrier_khz(stem_tokens, stem)
    level_db = parse_level_db(stem_tokens, carrier_index)
    position_raw, position_warnings = parse_position(stem_tokens, parent_tokens, relative_tokens)
    take_id = parse_take_id(stem_tokens, speaker_take)
    data_type, speaker_id, take_id = apply_inferred_voice_rules(
        stem,
        parent_folder,
        data_type,
        speaker_id,
        take_id,
        metadata_cfg,
    )

    warnings: list[str] = []
    warnings.extend(position_warnings)
    if data_type == "unknown":
        warnings.append("unknown_data_type")
    if is_missing(carrier_khz):
        warnings.append("filename_parse_missing_carrier")
    if is_missing(position_raw):
        warnings.append("filename_parse_missing_position")
    if data_type == "voice":
        if speaker_id == "unknown":
            warnings.append("filename_parse_missing_speaker")
        if is_missing(level_db):
            warnings.append("filename_parse_missing_level")
        if is_missing(take_id):
            warnings.append("filename_parse_missing_take")
    elif data_type in {"chirp", "silence"} and is_missing(level_db):
        warnings.append("filename_parse_missing_level")

    carrier_nominal_hz = "NaN"
    if not is_missing(carrier_khz):
        carrier_nominal_hz = f"{float(carrier_khz) * 1000.0:.6f}".rstrip("0").rstrip(".")

    return {
        "raw_csv_path": str(csv_path),
        "relative_path": str(rel_path),
        "file_name": file_name,
        "parent_folder": parent_folder,
        "concrete_group": concrete_group,
        "carrier_khz_from_name": carrier_khz,
        "carrier_nominal_hz": carrier_nominal_hz,
        "level_db": level_db,
        "position_raw": position_raw,
        "speaker_id": speaker_id if data_type == "voice" else "unknown",
        "take_id": take_id,
        "data_type": data_type,
        "metadata_warning": ";".join(warnings),
        "parse_hint": safe_id_part(stem),
    }
