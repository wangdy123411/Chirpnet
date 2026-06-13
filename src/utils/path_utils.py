from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import yaml


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle) or {}
    cfg["_config_path"] = str(config_path)
    return cfg


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def dataset_root(cfg: dict[str, Any]) -> Path:
    return Path(cfg["dataset"]["dataset_root"])


def output_root_from_dataset(cfg: dict[str, Any]) -> Path:
    return dataset_root(cfg).parents[1]


def experiment_root(cfg: dict[str, Any]) -> Path:
    return Path(cfg["experiment"]["output_dir"])


def experiment_paths(cfg: dict[str, Any]) -> dict[str, Path]:
    root = experiment_root(cfg)
    report_name = str(cfg.get("report", {}).get("filename", "baseline_train_report_zh.md"))
    return {
        "root": root,
        "checkpoints": root / "checkpoints",
        "best": root / "checkpoints" / "best.pt",
        "last": root / "checkpoints" / "last.pt",
        "logs": root / "logs",
        "train_log": root / "logs" / "train_log.csv",
        "metrics_epoch": root / "logs" / "metrics_epoch.csv",
        "metrics": root / "metrics",
        "train_metrics": root / "metrics" / "train_metrics.csv",
        "val_metrics": root / "metrics" / "val_metrics.csv",
        "test_metrics": root / "metrics" / "test_metrics.csv",
        "metrics_by_split": root / "metrics" / "metrics_by_split.csv",
        "metrics_by_split_scene": root / "metrics" / "metrics_by_split_scene.csv",
        "metrics_by_split_speaker": root / "metrics" / "metrics_by_split_speaker.csv",
        "metrics_by_scene": root / "metrics" / "metrics_by_scene.csv",
        "metrics_by_speaker": root / "metrics" / "metrics_by_speaker.csv",
        "baseline_comparison": root / "metrics" / "baseline_comparison.csv",
        "predictions": root / "predictions",
        "prediction_wav": root / "predictions" / "wav",
        "prediction_examples": root / "predictions" / "examples",
        "prediction_examples_by_split": root / "predictions" / "examples_by_split",
        "visuals": root / "visuals",
        "visual_summary": root / "visuals" / "summary",
        "visual_examples": root / "visuals" / "examples",
        "visual_examples_by_split": root / "visuals" / "examples_by_split",
        "reports": root / "reports",
        "report": root / "reports" / report_name,
        "config_used": root / "config_used.yaml",
    }


def ensure_experiment_dirs(paths: dict[str, Path]) -> None:
    for key in (
        "checkpoints",
        "logs",
        "metrics",
        "prediction_wav",
        "prediction_examples",
        "prediction_examples_by_split",
        "visual_summary",
        "visual_examples",
        "visual_examples_by_split",
        "reports",
    ):
        paths[key].mkdir(parents=True, exist_ok=True)


def overwrite_experiment_dir(cfg: dict[str, Any]) -> None:
    root = experiment_root(cfg).resolve()
    output_root = output_root_from_dataset(cfg).resolve()
    allowed = (output_root / "Experiments" / cfg["experiment"]["name"]).resolve()
    if root != allowed:
        raise RuntimeError(f"Refusing to overwrite unexpected experiment directory: {root}")
    if root.exists():
        shutil.rmtree(root)


def copy_config_used(cfg: dict[str, Any], dest: Path) -> None:
    src = Path(cfg.get("_config_path", ""))
    if src.exists():
        dest.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")


def safe_id(text: Any) -> str:
    value = "unknown" if text is None else str(text)
    out = []
    for ch in value.strip():
        if ch.isalnum() or ch in "._-":
            out.append(ch)
        else:
            out.append("_")
    safe = "".join(out).strip("._")
    while "__" in safe:
        safe = safe.replace("__", "_")
    return safe or "unknown"
