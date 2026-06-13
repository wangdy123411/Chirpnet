from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from src.utils.report_writer import markdown_table, now_text, write_text


DEFAULT_ROOT = Path("D:/Data/RealWorld/6-05 新声音数据集/WAVS/Experiments")
METRICS = ["mel_cosine", "corr_envelope", "lsd", "si_sdr", "waveform_l1"]
METHODS = [
    "H1_mag",
    "Hilbert",
    "Old_H1_UNet_Baseline",
    "H1_RestoreNet_v2_original",
    "H1_RestoreNet_v2_stable",
    "H1_RestoreNet_v2_ChirpAdapter",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize 20cm/25cm H1_RestoreNet_v2_ChirpAdapter LOSO experiments.")
    parser.add_argument("--experiments-root", default=str(DEFAULT_ROOT))
    parser.add_argument("--output-dir", default=str(DEFAULT_ROOT / "H1_RestoreNet_v2_ChirpAdapter_loso_summary"))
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


def fnum(value: Any) -> float:
    try:
        number = float(value)
    except Exception:
        return float("nan")
    return number if math.isfinite(number) else float("nan")


def fmt(value: Any, digits: int = 4) -> str:
    number = fnum(value)
    if not math.isfinite(number):
        return "NaN"
    return f"{number:.{digits}f}"


def by_method(rows: list[dict[str, str]]) -> dict[str, dict[str, str]]:
    return {row.get("method", ""): row for row in rows}


def experiment_dir(root: Path, label: str) -> Path:
    return root / f"H1_RestoreNet_v2_ChirpAdapter_loso_{label}"


def experiment_rows(label: str, exp_dir: Path) -> list[dict[str, Any]]:
    comparison = by_method(read_csv(exp_dir / "metrics" / "baseline_comparison.csv"))
    split_scene = read_csv(exp_dir / "metrics" / "metrics_by_split_scene.csv")
    asr = by_method([row for row in read_csv(exp_dir / "metrics" / "asr_summary_filtered.csv") if row.get("scope") == "valid_reference_only"])
    test_scene = next((row.get("scene_id", "") for row in split_scene if row.get("split") == "test"), "")
    out = []
    for method in METHODS:
        metric = comparison.get(method, {})
        asr_row = asr.get(method, {})
        row = {
            "label": label,
            "experiment_dir": str(exp_dir),
            "test_scene": test_scene,
            "method": method,
            "count": metric.get("count", ""),
            "valid_asr_count": asr_row.get("valid_reference_count", ""),
            "valid_mean_wer": fnum(asr_row.get("mean_wer")),
            "valid_mean_cer": fnum(asr_row.get("mean_cer")),
        }
        for metric_name in METRICS:
            row[metric_name] = fnum(metric.get(metric_name))
        out.append(row)
    return out


def delta_rows(rows: list[dict[str, Any]], reference_method: str) -> list[dict[str, Any]]:
    grouped: dict[str, dict[str, dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(row["label"], {})[row["method"]] = row
    out = []
    for label, methods in grouped.items():
        adapter = methods.get("H1_RestoreNet_v2_ChirpAdapter", {})
        reference = methods.get(reference_method, {})
        row = {
            "label": label,
            "test_scene": adapter.get("test_scene", ""),
            "reference_method": reference_method,
        }
        for metric in METRICS:
            row[f"adapter_{metric}"] = adapter.get(metric, float("nan"))
            row[f"reference_{metric}"] = reference.get(metric, float("nan"))
            row[f"delta_{metric}"] = fnum(adapter.get(metric)) - fnum(reference.get(metric))
        row["adapter_valid_mean_wer"] = adapter.get("valid_mean_wer", float("nan"))
        row["reference_valid_mean_wer"] = reference.get("valid_mean_wer", float("nan"))
        row["delta_valid_mean_wer"] = fnum(adapter.get("valid_mean_wer")) - fnum(reference.get("valid_mean_wer"))
        row["adapter_valid_mean_cer"] = adapter.get("valid_mean_cer", float("nan"))
        row["reference_valid_mean_cer"] = reference.get("valid_mean_cer", float("nan"))
        row["delta_valid_mean_cer"] = fnum(adapter.get("valid_mean_cer")) - fnum(reference.get("valid_mean_cer"))
        out.append(row)
    return out


def make_visuals(out_dir: Path, rows: list[dict[str, Any]]) -> None:
    visual_dir = out_dir / "visuals"
    visual_dir.mkdir(parents=True, exist_ok=True)
    for filename, methods, title in [
        ("adapter_vs_original_v2_metrics.png", ["H1_RestoreNet_v2_original", "H1_RestoreNet_v2_ChirpAdapter"], "Adapter vs original V2"),
        ("adapter_vs_old_unet_metrics.png", ["Old_H1_UNet_Baseline", "H1_RestoreNet_v2_ChirpAdapter"], "Adapter vs old U-Net"),
    ]:
        labels = sorted({row["label"] for row in rows})
        x = np.arange(len(labels))
        fig, axes = plt.subplots(2, 3, figsize=(13, 7), constrained_layout=True)
        for ax, metric in zip(axes.reshape(-1), METRICS):
            width = 0.35
            for idx, method in enumerate(methods):
                values = [
                    next((row[metric] for row in rows if row["label"] == label and row["method"] == method), float("nan"))
                    for label in labels
                ]
                ax.bar(x + (idx - 0.5) * width, values, width, label=method)
            ax.set_title(metric)
            ax.set_xticks(x)
            ax.set_xticklabels(labels)
        axes.reshape(-1)[-1].axis("off")
        axes.reshape(-1)[0].legend(fontsize=8)
        fig.suptitle(title)
        fig.savefig(visual_dir / filename, dpi=150)
        plt.close(fig)


def write_report(out_dir: Path, rows: list[dict[str, Any]], deltas_old: list[dict[str, Any]], deltas_original: list[dict[str, Any]], deltas_stable: list[dict[str, Any]]) -> None:
    summary_table = markdown_table(
        ["label", "test_scene", "method", "count", *METRICS, "valid_wer", "valid_cer"],
        [
            [
                row["label"],
                row["test_scene"],
                row["method"],
                row["count"],
                *[fmt(row[metric], 6 if metric == "waveform_l1" else 4) for metric in METRICS],
                fmt(row["valid_mean_wer"]),
                fmt(row["valid_mean_cer"]),
            ]
            for row in rows
        ],
    )
    delta_table = markdown_table(
        ["label", "reference", "delta_mel", "delta_corr", "delta_lsd", "delta_si_sdr", "delta_l1", "delta_valid_wer", "delta_valid_cer"],
        [
            [
                row["label"],
                row["reference_method"],
                fmt(row["delta_mel_cosine"]),
                fmt(row["delta_corr_envelope"]),
                fmt(row["delta_lsd"]),
                fmt(row["delta_si_sdr"]),
                fmt(row["delta_waveform_l1"], 6),
                fmt(row["delta_valid_mean_wer"]),
                fmt(row["delta_valid_mean_cer"]),
            ]
            for row in [*deltas_old, *deltas_original, *deltas_stable]
        ],
    )
    text = f"""# H1_RestoreNet_v2_ChirpAdapter LOSO 汇总报告

报告时间：{now_text()}

## 1. 总体指标

{summary_table}

## 2. Adapter 相对参考方法的 delta

正负方向说明：mel/corr/SI-SDR 越高越好；LSD/waveform_l1/WER/CER 越低越好。

{delta_table}

## 3. 初步判断

如果 25cm 的 Adapter 相对 Old U-Net 至少 3 个核心声学指标改善，并且 20cm 相对 original V2 没有明显整体退化，就说明 chirp fingerprint 的轻量 scene compensation 值得继续。stable V2 只作为对照，不作为本分支 backbone。
"""
    write_text(out_dir / "reports" / "chirp_adapter_loso_summary_zh.md", text)


def main() -> None:
    args = parse_args()
    root = Path(args.experiments_root)
    out_dir = Path(args.output_dir)
    rows: list[dict[str, Any]] = []
    for label in ("25cm", "20cm"):
        rows.extend(experiment_rows(label, experiment_dir(root, label)))
    fields = ["label", "experiment_dir", "test_scene", "method", "count", *METRICS, "valid_asr_count", "valid_mean_wer", "valid_mean_cer"]
    write_csv(out_dir / "metrics" / "chirp_adapter_vs_all_methods.csv", rows, fields)
    deltas_old = delta_rows(rows, "Old_H1_UNet_Baseline")
    deltas_original = delta_rows(rows, "H1_RestoreNet_v2_original")
    deltas_stable = delta_rows(rows, "H1_RestoreNet_v2_stable")
    delta_fields = ["label", "test_scene", "reference_method"]
    for metric in METRICS:
        delta_fields.extend([f"adapter_{metric}", f"reference_{metric}", f"delta_{metric}"])
    delta_fields.extend(["adapter_valid_mean_wer", "reference_valid_mean_wer", "delta_valid_mean_wer", "adapter_valid_mean_cer", "reference_valid_mean_cer", "delta_valid_mean_cer"])
    write_csv(out_dir / "metrics" / "chirp_adapter_vs_old_unet.csv", deltas_old, delta_fields)
    write_csv(out_dir / "metrics" / "chirp_adapter_vs_original_v2.csv", deltas_original, delta_fields)
    write_csv(out_dir / "metrics" / "chirp_adapter_vs_stable_v2.csv", deltas_stable, delta_fields)
    make_visuals(out_dir, rows)
    write_report(out_dir, rows, deltas_old, deltas_original, deltas_stable)
    print(f"summary report: {out_dir / 'reports' / 'chirp_adapter_loso_summary_zh.md'}")


if __name__ == "__main__":
    main()
