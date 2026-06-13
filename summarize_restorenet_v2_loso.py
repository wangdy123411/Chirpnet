from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from src.utils.report_writer import markdown_table, now_text, write_text


DEFAULT_ROOT = Path("D:/Data/RealWorld/6-05 新声音数据集/WAVS/Experiments")
EXPERIMENTS = [
    ("20cm", DEFAULT_ROOT / "H1_RestoreNet_v2_loso_20cm"),
    ("25cm", DEFAULT_ROOT / "H1_RestoreNet_v2_loso_25cm"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize 20cm/25cm H1_RestoreNet_v2 LOSO experiments.")
    parser.add_argument("--experiments-root", default=str(DEFAULT_ROOT), help="WAVS/Experiments root.")
    parser.add_argument("--output-dir", default=str(DEFAULT_ROOT / "H1_RestoreNet_v2_loso_summary"))
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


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


def experiment_summary(label: str, exp_dir: Path) -> dict[str, Any]:
    metrics = by_method(read_csv(exp_dir / "metrics" / "baseline_comparison.csv"))
    asr = by_method(read_csv(exp_dir / "metrics" / "asr_summary.csv"))
    split_scene = read_csv(exp_dir / "metrics" / "metrics_by_split_scene.csv")
    test_scene = next((row.get("scene_id", "") for row in split_scene if row.get("split") == "test"), "")
    old = metrics.get("Old_H1_UNet_Baseline", {})
    v2 = metrics.get("H1_RestoreNet_v2", {})
    h1 = metrics.get("H1_mag", {})
    old_asr = asr.get("Old_H1_UNet_Baseline", {})
    v2_asr = asr.get("H1_RestoreNet_v2", {})
    return {
        "label": label,
        "experiment_dir": str(exp_dir),
        "test_scene": test_scene,
        "old_mel_cosine": fnum(old.get("mel_cosine")),
        "v2_mel_cosine": fnum(v2.get("mel_cosine")),
        "v2_minus_old_mel_cosine": fnum(v2.get("mel_cosine")) - fnum(old.get("mel_cosine")),
        "h1_mel_cosine": fnum(h1.get("mel_cosine")),
        "old_corr_envelope": fnum(old.get("corr_envelope")),
        "v2_corr_envelope": fnum(v2.get("corr_envelope")),
        "v2_minus_old_corr_envelope": fnum(v2.get("corr_envelope")) - fnum(old.get("corr_envelope")),
        "old_lsd": fnum(old.get("lsd")),
        "v2_lsd": fnum(v2.get("lsd")),
        "v2_minus_old_lsd": fnum(v2.get("lsd")) - fnum(old.get("lsd")),
        "old_si_sdr": fnum(old.get("si_sdr")),
        "v2_si_sdr": fnum(v2.get("si_sdr")),
        "v2_minus_old_si_sdr": fnum(v2.get("si_sdr")) - fnum(old.get("si_sdr")),
        "old_mic_ref_asr_wer": fnum(old_asr.get("mean_wer")),
        "v2_mic_ref_asr_wer": fnum(v2_asr.get("mean_wer")),
        "v2_minus_old_mic_ref_asr_wer": fnum(v2_asr.get("mean_wer")) - fnum(old_asr.get("mean_wer")),
        "old_mic_ref_asr_cer": fnum(old_asr.get("mean_cer")),
        "v2_mic_ref_asr_cer": fnum(v2_asr.get("mean_cer")),
        "v2_minus_old_mic_ref_asr_cer": fnum(v2_asr.get("mean_cer")) - fnum(old_asr.get("mean_cer")),
    }


def save_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys()) if rows else ["label"]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def plot_bar(path: Path, rows: list[dict[str, Any]], metric_old: str, metric_v2: str, ylabel: str) -> None:
    labels = [row["label"] for row in rows]
    x = range(len(labels))
    fig, ax = plt.subplots(figsize=(7, 4.5), constrained_layout=True)
    ax.bar([i - 0.18 for i in x], [row[metric_old] for row in rows], 0.36, label="Old_H1_UNet_Baseline")
    ax.bar([i + 0.18 for i in x], [row[metric_v2] for row in rows], 0.36, label="H1_RestoreNet_v2")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_ylabel(ylabel)
    ax.legend()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_delta(path: Path, rows: list[dict[str, Any]], metric: str, ylabel: str) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5), constrained_layout=True)
    ax.bar([row["label"] for row in rows], [row[metric] for row in rows])
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_ylabel(ylabel)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def make_visuals(out_dir: Path, rows: list[dict[str, Any]]) -> None:
    visual_dir = out_dir / "visuals"
    visual_dir.mkdir(parents=True, exist_ok=True)
    plot_bar(visual_dir / "v2_vs_old_unet_mel_cosine.png", rows, "old_mel_cosine", "v2_mel_cosine", "mel_cosine")
    plot_bar(visual_dir / "v2_vs_old_unet_corr_envelope.png", rows, "old_corr_envelope", "v2_corr_envelope", "corr_envelope")
    plot_bar(visual_dir / "v2_vs_old_unet_lsd.png", rows, "old_lsd", "v2_lsd", "lsd")
    plot_bar(visual_dir / "v2_vs_old_unet_mic_ref_asr_cer.png", rows, "old_mic_ref_asr_cer", "v2_mic_ref_asr_cer", "mic_ref_asr_cer")
    plot_delta(visual_dir / "v2_minus_old_mic_ref_asr_cer_by_scene.png", rows, "v2_minus_old_mic_ref_asr_cer", "CER delta")
    plot_delta(visual_dir / "v2_minus_old_mel_cosine_by_scene.png", rows, "v2_minus_old_mel_cosine", "mel_cosine delta")


def write_report(out_dir: Path, rows: list[dict[str, Any]]) -> None:
    table = markdown_table(
        [
            "label",
            "test_scene",
            "old_mel",
            "v2_mel",
            "delta_mel",
            "old_corr",
            "v2_corr",
            "delta_corr",
            "old_lsd",
            "v2_lsd",
            "delta_lsd",
            "old_cer",
            "v2_cer",
            "delta_cer",
            "old_wer",
            "v2_wer",
            "delta_wer",
        ],
        [
            [
                row["label"],
                row["test_scene"],
                fmt(row["old_mel_cosine"]),
                fmt(row["v2_mel_cosine"]),
                fmt(row["v2_minus_old_mel_cosine"]),
                fmt(row["old_corr_envelope"]),
                fmt(row["v2_corr_envelope"]),
                fmt(row["v2_minus_old_corr_envelope"]),
                fmt(row["old_lsd"]),
                fmt(row["v2_lsd"]),
                fmt(row["v2_minus_old_lsd"]),
                fmt(row["old_mic_ref_asr_cer"]),
                fmt(row["v2_mic_ref_asr_cer"]),
                fmt(row["v2_minus_old_mic_ref_asr_cer"]),
                fmt(row["old_mic_ref_asr_wer"]),
                fmt(row["v2_mic_ref_asr_wer"]),
                fmt(row["v2_minus_old_mic_ref_asr_wer"]),
            ]
            for row in rows
        ],
    )
    completed = [row for row in rows if math.isfinite(row["v2_mel_cosine"])]
    better_mel = sum(1 for row in completed if row["v2_minus_old_mel_cosine"] > 0)
    better_cer = sum(1 for row in completed if row["v2_minus_old_mic_ref_asr_cer"] < 0)
    text = f"""# H1_RestoreNet_v2 no-chirp 20cm/25cm LOSO 汇总报告

报告时间：{now_text()}

## 1. 汇总表

{table}

## 2. 初步判断

已完成可读实验数：{len(completed)} / {len(rows)}。

mel_cosine 优于旧 H1 U-Net 的场景数：{better_mel}。

Mic-ref ASR CER 低于旧 H1 U-Net 的场景数：{better_cer}。

若 20cm 与 25cm 都在 mel/corr/SI-SDR 上稳定优于旧 U-Net，且 CER/WER 没有明显反向恶化，就可以把 H1_RestoreNet_v2 作为后续 Chirp Late-FiLM 的 no-chirp 主干。若声学指标提升但 ASR consistency 变差，需要优先人工试听对应 worst case。
"""
    write_text(out_dir / "reports" / "restorenet_v2_loso_summary_zh.md", text)


def main() -> None:
    args = parse_args()
    root = Path(args.experiments_root)
    exp_pairs = [
        ("20cm", root / "H1_RestoreNet_v2_loso_20cm"),
        ("25cm", root / "H1_RestoreNet_v2_loso_25cm"),
    ]
    rows = [experiment_summary(label, exp_dir) for label, exp_dir in exp_pairs]
    out_dir = Path(args.output_dir)
    save_csv(out_dir / "metrics" / "restorenet_v2_loso_summary.csv", rows)
    make_visuals(out_dir, rows)
    write_report(out_dir, rows)
    print(f"summary report: {out_dir / 'reports' / 'restorenet_v2_loso_summary_zh.md'}")


if __name__ == "__main__":
    main()
