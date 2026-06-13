from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import torch

from src.evaluation.baseline_compare import write_csv
from src.utils.report_writer import markdown_table, now_text, write_text


METRICS = ["mel_cosine", "corr_envelope", "lsd", "si_sdr", "waveform_l1"]
METHODS = {
    "h1_mag": "H1_mag",
    "baseline": "H1_UNet_Baseline_no_chirp",
    "concat": "H1_UNet_ChirpConcat",
}


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def as_float(value: Any) -> float:
    try:
        number = float(value)
    except Exception:
        return float("nan")
    return number if math.isfinite(number) else float("nan")


def fmt(value: Any, decimals: int = 4) -> str:
    number = as_float(value)
    if not math.isfinite(number):
        return "NaN"
    return f"{number:.{decimals}f}"


def first_existing(paths: list[Path]) -> Path | None:
    for path in paths:
        if path.exists():
            return path
    return None


def infer_test_scene(exp_dir: Path) -> str:
    metrics_path = first_existing(
        [
            exp_dir / "metrics" / "test_metrics.csv",
            exp_dir / "metrics" / "metrics_by_split_scene.csv",
        ]
    )
    if metrics_path is None:
        return exp_dir.name
    rows = read_rows(metrics_path)
    scenes = sorted({row.get("scene_id", "") for row in rows if row.get("scene_id")})
    if scenes:
        return ", ".join(scenes)
    return exp_dir.name


def checkpoint_summary(exp_dir: Path) -> tuple[Any, float]:
    ckpt_path = exp_dir / "checkpoints" / "best.pt"
    if not ckpt_path.exists():
        return "NaN", float("nan")
    checkpoint = torch.load(ckpt_path, map_location="cpu")
    return checkpoint.get("best_epoch", checkpoint.get("epoch", "NaN")), as_float(
        checkpoint.get("best_val", checkpoint.get("best_metric", float("nan")))
    )


def method_row(rows: list[dict[str, str]], method: str) -> dict[str, str]:
    for row in rows:
        if row.get("method") == method:
            return row
    return {}


def experiment_summary(exp_dir: Path, label: str | None = None) -> dict[str, Any]:
    comparison_path = exp_dir / "metrics" / "chirp_concat_vs_baseline.csv"
    if not comparison_path.exists():
        raise FileNotFoundError(f"Missing comparison file: {comparison_path}")
    rows = read_rows(comparison_path)
    h1 = method_row(rows, METHODS["h1_mag"])
    baseline = method_row(rows, METHODS["baseline"])
    concat = method_row(rows, METHODS["concat"])
    best_epoch, best_val = checkpoint_summary(exp_dir)

    record: dict[str, Any] = {
        "experiment": exp_dir.name,
        "test_scene": label or infer_test_scene(exp_dir),
        "best_epoch": best_epoch,
        "best_val_loss": best_val,
    }
    for metric in METRICS:
        record[f"h1_mag_{metric}"] = as_float(h1.get(metric))
        record[f"baseline_{metric}"] = as_float(baseline.get(metric))
        record[f"chirp_concat_{metric}"] = as_float(concat.get(metric))
        record[f"concat_minus_h1_mag_{metric}"] = record[f"chirp_concat_{metric}"] - record[f"h1_mag_{metric}"]
        record[f"concat_minus_baseline_{metric}"] = (
            record[f"chirp_concat_{metric}"] - record[f"baseline_{metric}"]
        )

    mel_delta = record["concat_minus_baseline_mel_cosine"]
    corr_delta = record["concat_minus_baseline_corr_envelope"]
    lsd_delta = record["concat_minus_baseline_lsd"]
    if math.isfinite(mel_delta) and math.isfinite(corr_delta) and math.isfinite(lsd_delta):
        if mel_delta > 0 and corr_delta > 0 and lsd_delta < 0:
            conclusion = "优于 no-chirp baseline"
        elif mel_delta >= -0.02 and lsd_delta <= 1.5:
            conclusion = "接近 no-chirp baseline"
        else:
            conclusion = "弱于 no-chirp baseline"
    else:
        conclusion = "指标不完整"
    record["conclusion"] = conclusion
    return record


def plot_metric(rows: list[dict[str, Any]], metric: str, output_path: Path, higher_is_better: bool) -> None:
    labels = [row["test_scene"] for row in rows]
    series = [
        ("H1_mag", [row[f"h1_mag_{metric}"] for row in rows], "#8aa0b8"),
        ("No-chirp baseline", [row[f"baseline_{metric}"] for row in rows], "#64a36f"),
        ("ChirpConcat", [row[f"chirp_concat_{metric}"] for row in rows], "#c46f5f"),
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(max(9, len(labels) * 2.8), 5.2), constrained_layout=True)
    width = 0.24
    x = list(range(len(labels)))
    for idx, (name, values, color) in enumerate(series):
        offsets = [pos + (idx - 1) * width for pos in x]
        ax.bar(offsets, values, width=width, label=name, color=color)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel(metric)
    direction = "higher is better" if higher_is_better else "lower is better"
    ax.set_title(f"ChirpConcat vs baseline: {metric} ({direction})")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def write_summary(rows: list[dict[str, Any]], output_dir: Path) -> None:
    metrics_dir = output_dir / "metrics"
    reports_dir = output_dir / "reports"
    visuals_dir = output_dir / "visuals"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    visuals_dir.mkdir(parents=True, exist_ok=True)

    fields = [
        "experiment",
        "test_scene",
        "h1_mag_mel_cosine",
        "baseline_mel_cosine",
        "chirp_concat_mel_cosine",
        "concat_minus_baseline_mel_cosine",
        "h1_mag_corr_envelope",
        "baseline_corr_envelope",
        "chirp_concat_corr_envelope",
        "concat_minus_baseline_corr_envelope",
        "h1_mag_lsd",
        "baseline_lsd",
        "chirp_concat_lsd",
        "concat_minus_baseline_lsd",
        "h1_mag_si_sdr",
        "baseline_si_sdr",
        "chirp_concat_si_sdr",
        "concat_minus_baseline_si_sdr",
        "h1_mag_waveform_l1",
        "baseline_waveform_l1",
        "chirp_concat_waveform_l1",
        "concat_minus_baseline_waveform_l1",
        "best_epoch",
        "best_val_loss",
        "conclusion",
    ]
    write_csv(metrics_dir / "chirp_concat_loso_summary.csv", rows, fields)

    plot_metric(rows, "mel_cosine", visuals_dir / "chirp_concat_vs_baseline_mel.png", True)
    plot_metric(rows, "corr_envelope", visuals_dir / "chirp_concat_vs_baseline_corr.png", True)
    plot_metric(rows, "lsd", visuals_dir / "chirp_concat_vs_baseline_lsd.png", False)

    table_rows = [
        [
            row["test_scene"],
            fmt(row["h1_mag_mel_cosine"]),
            fmt(row["baseline_mel_cosine"]),
            fmt(row["chirp_concat_mel_cosine"]),
            fmt(row["concat_minus_baseline_mel_cosine"]),
            fmt(row["h1_mag_corr_envelope"]),
            fmt(row["baseline_corr_envelope"]),
            fmt(row["chirp_concat_corr_envelope"]),
            fmt(row["concat_minus_baseline_corr_envelope"]),
            fmt(row["h1_mag_lsd"]),
            fmt(row["baseline_lsd"]),
            fmt(row["chirp_concat_lsd"]),
            fmt(row["concat_minus_baseline_lsd"]),
            row["best_epoch"],
            fmt(row["best_val_loss"], 6),
            row["conclusion"],
        ]
        for row in rows
    ]

    best_vs_h1 = max(rows, key=lambda row: row["concat_minus_h1_mag_mel_cosine"]) if rows else None
    best_vs_baseline = max(rows, key=lambda row: row["concat_minus_baseline_mel_cosine"]) if rows else None
    weakest = min(rows, key=lambda row: row["chirp_concat_mel_cosine"]) if rows else None
    improved_baseline_count = sum(
        1
        for row in rows
        if row["concat_minus_baseline_mel_cosine"] > 0
        and row["concat_minus_baseline_corr_envelope"] > 0
        and row["concat_minus_baseline_lsd"] < 0
    )

    report = f"""# H1 U-Net + Chirp Concat LOSO 汇总报告

生成时间：{now_text()}

## 1. 实验范围

本汇总只比较已经完成的 ChirpConcat 场景泛化实验。ChirpConcat 使用每个 scene 的 chirp fingerprint `[2, 256]` 作为校准条件，训练 voice 样本时不把测试 scene 的 voice 放入训练集；测试 scene 的 chirp 作为 calibration-assisted LOSO 条件使用。

## 2. 20cm / 25cm 指标汇总

{markdown_table(
        [
            "test_scene",
            "H1_mag mel",
            "no-chirp mel",
            "concat mel",
            "concat-no-chirp mel",
            "H1_mag corr",
            "no-chirp corr",
            "concat corr",
            "concat-no-chirp corr",
            "H1_mag lsd",
            "no-chirp lsd",
            "concat lsd",
            "concat-no-chirp lsd",
            "best_epoch",
            "best_val_loss",
            "判断",
        ],
        table_rows,
    )}

## 3. 自动观察

1. 相比原始 H1_mag，ChirpConcat 在两个场景都应重点看 mel、corr、LSD 是否整体改善；这表示模型确实学到了语音恢复而不是只复制输入。
2. 相比 no-chirp baseline，ChirpConcat 的增益是判断 chirp fingerprint 是否已经有效注入的关键。如果 mel/corr 没有超过 baseline，但 SI-SDR 或 waveform_l1 更好，说明它可能更保守、更贴近波形幅度，但感知谱结构还没有完全超过无条件模型。
3. 当前最弱的 ChirpConcat test scene：{weakest["test_scene"] if weakest else "unknown"}。
4. 相对 H1_mag mel 提升最大的场景：{best_vs_h1["test_scene"] if best_vs_h1 else "unknown"}。
5. 相对 no-chirp baseline mel 最接近或最好的场景：{best_vs_baseline["test_scene"] if best_vs_baseline else "unknown"}。

## 4. 初步结论

在 {len(rows)} 个已完成 LOSO 场景中，有 {improved_baseline_count} 个场景在 mel、corr、LSD 三个核心指标上同时优于 no-chirp baseline。若 ChirpConcat 主要稳定优于 H1_mag 但没有稳定超过 no-chirp baseline，建议下一步进入 FiLM / 条件归一化版本，而不是继续只用 bottleneck concat。

## 5. 输出文件

- 合并指标：`{metrics_dir / "chirp_concat_loso_summary.csv"}`
- mel 对比图：`{visuals_dir / "chirp_concat_vs_baseline_mel.png"}`
- corr 对比图：`{visuals_dir / "chirp_concat_vs_baseline_corr.png"}`
- LSD 对比图：`{visuals_dir / "chirp_concat_vs_baseline_lsd.png"}`
"""
    write_text(reports_dir / "chirp_concat_loso_summary_zh.md", report)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize H1 U-Net ChirpConcat LOSO experiments.")
    parser.add_argument("--experiments", nargs="+", required=True, help="Experiment directories to summarize.")
    parser.add_argument("--labels", nargs="*", default=None, help="Optional labels matching experiments.")
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    exp_dirs = [Path(path) for path in args.experiments]
    labels = args.labels or [None] * len(exp_dirs)
    if len(labels) != len(exp_dirs):
        raise ValueError("--labels length must match --experiments length")
    rows = [experiment_summary(exp_dir, label) for exp_dir, label in zip(exp_dirs, labels)]
    write_summary(rows, Path(args.output_dir))
    print(Path(args.output_dir) / "reports" / "chirp_concat_loso_summary_zh.md")


if __name__ == "__main__":
    main()
