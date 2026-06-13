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
    "baseline": "NoChirpBaseline",
    "concat": "ChirpConcat",
    "film": "ChirpFiLM",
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


def method_row(rows: list[dict[str, str]], method: str) -> dict[str, str]:
    for row in rows:
        if row.get("method") == method:
            return row
    return {}


def checkpoint_summary(exp_dir: Path) -> tuple[Any, float]:
    ckpt_path = exp_dir / "checkpoints" / "best.pt"
    if not ckpt_path.exists():
        return "NaN", float("nan")
    checkpoint = torch.load(ckpt_path, map_location="cpu")
    return checkpoint.get("best_epoch", checkpoint.get("epoch", "NaN")), as_float(
        checkpoint.get("best_val", checkpoint.get("best_metric", float("nan")))
    )


def experiment_summary(exp_dir: Path, label: str | None = None) -> dict[str, Any]:
    comparison_path = exp_dir / "metrics" / "method_comparison.csv"
    if not comparison_path.exists():
        raise FileNotFoundError(f"Missing method comparison: {comparison_path}")
    rows = read_rows(comparison_path)
    h1 = method_row(rows, METHODS["h1_mag"])
    baseline = method_row(rows, METHODS["baseline"])
    concat = method_row(rows, METHODS["concat"])
    film = method_row(rows, METHODS["film"])
    best_epoch, best_val = checkpoint_summary(exp_dir)
    record: dict[str, Any] = {
        "experiment": exp_dir.name,
        "test_scene": label or exp_dir.name,
        "best_epoch": best_epoch,
        "best_val_loss": best_val,
    }
    for metric in METRICS:
        record[f"h1_mag_{metric}"] = as_float(h1.get(metric))
        record[f"baseline_{metric}"] = as_float(baseline.get(metric))
        record[f"concat_{metric}"] = as_float(concat.get(metric))
        record[f"film_{metric}"] = as_float(film.get(metric))
        record[f"film_minus_baseline_{metric}"] = record[f"film_{metric}"] - record[f"baseline_{metric}"]
        record[f"film_minus_concat_{metric}"] = record[f"film_{metric}"] - record[f"concat_{metric}"]

    mel_base = record["film_minus_baseline_mel_cosine"]
    mel_concat = record["film_minus_concat_mel_cosine"]
    corr_base = record["film_minus_baseline_corr_envelope"]
    lsd_base = record["film_minus_baseline_lsd"]
    if math.isfinite(mel_base) and math.isfinite(corr_base) and math.isfinite(lsd_base):
        if mel_base > 0 and corr_base > 0 and lsd_base < 0:
            conclusion = "优于 no-chirp baseline"
        elif mel_concat > 0:
            conclusion = "优于 concat，未稳定超过 baseline"
        elif mel_base >= -0.02:
            conclusion = "接近 no-chirp baseline"
        else:
            conclusion = "弱于 no-chirp baseline"
    else:
        conclusion = "指标不完整"
    record["conclusion"] = conclusion
    return record


def plot_metric(
    rows: list[dict[str, Any]],
    metric: str,
    output_path: Path,
    *,
    compare_to_concat: bool,
    higher_is_better: bool,
) -> None:
    labels = [row["test_scene"] for row in rows]
    series = [
        ("H1_mag", [row[f"h1_mag_{metric}"] for row in rows], "#8aa0b8"),
        ("No-chirp baseline", [row[f"baseline_{metric}"] for row in rows], "#64a36f"),
    ]
    if compare_to_concat:
        series.append(("ChirpConcat", [row[f"concat_{metric}"] for row in rows], "#c1735d"))
    series.append(("ChirpFiLM", [row[f"film_{metric}"] for row in rows], "#8a7fb2"))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(max(9, len(labels) * 3.0), 5.2), constrained_layout=True)
    width = min(0.2, 0.8 / len(series))
    x = list(range(len(labels)))
    for idx, (name, values, color) in enumerate(series):
        offsets = [pos + (idx - (len(series) - 1) / 2) * width for pos in x]
        ax.bar(offsets, values, width=width, label=name, color=color)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel(metric)
    direction = "higher is better" if higher_is_better else "lower is better"
    ax.set_title(f"ChirpFiLM comparison: {metric} ({direction})")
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
        "concat_mel_cosine",
        "film_mel_cosine",
        "film_minus_baseline_mel_cosine",
        "film_minus_concat_mel_cosine",
        "h1_mag_corr_envelope",
        "baseline_corr_envelope",
        "concat_corr_envelope",
        "film_corr_envelope",
        "film_minus_baseline_corr_envelope",
        "film_minus_concat_corr_envelope",
        "h1_mag_lsd",
        "baseline_lsd",
        "concat_lsd",
        "film_lsd",
        "film_minus_baseline_lsd",
        "film_minus_concat_lsd",
        "best_epoch",
        "best_val_loss",
        "conclusion",
    ]
    write_csv(metrics_dir / "chirp_film_loso_summary.csv", rows, fields)

    plot_metric(rows, "mel_cosine", visuals_dir / "film_vs_baseline_mel.png", compare_to_concat=False, higher_is_better=True)
    plot_metric(rows, "corr_envelope", visuals_dir / "film_vs_baseline_corr.png", compare_to_concat=False, higher_is_better=True)
    plot_metric(rows, "lsd", visuals_dir / "film_vs_baseline_lsd.png", compare_to_concat=False, higher_is_better=False)
    plot_metric(rows, "mel_cosine", visuals_dir / "film_vs_concat_mel.png", compare_to_concat=True, higher_is_better=True)
    plot_metric(rows, "corr_envelope", visuals_dir / "film_vs_concat_corr.png", compare_to_concat=True, higher_is_better=True)
    plot_metric(rows, "lsd", visuals_dir / "film_vs_concat_lsd.png", compare_to_concat=True, higher_is_better=False)

    table_rows = [
        [
            row["test_scene"],
            fmt(row["h1_mag_mel_cosine"]),
            fmt(row["baseline_mel_cosine"]),
            fmt(row["concat_mel_cosine"]),
            fmt(row["film_mel_cosine"]),
            fmt(row["film_minus_baseline_mel_cosine"]),
            fmt(row["film_minus_concat_mel_cosine"]),
            fmt(row["h1_mag_corr_envelope"]),
            fmt(row["baseline_corr_envelope"]),
            fmt(row["concat_corr_envelope"]),
            fmt(row["film_corr_envelope"]),
            fmt(row["film_minus_baseline_corr_envelope"]),
            fmt(row["film_minus_concat_corr_envelope"]),
            fmt(row["h1_mag_lsd"]),
            fmt(row["baseline_lsd"]),
            fmt(row["concat_lsd"]),
            fmt(row["film_lsd"]),
            fmt(row["film_minus_baseline_lsd"]),
            fmt(row["film_minus_concat_lsd"]),
            row["best_epoch"],
            fmt(row["best_val_loss"], 6),
            row["conclusion"],
        ]
        for row in rows
    ]
    best_vs_baseline = max(rows, key=lambda row: row["film_minus_baseline_mel_cosine"]) if rows else None
    best_vs_concat = max(rows, key=lambda row: row["film_minus_concat_mel_cosine"]) if rows else None
    improved_baseline = sum(
        1
        for row in rows
        if row["film_minus_baseline_mel_cosine"] > 0
        and row["film_minus_baseline_corr_envelope"] > 0
        and row["film_minus_baseline_lsd"] < 0
    )
    improved_concat = sum(1 for row in rows if row["film_minus_concat_mel_cosine"] > 0)

    report = f"""# H1 U-Net + Chirp-FiLM LOSO 汇总报告

生成时间：{now_text()}

## 1. 实验范围

本汇总比较已经完成的 20cm / 25cm Chirp-FiLM calibration-assisted LOSO 实验。测试场景语音在训练中完全不可见，测试场景 chirp fingerprint `[2, 256]` 仅作为无语音校准条件。

## 2. 指标汇总

{markdown_table(
        [
            "test_scene",
            "h1_mag_mel",
            "baseline_mel",
            "concat_mel",
            "film_mel",
            "film-baseline_mel",
            "film-concat_mel",
            "h1_mag_corr",
            "baseline_corr",
            "concat_corr",
            "film_corr",
            "film-baseline_corr",
            "film-concat_corr",
            "h1_mag_lsd",
            "baseline_lsd",
            "concat_lsd",
            "film_lsd",
            "film-baseline_lsd",
            "film-concat_lsd",
            "best_epoch",
            "best_val_loss",
            "判断",
        ],
        table_rows,
    )}

## 3. 自动观察

1. 在 {len(rows)} 个场景中，有 {improved_baseline} 个场景在 mel、corr、LSD 三个核心指标上同时优于 no-chirp baseline。
2. 在 {len(rows)} 个场景中，有 {improved_concat} 个场景的 mel_cosine 优于 ChirpConcat。
3. 相对 no-chirp baseline 最有收益的场景：{best_vs_baseline["test_scene"] if best_vs_baseline else "unknown"}。
4. 相对 ChirpConcat 最有收益的场景：{best_vs_concat["test_scene"] if best_vs_concat else "unknown"}。

## 4. 初步结论

如果 FiLM 稳定超过 ChirpConcat，说明显式条件调制比 bottleneck concat 更适合注入 chirp fingerprint。如果 FiLM 仍未超过 no-chirp baseline，需要继续检查 chirp feature 表达、FiLM 调制位置、gamma/beta 约束或尝试 fingerprint+approx_channel。

## 5. 输出文件

- 合并指标：`{metrics_dir / "chirp_film_loso_summary.csv"}`
- baseline mel 图：`{visuals_dir / "film_vs_baseline_mel.png"}`
- baseline corr 图：`{visuals_dir / "film_vs_baseline_corr.png"}`
- baseline LSD 图：`{visuals_dir / "film_vs_baseline_lsd.png"}`
- concat mel 图：`{visuals_dir / "film_vs_concat_mel.png"}`
- concat corr 图：`{visuals_dir / "film_vs_concat_corr.png"}`
- concat LSD 图：`{visuals_dir / "film_vs_concat_lsd.png"}`
"""
    write_text(reports_dir / "chirp_film_loso_summary_zh.md", report)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize H1 U-Net ChirpFiLM LOSO experiments.")
    parser.add_argument("--experiments", nargs="+", required=True)
    parser.add_argument("--labels", nargs="*", default=None)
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
    print(Path(args.output_dir) / "reports" / "chirp_film_loso_summary_zh.md")


if __name__ == "__main__":
    main()
