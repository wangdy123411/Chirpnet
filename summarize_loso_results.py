from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import torch

METRICS = ["mel_cosine", "corr_envelope", "lsd", "si_sdr", "waveform_l1"]


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def fmt(value: Any, decimals: int = 4) -> str:
    try:
        number = float(value)
    except Exception:
        return "NaN"
    return f"{number:.{decimals}f}"


def markdown_table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(lines)


def experiment_summary(exp_dir: Path) -> dict[str, Any]:
    metrics_path = exp_dir / "metrics" / "metrics_by_split.csv"
    test_rows = [row for row in read_csv_rows(metrics_path) if row.get("split") == "test"]
    by_method = {row["method"]: row for row in test_rows}
    h1 = by_method["h1_mag"]
    model = by_method["model_restored"]

    test_metrics = read_csv_rows(exp_dir / "metrics" / "test_metrics.csv")
    test_scenes = sorted({row["scene_id"] for row in test_metrics if row.get("scene_id")})
    checkpoint = torch.load(exp_dir / "checkpoints" / "best.pt", map_location="cpu")
    delta_mel = float(model["mel_cosine"]) - float(h1["mel_cosine"])
    delta_corr = float(model["corr_envelope"]) - float(h1["corr_envelope"])
    delta_lsd = float(model["lsd"]) - float(h1["lsd"])
    passed = delta_mel > 0 and delta_corr > 0 and delta_lsd < 0
    return {
        "experiment": exp_dir.name,
        "test_scene": ", ".join(test_scenes),
        "h1_mag_mel": float(h1["mel_cosine"]),
        "model_mel": float(model["mel_cosine"]),
        "delta_mel": delta_mel,
        "h1_mag_corr": float(h1["corr_envelope"]),
        "model_corr": float(model["corr_envelope"]),
        "delta_corr": delta_corr,
        "h1_mag_lsd": float(h1["lsd"]),
        "model_lsd": float(model["lsd"]),
        "delta_lsd": delta_lsd,
        "best_epoch": checkpoint.get("best_epoch", checkpoint.get("epoch", "NaN")),
        "best_val_loss": checkpoint.get("best_val", float("nan")),
        "conclusion": "通过" if passed else "不稳定",
    }


def plot_delta(rows: list[dict[str, Any]], key: str, ylabel: str, path: Path) -> None:
    labels = [row["test_scene"] for row in rows]
    values = [float(row[key]) for row in rows]
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(max(8, len(labels) * 2.4), 5), constrained_layout=True)
    ax.bar(range(len(labels)), values, color="#6f8ab7")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(ylabel)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write_summary(rows: list[dict[str, Any]], output_dir: Path) -> None:
    reports = output_dir / "reports"
    visuals = output_dir / "visuals"
    reports.mkdir(parents=True, exist_ok=True)
    visuals.mkdir(parents=True, exist_ok=True)

    table_rows = [
        [
            row["test_scene"],
            fmt(row["h1_mag_mel"]),
            fmt(row["model_mel"]),
            fmt(row["delta_mel"]),
            fmt(row["h1_mag_corr"]),
            fmt(row["model_corr"]),
            fmt(row["delta_corr"]),
            fmt(row["h1_mag_lsd"]),
            fmt(row["model_lsd"]),
            fmt(row["delta_lsd"]),
            row["best_epoch"],
            fmt(row["best_val_loss"], 6),
            row["conclusion"],
        ]
        for row in rows
    ]
    harder = min(rows, key=lambda row: float(row["model_mel"])) if rows else {}
    all_pass = all(row["conclusion"] == "通过" for row in rows)
    report = f"""# H1 U-Net Baseline LOSO 两折汇总报告

## 1. 汇总指标

{markdown_table(
        [
            "test_scene",
            "h1_mag_mel",
            "model_mel",
            "delta_mel",
            "h1_mag_corr",
            "model_corr",
            "delta_corr",
            "h1_mag_lsd",
            "model_lsd",
            "delta_lsd",
            "best_epoch",
            "best_val_loss",
            "conclusion",
        ],
        table_rows,
    )}

## 2. 自动判断

1. 更困难的未见场景：{harder.get("test_scene", "unknown")}，依据为较低的 test model mel_cosine。
2. 两个场景 Model 是否都优于 H1_mag：{"是" if all_pass else "否"}。
3. 是否建议继续完整 8 折 LOSO：{"建议继续，两个关键弱场景都已通过初步验证。" if all_pass else "建议先分析失败或不稳定场景，再扩展到 8 折。"}
4. 是否建议进入 chirp condition / FiLM：LOSO 相比 speaker split 更严格，若后续完整 8 折出现弱场景，应进入 chirp condition / FiLM 做场景条件建模。
"""
    (reports / "loso_summary_report_zh.md").write_text(report, encoding="utf-8")

    plot_delta(rows, "delta_mel", "LOSO delta mel_cosine", visuals / "loso_mel_improvement.png")
    plot_delta(rows, "delta_corr", "LOSO delta corr_envelope", visuals / "loso_corr_improvement.png")
    plot_delta(rows, "delta_lsd", "LOSO delta LSD", visuals / "loso_lsd_improvement.png")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize H1 baseline LOSO experiments.")
    parser.add_argument("--experiments", nargs="+", required=True)
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = [experiment_summary(Path(path)) for path in args.experiments]
    write_summary(rows, Path(args.output_dir))
    print(Path(args.output_dir) / "reports" / "loso_summary_report_zh.md")


if __name__ == "__main__":
    main()
