from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from src.evaluation.baseline_compare import METRIC_FIELDS
from src.utils.report_writer import markdown_table, now_text, write_text


DEFAULT_ROOT = Path("D:/Data/RealWorld/6-05 新声音数据集/WAVS/Experiments")
STABLE_METHOD = "H1_RestoreNet_v2_stable"
ORIGINAL_METHOD = "H1_RestoreNet_v2"
OLD_METHOD = "Old_H1_UNet_Baseline"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize 20cm/25cm H1_RestoreNet_v2_stable LOSO experiments.")
    parser.add_argument("--experiments-root", default=str(DEFAULT_ROOT), help="WAVS/Experiments root.")
    parser.add_argument("--output-dir", default=str(DEFAULT_ROOT / "H1_RestoreNet_v2_stable_loso_summary"))
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys()) if rows else ["test_scene"]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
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


def best_loss_alpha(exp_dir: Path) -> dict[str, Any]:
    losses = read_csv(exp_dir / "logs" / "loss_components_epoch.csv")
    alpha_rows = read_csv(exp_dir / "logs" / "residual_scale_log.csv")
    alpha_by_epoch = {row.get("epoch", ""): row for row in alpha_rows}
    valid = [row for row in losses if math.isfinite(fnum(row.get("val_total")))]
    if not valid:
        final_alpha = fnum(alpha_rows[-1].get("residual_scale_alpha")) if alpha_rows else float("nan")
        return {"best_epoch": "NaN", "best_val_loss": float("nan"), "best_alpha": float("nan"), "final_alpha": final_alpha}
    best = min(valid, key=lambda row: fnum(row.get("val_total")))
    alpha = alpha_by_epoch.get(best.get("epoch", ""), {})
    final_alpha = fnum(alpha_rows[-1].get("residual_scale_alpha")) if alpha_rows else float("nan")
    return {
        "best_epoch": best.get("epoch", ""),
        "best_val_loss": fnum(best.get("val_total")),
        "best_alpha": fnum(alpha.get("residual_scale_alpha")),
        "final_alpha": final_alpha,
    }


def experiment_summary(label: str, exp_dir: Path) -> dict[str, Any]:
    metrics = by_method(read_csv(exp_dir / "metrics" / "baseline_comparison.csv"))
    split_scene = read_csv(exp_dir / "metrics" / "metrics_by_split_scene.csv")
    test_scene = next((row.get("scene_id", "") for row in split_scene if row.get("split") == "test"), label)
    old = metrics.get(OLD_METHOD, {})
    original = metrics.get(ORIGINAL_METHOD, {})
    stable = metrics.get(STABLE_METHOD, {})
    loss_alpha = best_loss_alpha(exp_dir)
    row: dict[str, Any] = {
        "test_scene": test_scene,
        "label": label,
        "experiment_dir": str(exp_dir),
        **loss_alpha,
    }
    for metric in METRIC_FIELDS:
        row[f"old_unet_{metric}"] = fnum(old.get(metric))
        row[f"v2_original_{metric}"] = fnum(original.get(metric))
        row[f"v2_stable_{metric}"] = fnum(stable.get(metric))
        row[f"stable_minus_old_{metric}"] = row[f"v2_stable_{metric}"] - row[f"old_unet_{metric}"]
        row[f"stable_minus_original_{metric}"] = row[f"v2_stable_{metric}"] - row[f"v2_original_{metric}"]
    row["conclusion"] = conclusion_for_row(row)
    return row


def conclusion_for_row(row: dict[str, Any]) -> str:
    old_better_count = 0
    original_better_count = 0
    for metric, higher_better in [
        ("mel_cosine", True),
        ("corr_envelope", True),
        ("lsd", False),
        ("si_sdr", True),
        ("waveform_l1", False),
    ]:
        stable_old_delta = row[f"stable_minus_old_{metric}"]
        stable_original_delta = row[f"stable_minus_original_{metric}"]
        if math.isfinite(stable_old_delta) and ((stable_old_delta > 0) if higher_better else (stable_old_delta < 0)):
            old_better_count += 1
        if math.isfinite(stable_original_delta) and ((stable_original_delta > 0) if higher_better else (stable_original_delta < 0)):
            original_better_count += 1
    if old_better_count >= 3 and original_better_count >= 3:
        return "stable_better_than_old_and_original"
    if old_better_count >= 3:
        return "stable_better_than_old"
    if original_better_count >= 3:
        return "stable_better_than_original"
    return "needs_review"


def plot_grouped(path: Path, rows: list[dict[str, Any]], metric: str, title: str) -> None:
    labels = [row["label"] for row in rows]
    x = list(range(len(labels)))
    fig, ax = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
    ax.bar([i - 0.25 for i in x], [row[f"old_unet_{metric}"] for row in rows], 0.25, label=OLD_METHOD)
    ax.bar(x, [row[f"v2_original_{metric}"] for row in rows], 0.25, label=ORIGINAL_METHOD)
    ax.bar([i + 0.25 for i in x], [row[f"v2_stable_{metric}"] for row in rows], 0.25, label=STABLE_METHOD)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_title(title)
    ax.legend(fontsize=8)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def make_visuals(out_dir: Path, rows: list[dict[str, Any]]) -> None:
    visual_dir = out_dir / "visuals"
    visual_dir.mkdir(parents=True, exist_ok=True)
    for metric in ["mel_cosine", "corr_envelope", "lsd", "si_sdr", "waveform_l1"]:
        plot_grouped(visual_dir / f"stable_vs_all_{metric}.png", rows, metric, f"Stable vs old/original: {metric}")
    plot_grouped(visual_dir / "stable_vs_v2_original_metrics.png", rows, "lsd", "Stable vs original V2: LSD")
    plot_grouped(visual_dir / "stable_vs_old_unet_metrics.png", rows, "mel_cosine", "Stable vs old U-Net: mel_cosine")


def write_report(out_dir: Path, rows: list[dict[str, Any]]) -> None:
    headers = [
        "test_scene",
        "old_unet_mel",
        "v2_original_mel",
        "v2_stable_mel",
        "stable_minus_old_mel",
        "stable_minus_original_mel",
        "old_unet_corr",
        "v2_original_corr",
        "v2_stable_corr",
        "stable_minus_old_corr",
        "stable_minus_original_corr",
        "old_unet_lsd",
        "v2_original_lsd",
        "v2_stable_lsd",
        "stable_minus_old_lsd",
        "stable_minus_original_lsd",
        "old_unet_si_sdr",
        "v2_original_si_sdr",
        "v2_stable_si_sdr",
        "stable_minus_old_si_sdr",
        "stable_minus_original_si_sdr",
        "best_epoch",
        "best_val_loss",
        "best_alpha",
        "final_alpha",
        "conclusion",
    ]
    value_map = {
        "old_unet_mel": "old_unet_mel_cosine",
        "v2_original_mel": "v2_original_mel_cosine",
        "v2_stable_mel": "v2_stable_mel_cosine",
        "stable_minus_old_mel": "stable_minus_old_mel_cosine",
        "stable_minus_original_mel": "stable_minus_original_mel_cosine",
        "old_unet_corr": "old_unet_corr_envelope",
        "v2_original_corr": "v2_original_corr_envelope",
        "v2_stable_corr": "v2_stable_corr_envelope",
        "stable_minus_old_corr": "stable_minus_old_corr_envelope",
        "stable_minus_original_corr": "stable_minus_original_corr_envelope",
    }
    table = markdown_table(
        headers,
        [
            [
                row.get(value_map.get(header, header), "")
                if header in {"test_scene", "best_epoch", "conclusion"}
                else fmt(row.get(value_map.get(header, header)), 6 if "loss" in header else 4)
                for header in headers
            ]
            for row in rows
        ],
    )
    stable_20 = next((row for row in rows if row["label"] == "20cm"), {})
    stable_25 = next((row for row in rows if row["label"] == "25cm"), {})
    text = f"""# H1_RestoreNet_v2_stable 20cm/25cm LOSO 汇总报告

报告时间：{now_text()}

## 1. 汇总表

{table}

## 2. 自动判断

1. 20cm 中 stable 是否保持原始 V2 优势：{stable_20.get("conclusion", "unknown")}。
2. 25cm 中 stable 是否修复原始 V2 的不稳定：{stable_25.get("conclusion", "unknown")}。
3. loss 调整对 LSD / SI-SDR 是否有效：优先查看 `stable_minus_original_lsd` 与 `stable_minus_original_si_sdr`，LSD 为负、SI-SDR 为正代表改善。
4. conservative residual 的 alpha：20cm best/final = {fmt(stable_20.get("best_alpha"))} / {fmt(stable_20.get("final_alpha"))}；25cm best/final = {fmt(stable_25.get("best_alpha"))} / {fmt(stable_25.get("final_alpha"))}。
5. 是否建议继续完整 8 折 LOSO：若两折 conclusion 均不是 `needs_review`，建议继续；否则先检查 worst cases。
6. 是否建议把 Chirp Late-FiLM 建立在 stable 主干上：若 25cm 的 LSD / SI-SDR / waveform_l1 相对原始 V2 改善，建议进入 Late-FiLM。
"""
    write_text(out_dir / "reports" / "restorenet_v2_stable_loso_summary_zh.md", text)


def main() -> None:
    args = parse_args()
    root = Path(args.experiments_root)
    exp_pairs = [
        ("20cm", root / "H1_RestoreNet_v2_stable_loso_20cm"),
        ("25cm", root / "H1_RestoreNet_v2_stable_loso_25cm"),
    ]
    rows = [experiment_summary(label, exp_dir) for label, exp_dir in exp_pairs]
    out_dir = Path(args.output_dir)
    write_csv(out_dir / "metrics" / "restorenet_v2_stable_loso_summary.csv", rows)
    make_visuals(out_dir, rows)
    write_report(out_dir, rows)
    print(f"summary report: {out_dir / 'reports' / 'restorenet_v2_stable_loso_summary_zh.md'}")


if __name__ == "__main__":
    main()
