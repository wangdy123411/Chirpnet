from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from src.evaluation.baseline_compare import paired_improvement_rows, rows_by_method
from src.evaluation.evaluator import load_arrays_for_example
from src.utils.audio_io import save_wav

from .plot_loss_curves import plot_loss_curves
from .plot_metric_bars import (
    plot_improvement_by_scene,
    plot_improvement_scatter,
    plot_metric_by_group,
    plot_overall_comparison,
)
from .plot_spectrogram import add_mel_panel
from .plot_waveform import add_waveform_panel
from .select_examples import categories_by_sample, select_examples


def make_summary_visuals(epoch_rows: list[dict[str, Any]], metric_rows: list[dict[str, Any]], paths: dict[str, Path]) -> dict[str, str]:
    summary = paths["visual_summary"]
    outputs = {
        "loss_curve": summary / "loss_curve.png",
        "metric_comparison_overall": summary / "metric_comparison_overall.png",
        "metric_by_scene": summary / "metric_by_scene.png",
        "metric_by_speaker": summary / "metric_by_speaker.png",
        "improvement_by_scene": summary / "improvement_by_scene.png",
        "improvement_scatter_baseline_vs_model": summary / "improvement_scatter_baseline_vs_model.png",
    }
    plot_loss_curves(epoch_rows, outputs["loss_curve"])
    plot_overall_comparison(metric_rows, outputs["metric_comparison_overall"])
    plot_metric_by_group(metric_rows, "scene_id", outputs["metric_by_scene"])
    plot_metric_by_group(metric_rows, "speaker_id", outputs["metric_by_speaker"])
    plot_improvement_by_scene(metric_rows, outputs["improvement_by_scene"])
    plot_improvement_scatter(metric_rows, outputs["improvement_scatter_baseline_vs_model"])
    return {key: str(value) for key, value in outputs.items()}


def _mean(rows: list[dict[str, Any]], key: str) -> float:
    values = [float(row[key]) for row in rows if row.get(key) not in {None, ""}]
    return float(np.mean(values)) if values else float("nan")


def _metric_rows_by_scene(metric_rows: list[dict[str, Any]], method: str) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in metric_rows:
        if row.get("method") != method:
            continue
        grouped.setdefault(str(row.get("scene_id", "unknown")), []).append(row)
    return grouped


def _split_method_means(split_metric_rows: dict[str, list[dict[str, Any]]], metric: str) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for split, rows in split_metric_rows.items():
        out[split] = {}
        for method in ("h1_mag", "hilbert", "model_restored"):
            method_rows = [row for row in rows if row["method"] == method]
            out[split][method] = _mean(method_rows, metric)
    return out


def _plot_metric_split_methods(
    split_metric_rows: dict[str, list[dict[str, Any]]],
    metric: str,
    path: Path,
    title: str,
) -> None:
    means = _split_method_means(split_metric_rows, metric)
    splits = [split for split in ("train", "val", "test") if split in means]
    methods = ["h1_mag", "hilbert", "model_restored"]
    x = np.arange(len(splits))
    width = 0.25
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    for idx, method in enumerate(methods):
        ax.bar(x + (idx - 1) * width, [means[split][method] for split in splits], width, label=method)
    ax.set_xticks(x)
    ax.set_xticklabels(splits)
    ax.set_ylabel(metric)
    ax.set_title(title)
    ax.legend()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _model_metric(split_metric_rows: dict[str, list[dict[str, Any]]], split: str, metric: str) -> float:
    rows = [row for row in split_metric_rows.get(split, []) if row["method"] == "model_restored"]
    return _mean(rows, metric)


def _plot_overfit_gap(split_metric_rows: dict[str, list[dict[str, Any]]], path: Path) -> None:
    train_mel = _model_metric(split_metric_rows, "train", "mel_cosine")
    val_mel = _model_metric(split_metric_rows, "val", "mel_cosine")
    test_mel = _model_metric(split_metric_rows, "test", "mel_cosine")
    train_lsd = _model_metric(split_metric_rows, "train", "lsd")
    val_lsd = _model_metric(split_metric_rows, "val", "lsd")
    test_lsd = _model_metric(split_metric_rows, "test", "lsd")
    labels = ["train-test mel", "val-test mel", "test-train LSD", "test-val LSD"]
    values = [train_mel - test_mel, val_mel - test_mel, test_lsd - train_lsd, test_lsd - val_lsd]
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
    ax.bar(labels, values, color=["#6f8ab7", "#89a56f", "#c1735d", "#8a7fb2"])
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title("Train / Val / Test overfit gap summary")
    ax.tick_params(axis="x", rotation=20)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_test_w2_metric_by_scene(metric_rows: list[dict[str, Any]], path: Path) -> None:
    scenes = sorted({str(row.get("scene_id", "unknown")) for row in metric_rows})
    methods = ["h1_mag", "hilbert", "model_restored"]
    values = {
        method: [
            _mean([row for row in metric_rows if row.get("method") == method and str(row.get("scene_id", "unknown")) == scene], "mel_cosine")
            for scene in scenes
        ]
        for method in methods
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(max(10, len(scenes) * 1.6), 5.5), constrained_layout=True)
    x = np.arange(len(scenes))
    width = 0.25
    for idx, method in enumerate(methods):
        ax.bar(x + (idx - 1) * width, values[method], width, label=method)
    ax.set_xticks(x)
    ax.set_xticklabels(scenes, rotation=35, ha="right")
    ax.set_ylabel("mel_cosine")
    ax.set_title("w2 test metric by scene")
    ax.legend()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_test_w2_improvement_by_scene(metric_rows: list[dict[str, Any]], path: Path) -> None:
    paired = paired_improvement_rows(metric_rows)
    grouped: dict[str, list[float]] = {}
    for row in paired:
        grouped.setdefault(str(row.get("scene_id", "unknown")), []).append(float(row["delta_mel_cosine"]))
    scenes = sorted(grouped)
    values = [float(np.mean(grouped[scene])) for scene in scenes]
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(max(10, len(scenes) * 1.6), 5.5), constrained_layout=True)
    ax.bar(range(len(scenes)), values, color="#8a7fb2")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(range(len(scenes)))
    ax.set_xticklabels(scenes, rotation=35, ha="right")
    ax.set_ylabel("Model - H1_mag mel_cosine")
    ax.set_title("w2 test improvement by scene")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_speaker_generalization_gap(split_metric_rows: dict[str, list[dict[str, Any]]], path: Path) -> None:
    groups: list[tuple[str, list[dict[str, Any]]]] = []
    for split in ("train", "val", "test"):
        speaker_rows: dict[str, list[dict[str, Any]]] = {}
        for row in split_metric_rows.get(split, []):
            if row.get("method") == "model_restored":
                speaker_rows.setdefault(str(row.get("speaker_id", "unknown")), []).append(row)
        for speaker_id, rows in sorted(speaker_rows.items()):
            groups.append((f"{speaker_id} ({split})", rows))
    labels = [label for label, _ in groups]
    mel = [_mean(rows, "mel_cosine") for _, rows in groups]
    lsd = [_mean(rows, "lsd") for _, rows in groups]
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(max(10, len(labels) * 1.5), 5), constrained_layout=True)
    axes[0].bar(range(len(labels)), mel, color="#6f8ab7")
    axes[0].set_ylabel("model mel_cosine")
    axes[0].set_title("Speaker generalization: mel")
    axes[1].bar(range(len(labels)), lsd, color="#c1735d")
    axes[1].set_ylabel("model LSD")
    axes[1].set_title("Speaker generalization: LSD")
    for ax in axes:
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=25, ha="right")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_test_scene_metric_comparison(metric_rows: list[dict[str, Any]], path: Path) -> None:
    methods = ["h1_mag", "hilbert", "model_restored"]
    metrics = ["mel_cosine", "corr_envelope", "lsd", "si_sdr"]
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), constrained_layout=True)
    for ax, metric in zip(axes.reshape(-1), metrics):
        values = [_mean([row for row in metric_rows if row.get("method") == method], metric) for method in methods]
        ax.bar(methods, values, color=["#6f8ab7", "#89a56f", "#c1735d"])
        ax.set_title(metric)
        ax.tick_params(axis="x", rotation=15)
    fig.suptitle("Test scene metric comparison")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_test_scene_improvement(metric_rows: list[dict[str, Any]], path: Path) -> None:
    h1 = [row for row in metric_rows if row.get("method") == "h1_mag"]
    model = [row for row in metric_rows if row.get("method") == "model_restored"]
    labels = ["mel", "corr", "lsd"]
    values = [
        _mean(model, "mel_cosine") - _mean(h1, "mel_cosine"),
        _mean(model, "corr_envelope") - _mean(h1, "corr_envelope"),
        _mean(model, "lsd") - _mean(h1, "lsd"),
    ]
    colors = ["#6f8ab7", "#89a56f", "#c1735d"]
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 5), constrained_layout=True)
    ax.bar(labels, values, color=colors)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title("Test scene improvement: Model - H1_mag")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_metric_by_speaker_test_scene(metric_rows: list[dict[str, Any]], path: Path) -> None:
    speakers = sorted({str(row.get("speaker_id", "unknown")) for row in metric_rows})
    methods = ["h1_mag", "model_restored"]
    x = np.arange(len(speakers))
    width = 0.35
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(max(9, len(speakers) * 1.4), 5), constrained_layout=True)
    for ax, metric in zip(axes, ["mel_cosine", "lsd"]):
        for idx, method in enumerate(methods):
            values = [
                _mean(
                    [
                        row
                        for row in metric_rows
                        if row.get("method") == method and str(row.get("speaker_id", "unknown")) == speaker
                    ],
                    metric,
                )
                for speaker in speakers
            ]
            ax.bar(x + (idx - 0.5) * width, values, width, label=method)
        ax.set_xticks(x)
        ax.set_xticklabels(speakers)
        ax.set_title(metric)
        ax.legend()
    fig.suptitle("Test scene metric by speaker")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_improvement_by_speaker_test_scene(metric_rows: list[dict[str, Any]], path: Path) -> None:
    paired = paired_improvement_rows(metric_rows)
    speakers = sorted({str(row.get("speaker_id", "unknown")) for row in paired})
    metrics = [
        ("delta_mel_cosine", "delta mel"),
        ("delta_corr_envelope", "delta corr"),
        ("delta_lsd", "delta LSD"),
    ]
    x = np.arange(len(speakers))
    width = 0.25
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(max(9, len(speakers) * 1.4), 5), constrained_layout=True)
    for idx, (metric, label) in enumerate(metrics):
        values = [
            _mean([row for row in paired if str(row.get("speaker_id", "unknown")) == speaker], metric)
            for speaker in speakers
        ]
        ax.bar(x + (idx - 1) * width, values, width, label=label)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(speakers)
    ax.set_title("Test scene improvement by speaker")
    ax.legend()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_loso_generalization_gap(split_metric_rows: dict[str, list[dict[str, Any]]], path: Path) -> None:
    _plot_overfit_gap(split_metric_rows, path)


def make_split_summary_visuals(
    split_metric_rows: dict[str, list[dict[str, Any]]],
    paths: dict[str, Path],
) -> dict[str, str]:
    summary = paths["visual_summary"]
    outputs = {
        "metric_by_split": summary / "metric_by_split.png",
        "mel_cosine_train_val_test": summary / "mel_cosine_train_val_test.png",
        "lsd_train_val_test": summary / "lsd_train_val_test.png",
        "sisdr_train_val_test": summary / "sisdr_train_val_test.png",
        "overfit_gap_summary": summary / "overfit_gap_summary.png",
    }
    _plot_metric_split_methods(split_metric_rows, "mel_cosine", outputs["metric_by_split"], "mel_cosine by split")
    _plot_metric_split_methods(split_metric_rows, "mel_cosine", outputs["mel_cosine_train_val_test"], "mel_cosine train/val/test")
    _plot_metric_split_methods(split_metric_rows, "lsd", outputs["lsd_train_val_test"], "LSD train/val/test")
    _plot_metric_split_methods(split_metric_rows, "si_sdr", outputs["sisdr_train_val_test"], "SI-SDR train/val/test")
    _plot_overfit_gap(split_metric_rows, outputs["overfit_gap_summary"])
    return {key: str(value) for key, value in outputs.items()}


def make_speaker_split_summary_visuals(
    split_metric_rows: dict[str, list[dict[str, Any]]],
    paths: dict[str, Path],
) -> dict[str, str]:
    summary = paths["visual_summary"]
    outputs = {
        "metric_by_scene_test_w2": summary / "metric_by_scene_test_w2.png",
        "improvement_by_scene_test_w2": summary / "improvement_by_scene_test_w2.png",
        "speaker_generalization_gap": summary / "speaker_generalization_gap.png",
    }
    test_rows = split_metric_rows.get("test", [])
    _plot_test_w2_metric_by_scene(test_rows, outputs["metric_by_scene_test_w2"])
    _plot_test_w2_improvement_by_scene(test_rows, outputs["improvement_by_scene_test_w2"])
    _plot_speaker_generalization_gap(split_metric_rows, outputs["speaker_generalization_gap"])
    return {key: str(value) for key, value in outputs.items()}


def make_loso_summary_visuals(
    split_metric_rows: dict[str, list[dict[str, Any]]],
    paths: dict[str, Path],
) -> dict[str, str]:
    summary = paths["visual_summary"]
    outputs = {
        "test_scene_metric_comparison": summary / "test_scene_metric_comparison.png",
        "test_scene_improvement": summary / "test_scene_improvement.png",
        "metric_by_speaker_test_scene": summary / "metric_by_speaker_test_scene.png",
        "improvement_by_speaker_test_scene": summary / "improvement_by_speaker_test_scene.png",
        "loso_generalization_gap": summary / "loso_generalization_gap.png",
    }
    test_rows = split_metric_rows.get("test", [])
    _plot_test_scene_metric_comparison(test_rows, outputs["test_scene_metric_comparison"])
    _plot_test_scene_improvement(test_rows, outputs["test_scene_improvement"])
    _plot_metric_by_speaker_test_scene(test_rows, outputs["metric_by_speaker_test_scene"])
    _plot_improvement_by_speaker_test_scene(test_rows, outputs["improvement_by_speaker_test_scene"])
    _plot_loso_generalization_gap(split_metric_rows, outputs["loso_generalization_gap"])
    return {key: str(value) for key, value in outputs.items()}


def _metric_lookup(metric_rows: list[dict[str, Any]], method: str, sample_id: str) -> dict[str, Any]:
    return rows_by_method(metric_rows).get(method, {}).get(sample_id, {})


def write_selected_examples_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = [
        "sample_id",
        "case_id",
        "scene_id",
        "speaker_id",
        "category",
        "h1_mag_mel_cosine",
        "model_mel_cosine",
        "delta_mel_cosine",
        "h1_mag_corr_envelope",
        "model_corr_envelope",
        "delta_corr_envelope",
        "comparison_png_path",
        "target_wav_path",
        "h1_mag_wav_path",
        "hilbert_wav_path",
        "restored_wav_path",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def save_example_plot(
    path: Path,
    arrays: dict[str, np.ndarray],
    sample_rate: int,
    title: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    residual = arrays["restored"] - arrays["h1_mag"]
    error = arrays["restored"] - arrays["target"]
    fig, axes = plt.subplots(4, 2, figsize=(14, 12), constrained_layout=True)
    add_waveform_panel(
        axes[0, 0],
        {
            "target": arrays["target"],
            "H1_mag": arrays["h1_mag"],
            "Hilbert": arrays["hilbert"],
            "Model_restored": arrays["restored"],
        },
        sample_rate,
    )
    axes[0, 0].set_title("Waveform comparison")
    add_waveform_panel(axes[1, 0], {"residual": residual}, sample_rate)
    add_waveform_panel(axes[2, 0], {"error": error}, sample_rate)
    axes[3, 0].axis("off")
    axes[3, 0].text(0.01, 0.8, title, va="top", fontsize=10)
    add_mel_panel(axes[0, 1], arrays["target"], sample_rate, "target mel")
    add_mel_panel(axes[1, 1], arrays["h1_mag"], sample_rate, "H1_mag mel")
    add_mel_panel(axes[2, 1], arrays["restored"], sample_rate, "Model_restored mel")
    add_mel_panel(axes[3, 1], arrays["hilbert"], sample_rate, "Hilbert mel")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def make_example_visuals(
    cfg: dict[str, Any],
    model: nn.Module,
    manifest_rows: dict[str, dict[str, str]],
    metric_rows: list[dict[str, Any]],
    paths: dict[str, Path],
    device: torch.device,
) -> tuple[str, list[str]]:
    selected = select_examples(metric_rows, cfg)
    categories = categories_by_sample(selected)
    sample_rate = int(cfg["dataset"].get("sample_rate", 16000))
    selected_rows = []
    wav_recommendations: list[str] = []
    paired = {row["sample_id"]: row for row in paired_improvement_rows(metric_rows)}
    for sample_id, category_list in sorted(categories.items()):
        row = manifest_rows[sample_id]
        arrays = load_arrays_for_example(cfg, model, row, device)
        comparison_png = paths["visual_examples"] / f"{sample_id}_comparison.png"
        target_wav = paths["prediction_examples"] / f"{sample_id}_target.wav"
        h1_wav = paths["prediction_examples"] / f"{sample_id}_h1_mag.wav"
        hilbert_wav = paths["prediction_examples"] / f"{sample_id}_hilbert.wav"
        restored_wav = paths["prediction_examples"] / f"{sample_id}_restored.wav"
        save_wav(target_wav, arrays["target"], sample_rate)
        save_wav(h1_wav, arrays["h1_mag"], sample_rate)
        save_wav(hilbert_wav, arrays["hilbert"], sample_rate)
        save_wav(restored_wav, arrays["restored"], sample_rate)
        wav_recommendations.append(str(restored_wav))
        p = paired[sample_id]
        title = (
            f"{sample_id}\nscene={row['scene_id']} speaker={row['speaker_id']}\n"
            f"mel_cosine: {float(p['h1_mag_mel_cosine']):.4f} -> {float(p['model_mel_cosine']):.4f}\n"
            f"corr_envelope: {float(p['h1_mag_corr_envelope']):.4f} -> {float(p['model_corr_envelope']):.4f}\n"
            f"lsd: {float(p['h1_mag_lsd']):.4f} -> {float(p['model_lsd']):.4f}\n"
            f"si_sdr: {float(p['h1_mag_si_sdr']):.4f} -> {float(p['model_si_sdr']):.4f}"
        )
        save_example_plot(comparison_png, arrays, sample_rate, title)
        selected_rows.append(
            {
                "sample_id": sample_id,
                "case_id": row["case_id"],
                "scene_id": row["scene_id"],
                "speaker_id": row["speaker_id"],
                "category": ";".join(category_list),
                "h1_mag_mel_cosine": p["h1_mag_mel_cosine"],
                "model_mel_cosine": p["model_mel_cosine"],
                "delta_mel_cosine": p["delta_mel_cosine"],
                "h1_mag_corr_envelope": p["h1_mag_corr_envelope"],
                "model_corr_envelope": p["model_corr_envelope"],
                "delta_corr_envelope": p["delta_corr_envelope"],
                "comparison_png_path": str(comparison_png),
                "target_wav_path": str(target_wav),
                "h1_mag_wav_path": str(h1_wav),
                "hilbert_wav_path": str(hilbert_wav),
                "restored_wav_path": str(restored_wav),
            }
        )
    selected_csv = paths["visual_examples"] / "selected_examples.csv"
    write_selected_examples_csv(selected_csv, selected_rows)
    return str(selected_csv), wav_recommendations


def _select_split_examples(
    metric_rows: list[dict[str, Any]],
    per_category: int = 3,
    per_scene_min: int = 0,
    per_speaker_min: int = 0,
) -> dict[str, list[str]]:
    paired = paired_improvement_rows(metric_rows)
    by_delta = sorted(paired, key=lambda row: float(row["delta_mel_cosine"]))
    by_model = sorted(paired, key=lambda row: float(row["model_mel_cosine"]))
    by_abs_delta = sorted(paired, key=lambda row: abs(float(row["delta_mel_cosine"])))
    selected = {
        "best_improvement": [row["sample_id"] for row in by_delta[-per_category:]],
        "worst_degradation": [row["sample_id"] for row in by_delta[:per_category]],
        "median_cases": [row["sample_id"] for row in by_abs_delta[:per_category]],
        "best_model": [row["sample_id"] for row in by_model[-per_category:]],
        "worst_model": [row["sample_id"] for row in by_model[:per_category]],
    }
    if per_scene_min > 0:
        by_scene: dict[str, list[dict[str, Any]]] = {}
        for row in paired:
            by_scene.setdefault(str(row.get("scene_id", "unknown")), []).append(row)
        for scene_id, rows in by_scene.items():
            rows_sorted = sorted(rows, key=lambda row: float(row["model_mel_cosine"]), reverse=True)
            selected[f"per_scene:{scene_id}"] = [row["sample_id"] for row in rows_sorted[:per_scene_min]]
    if per_speaker_min > 0:
        by_speaker: dict[str, list[dict[str, Any]]] = {}
        for row in paired:
            by_speaker.setdefault(str(row.get("speaker_id", "unknown")), []).append(row)
        for speaker_id, rows in by_speaker.items():
            rows_sorted = sorted(rows, key=lambda row: float(row["model_mel_cosine"]), reverse=True)
            selected[f"per_speaker:{speaker_id}"] = [row["sample_id"] for row in rows_sorted[:per_speaker_min]]
    return selected


def make_examples_by_split(
    cfg: dict[str, Any],
    model: nn.Module,
    manifest_rows: dict[str, dict[str, str]],
    split_metric_rows: dict[str, list[dict[str, Any]]],
    paths: dict[str, Path],
    device: torch.device,
) -> tuple[str, list[str]]:
    sample_rate = int(cfg["dataset"].get("sample_rate", 16000))
    rows_out: list[dict[str, Any]] = []
    wav_recommendations: list[str] = []
    vis_cfg = cfg.get("visualization", {})
    examples_per_split = dict(vis_cfg.get("examples_per_split", {}) or {})
    per_scene_min_by_split = dict(vis_cfg.get("examples_per_scene_min_by_split", {}) or {})
    per_speaker_min_by_split = dict(vis_cfg.get("examples_per_speaker_min_by_split", {}) or {})
    for split, metric_rows in split_metric_rows.items():
        per_category = int(examples_per_split.get(split, 3))
        per_scene_min = int(per_scene_min_by_split.get(split, 0))
        per_speaker_min = int(per_speaker_min_by_split.get(split, 0))
        selected = _select_split_examples(
            metric_rows,
            per_category=per_category,
            per_scene_min=per_scene_min,
            per_speaker_min=per_speaker_min,
        )
        categories = categories_by_sample(selected)
        paired = {row["sample_id"]: row for row in paired_improvement_rows(metric_rows)}
        for sample_id, category_list in sorted(categories.items()):
            row = manifest_rows[sample_id]
            arrays = load_arrays_for_example(cfg, model, row, device)
            prefix = f"{split}_{sample_id}"
            comparison_png = paths["visual_examples_by_split"] / f"{prefix}_comparison.png"
            target_wav = paths["prediction_examples_by_split"] / f"{prefix}_target.wav"
            h1_wav = paths["prediction_examples_by_split"] / f"{prefix}_h1_mag.wav"
            hilbert_wav = paths["prediction_examples_by_split"] / f"{prefix}_hilbert.wav"
            restored_wav = paths["prediction_examples_by_split"] / f"{prefix}_restored.wav"
            save_wav(target_wav, arrays["target"], sample_rate)
            save_wav(h1_wav, arrays["h1_mag"], sample_rate)
            save_wav(hilbert_wav, arrays["hilbert"], sample_rate)
            save_wav(restored_wav, arrays["restored"], sample_rate)
            wav_recommendations.extend([str(target_wav), str(h1_wav), str(hilbert_wav), str(restored_wav)])
            p = paired[sample_id]
            title = (
                f"{split} / {sample_id}\nscene={row['scene_id']} speaker={row['speaker_id']}\n"
                f"mel_cosine: {float(p['h1_mag_mel_cosine']):.4f} -> {float(p['model_mel_cosine']):.4f}\n"
                f"corr_envelope: {float(p['h1_mag_corr_envelope']):.4f} -> {float(p['model_corr_envelope']):.4f}\n"
                f"lsd: {float(p['h1_mag_lsd']):.4f} -> {float(p['model_lsd']):.4f}\n"
                f"si_sdr: {float(p['h1_mag_si_sdr']):.4f} -> {float(p['model_si_sdr']):.4f}"
            )
            save_example_plot(comparison_png, arrays, sample_rate, title)
            rows_out.append(
                {
                    "split": split,
                    "category": ";".join(category_list),
                    "sample_id": sample_id,
                    "case_id": row["case_id"],
                    "scene_id": row["scene_id"],
                    "speaker_id": row["speaker_id"],
                    "h1_mag_mel_cosine": p["h1_mag_mel_cosine"],
                    "model_mel_cosine": p["model_mel_cosine"],
                    "delta_mel_cosine": p["delta_mel_cosine"],
                    "h1_mag_corr_envelope": p["h1_mag_corr_envelope"],
                    "model_corr_envelope": p["model_corr_envelope"],
                    "delta_corr_envelope": p["delta_corr_envelope"],
                    "comparison_png_path": str(comparison_png),
                    "target_wav_path": str(target_wav),
                    "h1_mag_wav_path": str(h1_wav),
                    "hilbert_wav_path": str(hilbert_wav),
                    "restored_wav_path": str(restored_wav),
                }
            )
    path = paths["visual_examples_by_split"] / "selected_examples_by_split.csv"
    fieldnames = [
        "split",
        "category",
        "sample_id",
        "case_id",
        "scene_id",
        "speaker_id",
        "h1_mag_mel_cosine",
        "model_mel_cosine",
        "delta_mel_cosine",
        "h1_mag_corr_envelope",
        "model_corr_envelope",
        "delta_corr_envelope",
        "comparison_png_path",
        "target_wav_path",
        "h1_mag_wav_path",
        "hilbert_wav_path",
        "restored_wav_path",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows_out:
            writer.writerow(row)
    return str(path), wav_recommendations
