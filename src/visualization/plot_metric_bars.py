from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from src.evaluation.baseline_compare import finite_mean, paired_improvement_rows


def plot_overall_comparison(metric_rows: list[dict[str, Any]], path: Path) -> None:
    methods = ["h1_mag", "hilbert", "model_restored"]
    means = []
    for method in methods:
        rows = [row for row in metric_rows if row["method"] == method]
        means.append(finite_mean(rows, "mel_cosine"))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 5), constrained_layout=True)
    ax.bar(methods, means, color=["#6f8ab7", "#89a56f", "#c1735d"])
    ax.set_ylabel("mean mel_cosine")
    ax.set_title("Overall metric comparison")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _group_model(metric_rows: list[dict[str, Any]], group_key: str) -> tuple[list[str], list[float]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in metric_rows:
        if row["method"] == "model_restored":
            groups[row[group_key]].append(row)
    keys = sorted(groups)
    return keys, [finite_mean(groups[key], "mel_cosine") for key in keys]


def plot_metric_by_group(metric_rows: list[dict[str, Any]], group_key: str, path: Path) -> None:
    labels, values = _group_model(metric_rows, group_key)
    if not labels:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(max(8, len(labels) * 1.2), 5), constrained_layout=True)
    ax.bar(range(len(labels)), values, color="#5f9c9b")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=35, ha="right")
    ax.set_ylabel("model mel_cosine")
    ax.set_title(f"Model metric by {group_key}")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_improvement_by_scene(metric_rows: list[dict[str, Any]], path: Path) -> None:
    paired = paired_improvement_rows(metric_rows)
    groups: dict[str, list[float]] = defaultdict(list)
    for row in paired:
        groups[row["scene_id"]].append(float(row["delta_mel_cosine"]))
    labels = sorted(groups)
    values = [float(np.mean(groups[label])) for label in labels]
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(max(8, len(labels) * 1.2), 5), constrained_layout=True)
    ax.bar(range(len(labels)), values, color="#8a7fb2")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=35, ha="right")
    ax.set_ylabel("model - H1_mag mel_cosine")
    ax.set_title("Improvement by scene")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_improvement_scatter(metric_rows: list[dict[str, Any]], path: Path) -> None:
    paired = paired_improvement_rows(metric_rows)
    x = [float(row["h1_mag_mel_cosine"]) for row in paired]
    y = [float(row["model_mel_cosine"]) for row in paired]
    if not x:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 6), constrained_layout=True)
    ax.scatter(x, y, s=22, alpha=0.75, color="#c1735d")
    lo = min(min(x), min(y))
    hi = max(max(x), max(y))
    ax.plot([lo, hi], [lo, hi], color="black", linestyle="--", linewidth=1)
    ax.set_xlabel("H1_mag mel_cosine")
    ax.set_ylabel("Model mel_cosine")
    ax.set_title("Baseline vs model scatter")
    fig.savefig(path, dpi=150)
    plt.close(fig)
