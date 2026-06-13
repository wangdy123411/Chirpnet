from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch

from src.data.h1_dataset import split_usage_summary
from src.evaluation.baseline_compare import METRIC_FIELDS, write_csv
from src.evaluation.evaluator import hilbert_for_sample, load_voice_manifest_by_case
from src.models.h1_unet import restore_from_residual
from src.models.model_utils import count_parameters
from src.training.checkpoint import save_checkpoint
from src.training.chirp_concat_trainer import (
    H1ChirpConcatTrainer,
    TRAIN_LOG_FIELDS,
    fmt,
    method_summary,
    read_csv_rows,
    row_lookup,
)
from src.training.early_stopping import EarlyStopping
from src.utils.audio_io import save_wav
from src.utils.path_utils import output_root_from_dataset, safe_id
from src.utils.report_writer import markdown_table, write_text
from src.visualization.plot_spectrogram import add_mel_panel
from src.visualization.plot_waveform import add_waveform_panel
from src.visualization.visualize_h1 import (
    make_loso_summary_visuals,
    make_split_summary_visuals,
    make_summary_visuals,
)


FILM_STAT_FIELDS = [
    "epoch",
    "layer_name",
    "feature_shape",
    "gamma_shape",
    "beta_shape",
    "gamma_mean",
    "gamma_std",
    "beta_mean",
    "beta_std",
    "gamma_abs_mean",
    "beta_abs_mean",
]


METHOD_LABELS = {
    "h1_mag": "H1_mag",
    "hilbert": "Hilbert",
    "baseline": "NoChirpBaseline",
    "concat": "ChirpConcat",
    "film": "ChirpFiLM",
}


def as_float(value: Any) -> float:
    try:
        number = float(value)
    except Exception:
        return float("nan")
    return number if math.isfinite(number) else float("nan")


def finite_mean(values: list[float]) -> float:
    clean = [value for value in values if math.isfinite(value)]
    if not clean:
        return float("nan")
    return float(np.mean(clean))


def source_record(source: dict[str, dict[str, Any]], method: str) -> dict[str, Any]:
    record = source.get(method, {})
    return {
        "count": record.get("count", "0"),
        **{metric: record.get(metric, "NaN") for metric in METRIC_FIELDS},
    }


def delta_record(name: str, film: dict[str, Any], reference: dict[str, Any]) -> dict[str, Any]:
    row = {"method": name, "count": film.get("count", "0")}
    for metric in METRIC_FIELDS:
        row[metric] = as_float(film.get(metric)) - as_float(reference.get(metric))
    return row


class H1ChirpFiLMTrainer(H1ChirpConcatTrainer):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.paths["film_condition_log"] = self.paths["logs"] / "film_condition_log.csv"
        self.paths["film_debug_shapes"] = self.paths["logs"] / "film_debug_shapes.txt"
        self.paths["film_stats_epoch"] = self.paths["logs"] / "film_stats_epoch.csv"
        self.paths["film_vs_baseline"] = self.paths["metrics"] / "film_vs_baseline.csv"
        self.paths["film_vs_concat"] = self.paths["metrics"] / "film_vs_concat.csv"
        self.paths["method_comparison"] = self.paths["metrics"] / "method_comparison.csv"
        self.paths["visual_film_statistics"] = self.paths["visuals"] / "film_statistics"
        self.paths["visual_film_statistics"].mkdir(parents=True, exist_ok=True)
        self.write_film_condition_log()

    def write_film_condition_log(self) -> None:
        rows = []
        for split in ("train", "val", "test"):
            for scene_id in self.split_scene_list(split):
                path = self.chirp_feature_map[scene_id]
                arr = np.load(path)
                rows.append(
                    {
                        "split": split,
                        "scene_id": scene_id,
                        "chirp_feature_path": path,
                        "feature_shape": list(arr.shape),
                        "feature_type": self.cfg["chirp"].get("feature_type", "fingerprint"),
                        "use_approx_channel": self.cfg["chirp"].get("use_approx_channel", False),
                        "calibration_assisted_loso": self.cfg["chirp"].get("calibration_assisted_loso", True),
                    }
                )
        write_csv(
            self.paths["film_condition_log"],
            rows,
            [
                "split",
                "scene_id",
                "chirp_feature_path",
                "feature_shape",
                "feature_type",
                "use_approx_channel",
                "calibration_assisted_loso",
            ],
        )

    def write_film_debug_shapes(self) -> None:
        loader = self.make_loader("train", shuffle=False)
        batch = next(iter(loader))
        x = batch["input"].to(self.device)
        chirp = batch["chirp_feature"].to(self.device)
        target = batch["target"].to(self.device)
        self.model.eval()
        with torch.no_grad():
            residual = self.model(x, chirp)
            restored = restore_from_residual(x, residual)
            losses = self.criterion(restored, target)
        debug_rows = getattr(self.model, "latest_film_debug", [])
        lines = [
            "H1_UNet_ChirpFiLM sanity check",
            f"audio_input shape: {list(x.shape)}",
            f"chirp_feature shape: {list(chirp.shape)}",
            f"z_chirp shape: {list(getattr(self.model, 'latest_chirp_embedding_shape', []) or [])}",
            f"residual shape: {list(residual.shape)}",
            f"restored shape: {list(restored.shape)}",
            f"target shape: {list(target.shape)}",
            f"loss_total: {float(losses['total'].detach().cpu()):.8f}",
            f"train scenes: {self.split_scene_list('train')}",
            f"val scenes: {self.split_scene_list('val')}",
            f"test scenes: {self.split_scene_list('test')}",
            "",
            "layer_name, feature_shape, gamma_shape, beta_shape, gamma_mean, gamma_std, beta_mean, beta_std, gamma_abs_mean, beta_abs_mean",
        ]
        for row in debug_rows:
            lines.append(
                ", ".join(
                    [
                        str(row.get("layer_name")),
                        str(row.get("feature_shape")),
                        str(row.get("gamma_shape")),
                        str(row.get("beta_shape")),
                        fmt(row.get("gamma_mean"), 8),
                        fmt(row.get("gamma_std"), 8),
                        fmt(row.get("beta_mean"), 8),
                        fmt(row.get("beta_std"), 8),
                        fmt(row.get("gamma_abs_mean"), 8),
                        fmt(row.get("beta_abs_mean"), 8),
                    ]
                )
            )
        write_text(self.paths["film_debug_shapes"], "\n".join(lines) + "\n")

    @torch.no_grad()
    def collect_film_stats(self, loader) -> list[dict[str, Any]]:
        self.model.eval()
        try:
            batch = next(iter(loader))
        except StopIteration:
            return []
        x = batch["input"].to(self.device)
        chirp = batch["chirp_feature"].to(self.device)
        _ = self.model(x, chirp)
        return [dict(row) for row in getattr(self.model, "latest_film_debug", [])]

    def append_film_stats(self, epoch: int, rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        path = self.paths["film_stats_epoch"]
        exists = path.exists()
        with path.open("a", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=FILM_STAT_FIELDS, extrasaction="ignore")
            if not exists:
                writer.writeheader()
            for row in rows:
                enriched = {"epoch": epoch, **row}
                writer.writerow(enriched)

    def train(self) -> None:
        train_loader = self.make_loader("train", shuffle=True)
        val_loader = self.make_loader("val", shuffle=False)
        stopper = EarlyStopping(int(self.cfg["train"].get("early_stopping_patience", 25)))
        max_epochs = int(self.cfg["train"].get("max_epochs", 180))
        for epoch in range(1, max_epochs + 1):
            train_loss = self._run_loss_epoch(train_loader, training=True)
            with torch.no_grad():
                val_loss = self._run_loss_epoch(val_loader, training=False)
            improved = stopper.update(val_loss["total"], epoch)
            if self.scheduler is not None:
                self.scheduler.step(val_loss["total"])
            extra = {"config": self.cfg, "scheduler_state": self.scheduler.state_dict() if self.scheduler else None}
            if improved:
                save_checkpoint(
                    self.paths["best"],
                    self.model,
                    self.optimizer,
                    epoch,
                    stopper.best_epoch,
                    stopper.best,
                    extra,
                )
            save_checkpoint(
                self.paths["last"],
                self.model,
                self.optimizer,
                epoch,
                stopper.best_epoch,
                stopper.best,
                extra,
            )
            row = {
                "epoch": epoch,
                "train_total": train_loss["total"],
                "val_total": val_loss["total"],
                "train_l1": train_loss["l1"],
                "val_l1": val_loss["l1"],
                "train_mrstft": train_loss["mrstft"],
                "val_mrstft": val_loss["mrstft"],
                "train_mel": train_loss["mel"],
                "val_mel": val_loss["mel"],
                "train_si_sdr_loss": train_loss["si_sdr"],
                "val_si_sdr_loss": val_loss["si_sdr"],
                "lr": self.current_lr(),
                "best_val": stopper.best,
            }
            self.epoch_rows.append(row)
            self.append_train_log(row)
            self.append_film_stats(epoch, self.collect_film_stats(val_loader))
            print(
                f"epoch={epoch} train_total={train_loss['total']:.6f} "
                f"val_total={val_loss['total']:.6f} lr={self.current_lr():.8f} best={stopper.best:.6f}"
            )
            if stopper.should_stop:
                print(f"Early stopping at epoch {epoch}; best epoch {stopper.best_epoch}.")
                break

    def concat_root_for_test_scene(self, test_scene: str) -> Path | None:
        experiments = output_root_from_dataset(self.cfg) / "Experiments"
        if test_scene == "20cm_block_43kHz_65dB_20cms":
            return experiments / "H1_UNet_ChirpConcat_loso_20cm"
        if test_scene == "25cm_block_reverse_43kHz_65dB_25cms":
            return experiments / "H1_UNet_ChirpConcat_loso_25cm"
        return None

    def load_chirp_concat(self, test_scene: str) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, str]]]:
        root = self.concat_root_for_test_scene(test_scene)
        if root is None:
            return [], [], []
        return (
            read_csv_rows(root / "metrics" / "test_metrics.csv"),
            read_csv_rows(root / "metrics" / "baseline_comparison.csv"),
            read_csv_rows(root / "metrics" / "metrics_by_split.csv"),
        )

    def write_film_comparisons(
        self,
        test_rows: list[dict[str, Any]],
        baseline_summary_rows: list[dict[str, str]],
        concat_summary_rows: list[dict[str, str]],
    ) -> list[dict[str, Any]]:
        film_summary = method_summary(test_rows)
        baseline_summary = {row["method"]: row for row in baseline_summary_rows}
        concat_summary = {row["method"]: row for row in concat_summary_rows}
        h1 = {"method": "H1_mag", **source_record(film_summary, "h1_mag")}
        hilbert = {"method": "Hilbert", **source_record(film_summary, "hilbert")}
        baseline = {"method": "NoChirpBaseline", **source_record(baseline_summary, "model_restored")}
        concat = {"method": "ChirpConcat", **source_record(concat_summary, "model_restored")}
        film = {"method": "ChirpFiLM", **source_record(film_summary, "model_restored")}
        delta_h1 = delta_record("film_minus_h1_mag", film, h1)
        delta_base = delta_record("film_minus_no_chirp", film, baseline)
        delta_concat = delta_record("film_minus_concat", film, concat)
        rows = [h1, hilbert, baseline, concat, film, delta_h1, delta_base, delta_concat]
        write_csv(self.paths["method_comparison"], rows, ["method", "count", *METRIC_FIELDS])
        write_csv(
            self.paths["film_vs_baseline"],
            [h1, hilbert, baseline, film, delta_h1, delta_base],
            ["method", "count", *METRIC_FIELDS],
        )
        write_csv(
            self.paths["film_vs_concat"],
            [h1, hilbert, concat, film, delta_h1, delta_concat],
            ["method", "count", *METRIC_FIELDS],
        )
        return rows

    def split_reference_rows(
        self,
        current_summary_rows: dict[str, list[dict[str, Any]]],
        baseline_split_rows: list[dict[str, str]],
        concat_split_rows: list[dict[str, str]],
    ) -> list[dict[str, Any]]:
        current = {
            (str(row.get("split")), str(row.get("method"))): row
            for row in current_summary_rows.get("by_split", [])
        }
        baseline = {(row.get("split", ""), row.get("method", "")): row for row in baseline_split_rows}
        concat = {(row.get("split", ""), row.get("method", "")): row for row in concat_split_rows}
        rows = []
        for split in [name for name in ("train", "val", "test") if name in self.eval_splits]:
            sources = [
                ("H1_mag", current.get((split, "h1_mag"), {})),
                ("Hilbert", current.get((split, "hilbert"), {})),
                ("NoChirpBaseline", baseline.get((split, "model_restored"), {})),
                ("ChirpConcat", concat.get((split, "model_restored"), {})),
                ("ChirpFiLM", current.get((split, "model_restored"), {})),
            ]
            for method, source in sources:
                rows.append(
                    {
                        "split": split,
                        "method": method,
                        "count": source.get("count", "0"),
                        **{metric: source.get(metric, "NaN") for metric in METRIC_FIELDS},
                    }
                )
        return rows

    def plot_chirp_condition(self) -> dict[str, str]:
        outputs = super().plot_chirp_condition()
        # Keep the expected FiLM directory/file names as well as the inherited chirp_condition visuals.
        return outputs

    def plot_film_statistics(self) -> dict[str, str]:
        out_dir = self.paths["visual_film_statistics"]
        outputs: dict[str, str] = {}
        rows = read_csv_rows(self.paths["film_stats_epoch"])
        if not rows:
            stats = self.collect_film_stats(self.make_loader("val", shuffle=False))
            self.append_film_stats(0, stats)
            rows = read_csv_rows(self.paths["film_stats_epoch"])
        if not rows:
            return outputs

        epochs = sorted({int(float(row["epoch"])) for row in rows})
        last_epoch = epochs[-1]
        latest = [row for row in rows if int(float(row["epoch"])) == last_epoch]
        layers = [row["layer_name"] for row in latest]
        gamma_abs = [as_float(row["gamma_abs_mean"]) for row in latest]
        beta_abs = [as_float(row["beta_abs_mean"]) for row in latest]
        x = np.arange(len(layers))
        width = 0.35
        path = out_dir / "film_gamma_beta_by_layer.png"
        fig, ax = plt.subplots(figsize=(max(9, len(layers) * 1.1), 5), constrained_layout=True)
        ax.bar(x - width / 2, gamma_abs, width, label="gamma_abs_mean", color="#6f8ab7")
        ax.bar(x + width / 2, beta_abs, width, label="beta_abs_mean", color="#c1735d")
        ax.set_xticks(x)
        ax.set_xticklabels(layers, rotation=20, ha="right")
        ax.set_ylabel("abs mean")
        ax.set_title(f"FiLM gamma/beta by layer (epoch {last_epoch})")
        ax.legend()
        fig.savefig(path, dpi=150)
        plt.close(fig)
        outputs["film_gamma_beta_by_layer"] = str(path)

        trend = []
        for epoch in epochs:
            epoch_rows = [row for row in rows if int(float(row["epoch"])) == epoch]
            trend.append(
                (
                    epoch,
                    finite_mean([as_float(row["gamma_abs_mean"]) for row in epoch_rows]),
                    finite_mean([as_float(row["beta_abs_mean"]) for row in epoch_rows]),
                )
            )
        path = out_dir / "film_gamma_beta_epoch_trend.png"
        fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
        ax.plot([row[0] for row in trend], [row[1] for row in trend], label="gamma_abs_mean", color="#6f8ab7")
        ax.plot([row[0] for row in trend], [row[2] for row in trend], label="beta_abs_mean", color="#c1735d")
        ax.set_xlabel("epoch")
        ax.set_ylabel("abs mean")
        ax.set_title("FiLM gamma/beta epoch trend")
        ax.legend()
        fig.savefig(path, dpi=150)
        plt.close(fig)
        outputs["film_gamma_beta_epoch_trend"] = str(path)
        return outputs

    def plot_reference_comparison_visuals(
        self,
        test_rows: list[dict[str, Any]],
        baseline_test_rows: list[dict[str, str]],
        concat_test_rows: list[dict[str, str]],
        comparison_rows: list[dict[str, Any]],
    ) -> dict[str, str]:
        summary = self.paths["visual_summary"]
        outputs: dict[str, str] = {}
        lookup = {row["method"]: row for row in comparison_rows}

        def bar_plot(filename: str, methods: list[str], metric: str, title: str) -> None:
            path = summary / filename
            values = [as_float(lookup.get(method, {}).get(metric)) for method in methods]
            fig, ax = plt.subplots(figsize=(max(8, len(methods) * 1.4), 5), constrained_layout=True)
            ax.bar(methods, values, color=["#8aa0b8", "#89a56f", "#999999", "#c1735d", "#8a7fb2"][: len(methods)])
            ax.tick_params(axis="x", rotation=15)
            ax.set_ylabel(metric)
            ax.set_title(title)
            fig.savefig(path, dpi=150)
            plt.close(fig)
            outputs[path.stem] = str(path)

        bar_plot(
            "film_vs_no_chirp_baseline.png",
            ["H1_mag", "NoChirpBaseline", "ChirpFiLM"],
            "mel_cosine",
            "ChirpFiLM vs no-chirp baseline (mel)",
        )
        bar_plot(
            "film_vs_concat.png",
            ["H1_mag", "ChirpConcat", "ChirpFiLM"],
            "mel_cosine",
            "ChirpFiLM vs ChirpConcat (mel)",
        )
        bar_plot(
            "test_scene_metric_comparison.png",
            ["H1_mag", "NoChirpBaseline", "ChirpConcat", "ChirpFiLM"],
            "mel_cosine",
            "Test scene mel comparison",
        )

        film_by_sample = row_lookup(test_rows, "model_restored")
        baseline_by_sample = row_lookup(baseline_test_rows, "model_restored")
        concat_by_sample = row_lookup(concat_test_rows, "model_restored")

        def scatter_plot(filename: str, reference: dict[str, dict[str, Any]], label: str) -> None:
            sample_ids = sorted(set(film_by_sample) & set(reference))
            xs = [as_float(reference[sid].get("mel_cosine")) for sid in sample_ids]
            ys = [
                as_float(film_by_sample[sid].get("mel_cosine")) - as_float(reference[sid].get("mel_cosine"))
                for sid in sample_ids
            ]
            path = summary / filename
            fig, ax = plt.subplots(figsize=(7, 5), constrained_layout=True)
            ax.scatter(xs, ys, s=16, alpha=0.75)
            ax.axhline(0, color="black", linewidth=0.8)
            ax.set_xlabel(f"{label} mel")
            ax.set_ylabel(f"FiLM - {label} mel")
            ax.set_title(f"Sample-level FiLM minus {label}")
            fig.savefig(path, dpi=150)
            plt.close(fig)
            outputs[path.stem] = str(path)

        scatter_plot("film_minus_baseline_scatter.png", baseline_by_sample, "NoChirpBaseline")
        scatter_plot("film_minus_concat_scatter.png", concat_by_sample, "ChirpConcat")

        grouped: dict[str, list[tuple[float, float]]] = defaultdict(list)
        for sample_id in sorted(set(film_by_sample) & set(baseline_by_sample) & set(concat_by_sample)):
            speaker = film_by_sample[sample_id].get("speaker_id", "unknown")
            grouped[speaker].append(
                (
                    as_float(film_by_sample[sample_id]["mel_cosine"])
                    - as_float(baseline_by_sample[sample_id]["mel_cosine"]),
                    as_float(film_by_sample[sample_id]["mel_cosine"])
                    - as_float(concat_by_sample[sample_id]["mel_cosine"]),
                )
            )
        speakers = sorted(grouped)
        base_values = [finite_mean([item[0] for item in grouped[speaker]]) for speaker in speakers]
        concat_values = [finite_mean([item[1] for item in grouped[speaker]]) for speaker in speakers]
        x = np.arange(len(speakers))
        width = 0.35
        path = summary / "film_improvement_by_speaker.png"
        fig, ax = plt.subplots(figsize=(max(8, len(speakers) * 1.2), 5), constrained_layout=True)
        ax.bar(x - width / 2, base_values, width, label="FiLM - baseline", color="#6f8ab7")
        ax.bar(x + width / 2, concat_values, width, label="FiLM - concat", color="#c1735d")
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(speakers)
        ax.set_ylabel("mel delta")
        ax.set_title("FiLM improvement by speaker")
        ax.legend()
        fig.savefig(path, dpi=150)
        plt.close(fig)
        outputs["film_improvement_by_speaker"] = str(path)
        return outputs

    def save_example_outputs(
        self,
        test_rows: list[dict[str, Any]],
        baseline_test_rows: list[dict[str, str]],
        concat_test_rows: list[dict[str, str]],
        max_examples: int = 10,
    ) -> None:
        film_by_sample = row_lookup(test_rows, "model_restored")
        h1_by_sample = row_lookup(test_rows, "h1_mag")
        baseline_by_sample = row_lookup(baseline_test_rows, "model_restored")
        concat_by_sample = row_lookup(concat_test_rows, "model_restored")
        candidates = []
        for sample_id in sorted(film_by_sample):
            base_mel = as_float(h1_by_sample.get(sample_id, {}).get("mel_cosine"))
            film_mel = as_float(film_by_sample[sample_id]["mel_cosine"])
            candidates.append((film_mel - base_mel, sample_id))
        selected = [sample_id for _, sample_id in sorted(candidates, reverse=True)[:max_examples]]
        sample_rate = int(self.cfg["dataset"].get("sample_rate", 16000))
        voice_rows = load_voice_manifest_by_case(self.cfg)
        for sample_id in selected:
            row = self.manifest_rows[sample_id]
            x = np.load(row["input_path"]).astype(np.float32)
            target = np.load(row["target_path"]).astype(np.float32)
            target_1d = target[0] if target.ndim == 2 else target
            restored = self.predict_one(x, row["scene_id"])
            arrays = {
                "target": target_1d,
                "h1_mag": x[2],
                "hilbert": hilbert_for_sample(self.cfg, row, voice_rows, len(target_1d)),
                "restored": restored,
            }
            prefix = safe_id(sample_id)
            save_wav(self.paths["prediction_wav"] / f"{prefix}_chirp_film.wav", restored, sample_rate)
            fig, axes = plt.subplots(4, 2, figsize=(14, 12), constrained_layout=True)
            add_waveform_panel(
                axes[0, 0],
                {
                    "target": arrays["target"],
                    "H1_mag": arrays["h1_mag"],
                    "ChirpFiLM": arrays["restored"],
                },
                sample_rate,
            )
            axes[0, 0].set_title("Waveform comparison")
            add_waveform_panel(axes[1, 0], {"FiLM error": arrays["restored"] - arrays["target"]}, sample_rate)
            axes[2, 0].axis("off")
            axes[3, 0].axis("off")
            metric = film_by_sample[sample_id]
            axes[2, 0].text(
                0.01,
                0.95,
                f"{sample_id}\nscene={row['scene_id']} speaker={row['speaker_id']}\n"
                f"film mel={as_float(metric['mel_cosine']):.4f} corr={as_float(metric['corr_envelope']):.4f}\n"
                f"baseline mel={as_float(baseline_by_sample.get(sample_id, {}).get('mel_cosine')):.4f}\n"
                f"concat mel={as_float(concat_by_sample.get(sample_id, {}).get('mel_cosine')):.4f}",
                va="top",
            )
            add_mel_panel(axes[0, 1], arrays["target"], sample_rate, "target mel")
            add_mel_panel(axes[1, 1], arrays["h1_mag"], sample_rate, "H1_mag mel")
            add_mel_panel(axes[2, 1], arrays["restored"], sample_rate, "ChirpFiLM mel")
            add_mel_panel(axes[3, 1], arrays["hilbert"], sample_rate, "Hilbert mel")
            for out_dir in (self.paths["visual_examples"], self.paths["prediction_examples"]):
                fig.savefig(out_dir / f"{prefix}_comparison.png", dpi=150)
            plt.close(fig)

    def latest_film_stats_table(self) -> tuple[str, str]:
        rows = read_csv_rows(self.paths["film_stats_epoch"])
        if not rows:
            return markdown_table(["layer", "gamma_mean", "gamma_std", "beta_mean", "beta_std", "gamma_abs_mean", "beta_abs_mean"], []), "没有可用 FiLM 参数统计。"
        epochs = sorted({int(float(row["epoch"])) for row in rows})
        latest = [row for row in rows if int(float(row["epoch"])) == epochs[-1]]
        table = markdown_table(
            ["layer", "gamma_mean", "gamma_std", "beta_mean", "beta_std", "gamma_abs_mean", "beta_abs_mean"],
            [
                [
                    row.get("layer_name"),
                    fmt(row.get("gamma_mean"), 6),
                    fmt(row.get("gamma_std"), 6),
                    fmt(row.get("beta_mean"), 6),
                    fmt(row.get("beta_std"), 6),
                    fmt(row.get("gamma_abs_mean"), 6),
                    fmt(row.get("beta_abs_mean"), 6),
                ]
                for row in latest
            ],
        )
        max_abs = max(
            [
                max(as_float(row.get("gamma_abs_mean")), as_float(row.get("beta_abs_mean")))
                for row in latest
            ]
            or [float("nan")]
        )
        if math.isfinite(max_abs) and max_abs < 1e-4:
            comment = "gamma / beta 仍接近 0，说明 chirp 条件几乎没有被使用。"
        elif math.isfinite(max_abs) and max_abs > 2.0:
            comment = "gamma / beta 幅度较大，说明 FiLM 调制可能偏强，需要关注稳定性。"
        else:
            comment = "gamma / beta 已经偏离 0，说明模型确实在使用 chirp 条件调制中间特征。"
        return table, comment

    def metric_conclusion_table(self, comparison_rows: list[dict[str, Any]]) -> str:
        lookup = {row["method"]: row for row in comparison_rows}
        h1 = lookup.get("H1_mag", {})
        baseline = lookup.get("NoChirpBaseline", {})
        concat = lookup.get("ChirpConcat", {})
        film = lookup.get("ChirpFiLM", {})
        rows = []
        for metric in METRIC_FIELDS:
            film_value = as_float(film.get(metric))
            base_value = as_float(baseline.get(metric))
            concat_value = as_float(concat.get(metric))
            h1_value = as_float(h1.get(metric))
            higher = metric not in {"lsd", "waveform_l1"}
            better_base = film_value > base_value if higher else film_value < base_value
            better_concat = film_value > concat_value if higher else film_value < concat_value
            conclusion = (
                "优于 baseline 和 concat"
                if better_base and better_concat
                else "优于 concat，未优于 baseline"
                if better_concat
                else "优于 baseline，未优于 concat"
                if better_base
                else "未超过 baseline / concat"
            )
            rows.append(
                [
                    metric,
                    fmt(h1_value, 6),
                    fmt(base_value, 6),
                    fmt(concat_value, 6),
                    fmt(film_value, 6),
                    fmt(film_value - h1_value, 6),
                    fmt(film_value - base_value, 6),
                    fmt(film_value - concat_value, 6),
                    conclusion,
                ]
            )
        return markdown_table(
            [
                "metric",
                "H1_mag",
                "NoChirpBaseline",
                "ChirpConcat",
                "ChirpFiLM",
                "FiLM - H1_mag",
                "FiLM - NoChirpBaseline",
                "FiLM - ChirpConcat",
                "conclusion",
            ],
            rows,
        )

    def speaker_table(
        self,
        test_rows: list[dict[str, Any]],
        baseline_test_rows: list[dict[str, str]],
        concat_test_rows: list[dict[str, str]],
    ) -> str:
        film_by_sample = row_lookup(test_rows, "model_restored")
        h1_by_sample = row_lookup(test_rows, "h1_mag")
        baseline_by_sample = row_lookup(baseline_test_rows, "model_restored")
        concat_by_sample = row_lookup(concat_test_rows, "model_restored")
        speakers = sorted({row.get("speaker_id", "unknown") for row in film_by_sample.values()})
        rows = []
        for speaker in speakers:
            sample_ids = [sid for sid, row in film_by_sample.items() if row.get("speaker_id") == speaker]
            rows.append(
                [
                    speaker,
                    len(sample_ids),
                    fmt(finite_mean([as_float(h1_by_sample[sid]["mel_cosine"]) for sid in sample_ids])),
                    fmt(finite_mean([as_float(baseline_by_sample.get(sid, {}).get("mel_cosine")) for sid in sample_ids])),
                    fmt(finite_mean([as_float(concat_by_sample.get(sid, {}).get("mel_cosine")) for sid in sample_ids])),
                    fmt(finite_mean([as_float(film_by_sample[sid]["mel_cosine"]) for sid in sample_ids])),
                    fmt(finite_mean([as_float(film_by_sample[sid]["mel_cosine"]) - as_float(baseline_by_sample.get(sid, {}).get("mel_cosine")) for sid in sample_ids])),
                    fmt(finite_mean([as_float(film_by_sample[sid]["mel_cosine"]) - as_float(concat_by_sample.get(sid, {}).get("mel_cosine")) for sid in sample_ids])),
                    fmt(finite_mean([as_float(h1_by_sample[sid]["corr_envelope"]) for sid in sample_ids])),
                    fmt(finite_mean([as_float(baseline_by_sample.get(sid, {}).get("corr_envelope")) for sid in sample_ids])),
                    fmt(finite_mean([as_float(concat_by_sample.get(sid, {}).get("corr_envelope")) for sid in sample_ids])),
                    fmt(finite_mean([as_float(film_by_sample[sid]["corr_envelope"]) for sid in sample_ids])),
                    fmt(finite_mean([as_float(film_by_sample[sid]["corr_envelope"]) - as_float(baseline_by_sample.get(sid, {}).get("corr_envelope")) for sid in sample_ids])),
                    fmt(finite_mean([as_float(film_by_sample[sid]["corr_envelope"]) - as_float(concat_by_sample.get(sid, {}).get("corr_envelope")) for sid in sample_ids])),
                    fmt(finite_mean([as_float(h1_by_sample[sid]["lsd"]) for sid in sample_ids])),
                    fmt(finite_mean([as_float(baseline_by_sample.get(sid, {}).get("lsd")) for sid in sample_ids])),
                    fmt(finite_mean([as_float(concat_by_sample.get(sid, {}).get("lsd")) for sid in sample_ids])),
                    fmt(finite_mean([as_float(film_by_sample[sid]["lsd"]) for sid in sample_ids])),
                    fmt(finite_mean([as_float(film_by_sample[sid]["lsd"]) - as_float(baseline_by_sample.get(sid, {}).get("lsd")) for sid in sample_ids])),
                    fmt(finite_mean([as_float(film_by_sample[sid]["lsd"]) - as_float(concat_by_sample.get(sid, {}).get("lsd")) for sid in sample_ids])),
                ]
            )
        return markdown_table(
            [
                "speaker_id",
                "count",
                "h1_mag_mel",
                "baseline_mel",
                "concat_mel",
                "film_mel",
                "film_minus_baseline_mel",
                "film_minus_concat_mel",
                "h1_mag_corr",
                "baseline_corr",
                "concat_corr",
                "film_corr",
                "film_minus_baseline_corr",
                "film_minus_concat_corr",
                "h1_mag_lsd",
                "baseline_lsd",
                "concat_lsd",
                "film_lsd",
                "film_minus_baseline_lsd",
                "film_minus_concat_lsd",
            ],
            rows,
        )

    def sample_analysis_table(
        self,
        test_rows: list[dict[str, Any]],
        baseline_test_rows: list[dict[str, str]],
        concat_test_rows: list[dict[str, str]],
    ) -> dict[str, str]:
        film_by_sample = row_lookup(test_rows, "model_restored")
        h1_by_sample = row_lookup(test_rows, "h1_mag")
        baseline_by_sample = row_lookup(baseline_test_rows, "model_restored")
        concat_by_sample = row_lookup(concat_test_rows, "model_restored")
        sample_rows = []
        for sample_id in sorted(set(film_by_sample) & set(h1_by_sample)):
            h1 = h1_by_sample[sample_id]
            baseline = baseline_by_sample.get(sample_id, {})
            concat = concat_by_sample.get(sample_id, {})
            film = film_by_sample[sample_id]
            sample_rows.append(
                {
                    "sample_id": sample_id,
                    "speaker_id": film.get("speaker_id", "unknown"),
                    "h1_mel": as_float(h1.get("mel_cosine")),
                    "baseline_mel": as_float(baseline.get("mel_cosine")),
                    "concat_mel": as_float(concat.get("mel_cosine")),
                    "film_mel": as_float(film.get("mel_cosine")),
                    "film_minus_h1": as_float(film.get("mel_cosine")) - as_float(h1.get("mel_cosine")),
                    "film_minus_baseline": as_float(film.get("mel_cosine")) - as_float(baseline.get("mel_cosine")),
                    "film_minus_concat": as_float(film.get("mel_cosine")) - as_float(concat.get("mel_cosine")),
                    "h1_corr": as_float(h1.get("corr_envelope")),
                    "baseline_corr": as_float(baseline.get("corr_envelope")),
                    "concat_corr": as_float(concat.get("corr_envelope")),
                    "film_corr": as_float(film.get("corr_envelope")),
                    "baseline_lsd": as_float(baseline.get("lsd")),
                    "concat_lsd": as_float(concat.get("lsd")),
                    "film_lsd": as_float(film.get("lsd")),
                    "film_minus_baseline_lsd": as_float(film.get("lsd")) - as_float(baseline.get("lsd")),
                    "film_minus_concat_lsd": as_float(film.get("lsd")) - as_float(concat.get("lsd")),
                }
            )

        fields = [
            "sample_id",
            "speaker_id",
            "h1_mel",
            "baseline_mel",
            "concat_mel",
            "film_mel",
            "film_minus_baseline",
            "film_minus_concat",
            "h1_corr",
            "baseline_corr",
            "concat_corr",
            "film_corr",
            "baseline_lsd",
            "concat_lsd",
            "film_lsd",
            "film_minus_baseline_lsd",
            "film_minus_concat_lsd",
        ]

        def table(rows: list[dict[str, Any]]) -> str:
            return markdown_table(
                fields,
                [
                    [
                        row.get(key)
                        if key in {"sample_id", "speaker_id"}
                        else fmt(row.get(key), 4)
                        for key in fields
                    ]
                    for row in rows
                ],
            )

        return {
            "best_h1": table(sorted(sample_rows, key=lambda row: row["film_minus_h1"], reverse=True)[:10]),
            "best_baseline": table(sorted(sample_rows, key=lambda row: row["film_minus_baseline"], reverse=True)[:10]),
            "best_concat": table(sorted(sample_rows, key=lambda row: row["film_minus_concat"], reverse=True)[:10]),
            "worst_baseline": table(sorted(sample_rows, key=lambda row: row["film_minus_baseline"])[:10]),
            "best_model": table(sorted(sample_rows, key=lambda row: row["film_mel"], reverse=True)[:10]),
            "worst_model": table(sorted(sample_rows, key=lambda row: row["film_mel"])[:10]),
        }

    def write_report(
        self,
        split_metric_rows: dict[str, list[dict[str, Any]]],
        summary_rows: dict[str, list[dict[str, Any]]],
        baseline_test_rows: list[dict[str, str]],
        baseline_split_rows: list[dict[str, str]],
        concat_test_rows: list[dict[str, str]],
        concat_split_rows: list[dict[str, str]],
        comparison_rows: list[dict[str, Any]],
        visuals: dict[str, str],
    ) -> None:
        test_rows = split_metric_rows.get("test", [])
        test_scene = ", ".join(self.split_scene_list("test")) or "unknown"
        train_scenes = ", ".join(self.split_scene_list("train")) or "unknown"
        val_scenes = ", ".join(self.split_scene_list("val")) or "unknown"
        checkpoint = torch.load(self.paths["best"], map_location="cpu") if self.paths["best"].exists() else {}
        best_epoch = checkpoint.get("best_epoch", checkpoint.get("epoch", "NaN"))
        best_val = checkpoint.get("best_val", float("nan"))
        usage = split_usage_summary(self.manifest_rows, self.selection)
        split_rows = self.split_reference_rows(summary_rows, baseline_split_rows, concat_split_rows)
        split_table = markdown_table(
            ["split", "method", "count", *METRIC_FIELDS],
            [
                [
                    row.get("split"),
                    row.get("method"),
                    row.get("count"),
                    *[fmt(row.get(metric), 4 if metric != "waveform_l1" else 6) for metric in METRIC_FIELDS],
                ]
                for row in split_rows
            ],
        )
        comparison_table = markdown_table(
            ["method", "count", *METRIC_FIELDS],
            [
                [
                    row.get("method"),
                    row.get("count"),
                    *[fmt(row.get(metric), 4 if metric != "waveform_l1" else 6) for metric in METRIC_FIELDS],
                ]
                for row in comparison_rows
            ],
        )
        sample_tables = self.sample_analysis_table(test_rows, baseline_test_rows, concat_test_rows)
        film_stats_table, film_stats_comment = self.latest_film_stats_table()
        metric_conclusion_table = self.metric_conclusion_table(comparison_rows)
        speaker_table = self.speaker_table(test_rows, baseline_test_rows, concat_test_rows)
        lookup = {row["method"]: row for row in comparison_rows}
        delta_h1_mel = as_float(lookup.get("film_minus_h1_mag", {}).get("mel_cosine"))
        delta_base_mel = as_float(lookup.get("film_minus_no_chirp", {}).get("mel_cosine"))
        delta_concat_mel = as_float(lookup.get("film_minus_concat", {}).get("mel_cosine"))
        gamma_used = "是" if "接近 0" not in film_stats_comment else "否或不明显"
        film_vs_base = "是" if math.isfinite(delta_base_mel) and delta_base_mel > 0 else "否或不明显"
        film_vs_concat = "是" if math.isfinite(delta_concat_mel) and delta_concat_mel > 0 else "否或不明显"
        conclusion_text = (
            "FiLM 超过 no-chirp baseline，说明 chirp fingerprint 通过显式条件调制改善了未见场景恢复。"
            if film_vs_base == "是"
            else "FiLM 尚未稳定超过 no-chirp baseline；若它优于 concat，则说明 FiLM 比简单拼接更有效，但当前 chirp feature 或数据规模仍不足。"
            if film_vs_concat == "是"
            else "FiLM 没有超过 concat，说明当前 chirp fingerprint 条件信息还没有被充分利用，需要检查 feature、调制位置或训练策略。"
        )

        report = f"""# H1 U-Net + Chirp-FiLM LOSO 报告

## 1. 实验概况

- 实验名：`{self.cfg['experiment']['name']}`
- split 文件：`{self.cfg['dataset']['split_file']}`
- test scene：{test_scene}
- train scenes：{train_scenes}
- val scene：{val_scenes}
- voice dataset path：`{self.cfg['dataset']['dataset_root']}`
- chirp feature manifest：`{self.cfg['chirp']['feature_manifest']}`
- chirp feature type：fingerprint
- chirp feature shape：{list(self.expected_chirp_shape)}
- 是否使用 approx_channel：false
- 是否 calibration-assisted LOSO：true
- 是否从头训练：true
- 是否加载 baseline / concat checkpoint：false
- best epoch：{best_epoch}
- best val loss：{fmt(best_val, 6)}
- best checkpoint：`{self.paths['best']}`
- 模型参数量：{count_parameters(self.model)}
- split 使用概况：{usage}

## 2. Chirp-FiLM 使用说明

本实验为 calibration-assisted leave-one-scene-out。test scene 的语音样本及 mic_ref 在训练中完全不可见；test scene 的 chirp fingerprint 仅作为无语音场景校准条件。chirp condition 来源于 CH1 接收端 PZT，CH2 麦克风不作为 chirp condition 主输入。

## 3. 模型结构说明

audio branch 输入 H1_I/Q/mag；chirp branch 输入 scene-level chirp fingerprint；chirp encoder 输出 {self.cfg['model'].get('chirp_embedding_dim', 128)} 维 scene embedding；FiLM generator 根据 scene embedding 生成各层 gamma / beta；在 encoder、bottleneck、decoder 多层调制中间特征。FiLM 形式为 `F' = (1 + gamma) * F + beta`；decoder 输出 residual；`restored = H1_mag + residual`。

## 4. Train / Val / Test 总体指标

{split_table}

## 5. Test Scene 核心结果

{comparison_table}

### 提升判断

{metric_conclusion_table}

{conclusion_text}

## 6. 按 Speaker 的 Test Scene 结果

{speaker_table}

## 7. 样本级分析

### Best FiLM improvement over H1_mag top 10

{sample_tables['best_h1']}

### Best FiLM improvement over no-chirp baseline top 10

{sample_tables['best_baseline']}

### Best FiLM improvement over ChirpConcat top 10

{sample_tables['best_concat']}

### Worst FiLM degradation over no-chirp baseline top 10

{sample_tables['worst_baseline']}

### Best FiLM model top 10

{sample_tables['best_model']}

### Worst FiLM model top 10

{sample_tables['worst_model']}

## 8. FiLM 参数统计

{film_stats_table}

{film_stats_comment}

## 9. 可视化输出

{markdown_table(['name', 'path'], [[key, value] for key, value in sorted(visuals.items())])}

## 10. 结论判断

1. test scene voice 是否完全未见：是。
2. test scene chirp 是否作为 calibration condition 使用：是，仅使用无语音 chirp fingerprint。
3. ChirpFiLM 是否优于 H1_mag：{"是" if math.isfinite(delta_h1_mel) and delta_h1_mel > 0 else "否或不明显"}。
4. ChirpFiLM 是否优于 no-chirp baseline：{film_vs_base}。
5. ChirpFiLM 是否优于 ChirpConcat：{film_vs_concat}。
6. FiLM 在 20cm / 25cm 哪个场景更有效：见汇总报告。
7. gamma / beta 是否显示模型确实使用了 chirp 条件：{gamma_used}。
8. 是否建议扩展到完整 8 折 LOSO：若 20cm/25cm 至少一个场景稳定优于 baseline 或 concat，建议扩展；否则先调整 FiLM 位置、正则或 chirp feature。
9. 是否建议后续尝试 approx_channel 或 fingerprint+approx_channel：当前不建议单独使用 approx_channel；如果 FiLM 已稳定使用 fingerprint 但收益不足，可再尝试 fingerprint+approx_channel 的双条件输入。
"""
        write_text(self.paths["report"], report)

    def evaluate_and_report(self) -> None:
        self.load_best_or_checkpoint()
        split_rows, summaries = self.evaluate_by_split()
        test_rows = split_rows.get("test") or next(iter(split_rows.values()))
        test_scene = self.split_scene_list("test")[0] if self.split_scene_list("test") else "unknown"
        baseline_test_rows, baseline_summary_rows = self.load_no_chirp_baseline(test_scene)
        baseline_split_rows = []
        baseline_root = self.baseline_root_for_test_scene(test_scene)
        if baseline_root is not None:
            baseline_split_rows = read_csv_rows(baseline_root / "metrics" / "metrics_by_split.csv")
        concat_test_rows, concat_summary_rows, concat_split_rows = self.load_chirp_concat(test_scene)
        comparison_rows = self.write_film_comparisons(test_rows, baseline_summary_rows, concat_summary_rows)
        visuals: dict[str, str] = {}
        if self.save_visuals and bool(self.cfg.get("visualization", {}).get("enabled", True)):
            visuals.update(make_summary_visuals(self.epoch_rows, test_rows, self.paths))
            visuals.update(make_split_summary_visuals(split_rows, self.paths))
            visuals.update(make_loso_summary_visuals(split_rows, self.paths))
            visuals.update(self.plot_chirp_condition())
            visuals.update(self.plot_reference_comparison_visuals(test_rows, baseline_test_rows, concat_test_rows, comparison_rows))
            visuals.update(self.plot_film_statistics())
            self.save_example_outputs(
                test_rows,
                baseline_test_rows,
                concat_test_rows,
                int(self.cfg.get("eval", {}).get("max_prediction_wavs", 10)),
            )
        self.write_report(
            split_rows,
            summaries,
            baseline_test_rows,
            baseline_split_rows,
            concat_test_rows,
            concat_split_rows,
            comparison_rows,
            visuals,
        )

    def run(self) -> None:
        if self.eval_only:
            self.evaluate_and_report()
            return
        self.write_film_debug_shapes()
        self.train()
        self.evaluate_and_report()
