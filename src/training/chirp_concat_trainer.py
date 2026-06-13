from __future__ import annotations

import csv
import math
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.h1_chirp_dataset import H1ChirpConcatDataset, read_chirp_feature_map
from src.data.h1_dataset import read_dataset_manifest, select_split_samples, split_usage_summary
from src.data.split_loader import load_split
from src.evaluation.baseline_compare import (
    METRIC_FIELDS,
    aggregate_by_keys,
    finite_mean,
    write_csv,
    write_multi_split_metric_outputs,
)
from src.evaluation.evaluator import hilbert_for_sample, load_voice_manifest_by_case
from src.losses.combined_loss import CombinedH1Loss
from src.metrics.audio_metrics import metric_bundle
from src.models.h1_unet import restore_from_residual
from src.models.model_utils import build_model, choose_device, count_parameters
from src.training.checkpoint import load_checkpoint, save_checkpoint
from src.training.early_stopping import EarlyStopping
from src.utils.audio_io import save_wav
from src.utils.path_utils import (
    copy_config_used,
    ensure_experiment_dirs,
    experiment_paths,
    output_root_from_dataset,
    overwrite_experiment_dir,
    safe_id,
)
from src.utils.report_writer import markdown_table, now_text, write_text
from src.utils.seed import set_global_seed
from src.visualization.plot_spectrogram import add_mel_panel
from src.visualization.plot_waveform import add_waveform_panel
from src.visualization.visualize_h1 import (
    make_loso_summary_visuals,
    make_split_summary_visuals,
    make_summary_visuals,
)


TRAIN_LOG_FIELDS = [
    "epoch",
    "train_total",
    "val_total",
    "train_l1",
    "val_l1",
    "train_mrstft",
    "val_mrstft",
    "train_mel",
    "val_mel",
    "train_si_sdr_loss",
    "val_si_sdr_loss",
    "lr",
    "best_val",
]


def fmt(value: Any, decimals: int = 4) -> str:
    try:
        number = float(value)
    except Exception:
        return "NaN"
    if not math.isfinite(number):
        return "NaN"
    return f"{number:.{decimals}f}"


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def method_summary(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get("method", "unknown"))].append(row)
    out: dict[str, dict[str, Any]] = {}
    for method, method_rows in grouped.items():
        record = {"method": method, "count": len(method_rows)}
        for metric in METRIC_FIELDS:
            record[metric] = finite_mean(method_rows, metric)
        out[method] = record
    return out


def row_lookup(rows: list[dict[str, Any]], method: str) -> dict[str, dict[str, Any]]:
    return {row["sample_id"]: row for row in rows if row.get("method") == method}


def metric_delta(metric: str, higher_is_better: bool = True) -> str:
    return "higher_better" if higher_is_better else "lower_better"


class H1ChirpConcatTrainer:
    def __init__(
        self,
        cfg: dict[str, Any],
        *,
        split_override: str | None = None,
        batch_size_override: int | None = None,
        epochs_override: int | None = None,
        lr_override: float | None = None,
        device_override: str | None = None,
        save_visuals: bool = True,
        overwrite_output: bool | None = None,
        eval_splits: list[str] | None = None,
        eval_only: bool = False,
        checkpoint: str | None = None,
        max_batches: int | None = None,
    ) -> None:
        self.cfg = cfg
        if split_override:
            self.cfg["dataset"]["split_file"] = split_override
        if batch_size_override:
            self.cfg["data_loader"]["batch_size"] = batch_size_override
        if epochs_override:
            self.cfg["train"]["max_epochs"] = epochs_override
        if lr_override:
            self.cfg["train"]["learning_rate"] = lr_override
        if device_override:
            self.cfg["train"]["device"] = device_override
        self.eval_splits = eval_splits or list(self.cfg.get("eval", {}).get("eval_splits", ["train", "val", "test"]))
        self.save_visuals = save_visuals
        self.eval_only = eval_only
        self.checkpoint = checkpoint
        self.max_batches = max_batches
        self.overwrite_output = (
            bool(self.cfg["experiment"].get("overwrite_output", False))
            if overwrite_output is None
            else overwrite_output
        )

        set_global_seed(int(self.cfg["train"].get("seed", 2026)))
        self.paths = experiment_paths(self.cfg)
        self.paths["chirp_condition_log"] = self.paths["logs"] / "chirp_condition_log.csv"
        self.paths["chirp_concat_vs_baseline"] = self.paths["metrics"] / "chirp_concat_vs_baseline.csv"
        self.paths["visual_chirp_condition"] = self.paths["visuals"] / "chirp_condition"
        self.paths["visual_chirp_condition"].mkdir(parents=True, exist_ok=True)
        if self.overwrite_output and not self.eval_only and not self.checkpoint:
            overwrite_experiment_dir(self.cfg)
        ensure_experiment_dirs(self.paths)
        self.paths["visual_chirp_condition"].mkdir(parents=True, exist_ok=True)
        copy_config_used(self.cfg, self.paths["config_used"])

        self.device = choose_device(str(self.cfg["train"].get("device", "cuda")))
        self.manifest_rows = read_dataset_manifest(self.cfg["dataset"]["manifest_path"])
        self.split_payload = load_split(self.cfg["dataset"]["split_file"])
        self.selection = select_split_samples(
            self.manifest_rows,
            self.split_payload,
            bool(self.cfg["dataset"].get("auto_exclude_special_cases", True)),
        )
        self.expected_chirp_shape = tuple(int(v) for v in self.cfg["chirp"].get("feature_shape", [2, 256]))
        self.chirp_feature_map = read_chirp_feature_map(
            self.cfg["chirp"]["feature_manifest"],
            expected_shape=self.expected_chirp_shape,
        )
        self.validate_calibration_loso()
        self.write_chirp_condition_log()

        self.model = build_model(self.cfg).to(self.device)
        self.criterion = CombinedH1Loss(self.cfg).to(self.device)
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=float(self.cfg["train"].get("learning_rate", 2e-4)),
            weight_decay=float(self.cfg["train"].get("weight_decay", 1e-5)),
        )
        self.scheduler = self.build_scheduler()
        self.epoch_rows: list[dict[str, Any]] = []

    def build_scheduler(self):
        scheduler_cfg = self.cfg.get("scheduler", {})
        if scheduler_cfg.get("name") != "ReduceLROnPlateau":
            return None
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode="min",
            factor=float(scheduler_cfg.get("factor", 0.5)),
            patience=int(scheduler_cfg.get("patience", 8)),
            min_lr=float(scheduler_cfg.get("min_lr", 1e-6)),
        )

    def current_lr(self) -> float:
        return float(self.optimizer.param_groups[0]["lr"])

    def split_scene_list(self, split_name: str) -> list[str]:
        scenes = {
            self.manifest_rows[sample_id].get("scene_id", "unknown")
            for sample_id in self.selection.sample_ids.get(split_name, [])
            if sample_id in self.manifest_rows
        }
        return sorted(scenes)

    def validate_calibration_loso(self) -> None:
        train_scenes = set(self.split_scene_list("train"))
        test_scenes = set(self.split_scene_list("test"))
        overlap = sorted(train_scenes & test_scenes)
        if overlap:
            raise RuntimeError(f"Calibration LOSO violation: test scene appears in train: {overlap}")
        all_scenes = train_scenes | set(self.split_scene_list("val")) | test_scenes
        missing = sorted(scene for scene in all_scenes if scene not in self.chirp_feature_map)
        if missing:
            raise KeyError(f"Missing chirp condition for scenes: {missing}")

    def write_chirp_condition_log(self) -> None:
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
                    }
                )
        write_csv(
            self.paths["chirp_condition_log"],
            rows,
            ["split", "scene_id", "chirp_feature_path", "feature_shape", "feature_type", "use_approx_channel"],
        )

    def make_loader(self, split_name: str, shuffle: bool) -> DataLoader:
        return DataLoader(
            H1ChirpConcatDataset(
                self.manifest_rows,
                self.selection.sample_ids[split_name],
                self.chirp_feature_map,
                expected_shape=self.expected_chirp_shape,
            ),
            batch_size=int(self.cfg["data_loader"].get("batch_size", 4)),
            shuffle=shuffle,
            num_workers=int(self.cfg["data_loader"].get("num_workers", 0)),
            pin_memory=bool(self.cfg["data_loader"].get("pin_memory", True)) and self.device.type == "cuda",
        )

    def restored_from_batch(self, x: torch.Tensor, chirp: torch.Tensor) -> torch.Tensor:
        residual = self.model(x, chirp)
        return restore_from_residual(x, residual)

    def _run_loss_epoch(self, loader: DataLoader, training: bool) -> dict[str, float]:
        self.model.train(training)
        totals = {key: 0.0 for key in ("total", "l1", "mrstft", "mel", "si_sdr")}
        count = 0
        grad_clip = float(self.cfg["train"].get("grad_clip_norm", 5.0))
        for batch_idx, batch in enumerate(loader):
            if self.max_batches is not None and batch_idx >= self.max_batches:
                break
            x = batch["input"].to(self.device, non_blocking=True)
            chirp = batch["chirp_feature"].to(self.device, non_blocking=True)
            target = batch["target"].to(self.device, non_blocking=True)
            with torch.set_grad_enabled(training):
                restored = self.restored_from_batch(x, chirp)
                losses = self.criterion(restored, target)
                if training:
                    self.optimizer.zero_grad(set_to_none=True)
                    losses["total"].backward()
                    if grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), grad_clip)
                    self.optimizer.step()
            for key in totals:
                totals[key] += float(losses[key].detach().cpu())
            count += 1
        return {key: value / max(count, 1) for key, value in totals.items()}

    def append_train_log(self, row: dict[str, Any]) -> None:
        for path in (self.paths["train_log"], self.paths["metrics_epoch"]):
            exists = path.exists()
            with path.open("a", encoding="utf-8-sig", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=TRAIN_LOG_FIELDS, extrasaction="ignore")
                if not exists:
                    writer.writeheader()
                writer.writerow(row)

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
                save_checkpoint(self.paths["best"], self.model, self.optimizer, epoch, stopper.best_epoch, stopper.best, extra)
            save_checkpoint(self.paths["last"], self.model, self.optimizer, epoch, stopper.best_epoch, stopper.best, extra)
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
            print(
                f"epoch={epoch} train_total={train_loss['total']:.6f} "
                f"val_total={val_loss['total']:.6f} lr={self.current_lr():.8f} best={stopper.best:.6f}"
            )
            if stopper.should_stop:
                print(f"Early stopping at epoch {epoch}; best epoch {stopper.best_epoch}.")
                break

    def load_best_or_checkpoint(self) -> None:
        checkpoint = self.checkpoint or str(self.paths["best"])
        if not Path(checkpoint).exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
        load_checkpoint(checkpoint, self.model, None, self.device)

    @torch.no_grad()
    def predict_one(self, x: np.ndarray, scene_id: str) -> np.ndarray:
        self.model.eval()
        chirp = np.load(self.chirp_feature_map[scene_id]).astype(np.float32)
        x_t = torch.from_numpy(x[None].astype(np.float32)).to(self.device)
        chirp_t = torch.from_numpy(chirp[None]).to(self.device)
        restored = self.restored_from_batch(x_t, chirp_t)
        return restored.squeeze().detach().cpu().numpy().astype(np.float32)

    @torch.no_grad()
    def collect_split_metrics(self, sample_ids: list[str]) -> list[dict[str, Any]]:
        sample_rate = int(self.cfg["dataset"].get("sample_rate", 16000))
        voice_rows = load_voice_manifest_by_case(self.cfg)
        rows: list[dict[str, Any]] = []
        self.model.eval()
        for sample_id in sample_ids:
            row = self.manifest_rows[sample_id]
            x = np.load(row["input_path"]).astype(np.float32)
            target = np.load(row["target_path"]).astype(np.float32)
            target_1d = target[0] if target.ndim == 2 else target
            h1_mag = x[2]
            hilbert = hilbert_for_sample(self.cfg, row, voice_rows, len(target_1d))
            restored = self.predict_one(x, row["scene_id"])
            for method, pred in (
                ("h1_mag", h1_mag),
                ("hilbert", hilbert),
                ("model_restored", restored),
            ):
                metrics = metric_bundle(pred, target_1d, sample_rate)
                rows.append(
                    {
                        "sample_id": sample_id,
                        "case_id": row.get("case_id", ""),
                        "scene_id": row.get("scene_id", ""),
                        "speaker_id": row.get("speaker_id", ""),
                        "method": method,
                        **metrics,
                    }
                )
        return rows

    def evaluate_by_split(self) -> tuple[dict[str, list[dict[str, Any]]], dict[str, list[dict[str, Any]]]]:
        split_rows: dict[str, list[dict[str, Any]]] = {}
        for split in self.eval_splits:
            sample_ids = self.selection.sample_ids.get(split, [])
            if sample_ids:
                split_rows[split] = self.collect_split_metrics(sample_ids)
        summaries = write_multi_split_metric_outputs(self.paths, split_rows)
        return split_rows, summaries

    def baseline_root_for_test_scene(self, test_scene: str) -> Path | None:
        experiments = output_root_from_dataset(self.cfg) / "Experiments"
        if test_scene == "20cm_block_43kHz_65dB_20cms":
            return experiments / "H1_UNet_Baseline_loso_20cm"
        if test_scene == "25cm_block_reverse_43kHz_65dB_25cms":
            return experiments / "H1_UNet_Baseline_loso_25cm"
        return None

    def load_no_chirp_baseline(self, test_scene: str) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
        root = self.baseline_root_for_test_scene(test_scene)
        if root is None:
            return [], []
        return (
            read_csv_rows(root / "metrics" / "test_metrics.csv"),
            read_csv_rows(root / "metrics" / "baseline_comparison.csv"),
        )

    def write_concat_vs_baseline(
        self,
        test_rows: list[dict[str, Any]],
        baseline_test_rows: list[dict[str, str]],
        baseline_summary_rows: list[dict[str, str]],
    ) -> list[dict[str, Any]]:
        concat_summary = method_summary(test_rows)
        baseline_summary = {row["method"]: row for row in baseline_summary_rows}
        rows = []
        for method_name, source_method, source in [
            ("H1_mag", "h1_mag", concat_summary),
            ("Hilbert", "hilbert", concat_summary),
            ("H1_UNet_Baseline_no_chirp", "model_restored", baseline_summary),
            ("H1_UNet_ChirpConcat", "model_restored", concat_summary),
        ]:
            record = source.get(source_method, {})
            rows.append({"method": method_name, **{metric: record.get(metric, "NaN") for metric in METRIC_FIELDS}, "count": record.get("count", "0")})
        h1 = rows[0]
        baseline = rows[2]
        concat = rows[3]
        delta = {"method": "delta_concat_over_h1_mag", "count": concat.get("count", "0")}
        delta_base = {"method": "delta_concat_over_no_chirp_baseline", "count": concat.get("count", "0")}
        for metric in METRIC_FIELDS:
            try:
                delta[metric] = float(concat[metric]) - float(h1[metric])
            except Exception:
                delta[metric] = float("nan")
            try:
                delta_base[metric] = float(concat[metric]) - float(baseline[metric])
            except Exception:
                delta_base[metric] = float("nan")
        rows.extend([delta, delta_base])
        write_csv(self.paths["chirp_concat_vs_baseline"], rows, ["method", "count", *METRIC_FIELDS])
        return rows

    def plot_chirp_condition(self) -> dict[str, str]:
        out_dir = self.paths["visual_chirp_condition"]
        paths: dict[str, str] = {}
        test_scenes = self.split_scene_list("test")
        first_scene = test_scenes[0] if test_scenes else next(iter(self.chirp_feature_map))
        arr = np.load(self.chirp_feature_map[first_scene])
        fig, axes = plt.subplots(2, 1, figsize=(10, 5), sharex=True)
        axes[0].plot(arr[0])
        axes[0].set_ylabel("norm log mag")
        axes[1].plot(arr[1], color="tab:purple")
        axes[1].set_ylabel("norm group delay")
        axes[1].set_xlabel("feature bin")
        fig.suptitle(f"Chirp fingerprint used for test scene: {first_scene}")
        path = out_dir / "chirp_feature_used.png"
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)
        paths["chirp_feature_used"] = str(path)

        fig, ax = plt.subplots(figsize=(11, 5), constrained_layout=True)
        colors = {"train": "#6f8ab7", "val": "#89a56f", "test": "#c1735d"}
        for split in ("train", "val", "test"):
            for scene_id in self.split_scene_list(split):
                feature = np.load(self.chirp_feature_map[scene_id])
                ax.plot(feature[0], alpha=0.55, label=f"{split}: {scene_id}", color=colors[split])
        ax.set_title("Scene-level chirp fingerprint log-mag by split")
        ax.set_xlabel("feature bin")
        ax.set_ylabel("norm log mag")
        ax.legend(fontsize=7, loc="best")
        path = out_dir / "chirp_feature_by_scene_train_val_test.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        paths["chirp_feature_by_scene_train_val_test"] = str(path)
        return paths

    def plot_baseline_comparison_visuals(
        self,
        test_rows: list[dict[str, Any]],
        baseline_test_rows: list[dict[str, str]],
        comparison_rows: list[dict[str, Any]],
    ) -> dict[str, str]:
        summary = self.paths["visual_summary"]
        outputs: dict[str, str] = {}
        methods = ["H1_mag", "H1_UNet_Baseline_no_chirp", "H1_UNet_ChirpConcat"]
        lookup = {row["method"]: row for row in comparison_rows}
        for filename, metric, title in [
            ("chirp_concat_vs_no_chirp_baseline.png", "mel_cosine", "ChirpConcat vs no-chirp baseline (mel)"),
            ("test_scene_metric_comparison.png", "mel_cosine", "Test scene mel comparison"),
        ]:
            path = summary / filename
            values = [float(lookup.get(method, {}).get(metric, float("nan"))) for method in methods]
            fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
            ax.bar(methods, values, color=["#6f8ab7", "#999999", "#c1735d"])
            ax.tick_params(axis="x", rotation=15)
            ax.set_ylabel(metric)
            ax.set_title(title)
            fig.savefig(path, dpi=150)
            plt.close(fig)
            outputs[path.stem] = str(path)

        concat_by_sample = row_lookup(test_rows, "model_restored")
        baseline_by_sample = row_lookup(baseline_test_rows, "model_restored")
        scatter_x = []
        scatter_y = []
        for sample_id in sorted(set(concat_by_sample) & set(baseline_by_sample)):
            scatter_x.append(float(baseline_by_sample[sample_id]["mel_cosine"]))
            scatter_y.append(float(concat_by_sample[sample_id]["mel_cosine"]) - float(baseline_by_sample[sample_id]["mel_cosine"]))
        path = summary / "concat_minus_baseline_scatter.png"
        fig, ax = plt.subplots(figsize=(7, 5), constrained_layout=True)
        ax.scatter(scatter_x, scatter_y, s=16, alpha=0.75)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_xlabel("No-chirp baseline mel")
        ax.set_ylabel("ChirpConcat - baseline mel")
        ax.set_title("Sample-level concat minus baseline")
        fig.savefig(path, dpi=150)
        plt.close(fig)
        outputs["concat_minus_baseline_scatter"] = str(path)

        grouped: dict[str, list[float]] = defaultdict(list)
        h1_by_sample = row_lookup(test_rows, "h1_mag")
        for sample_id in sorted(set(concat_by_sample) & set(baseline_by_sample)):
            speaker = concat_by_sample[sample_id].get("speaker_id", "unknown")
            grouped[speaker].append(float(concat_by_sample[sample_id]["mel_cosine"]) - float(baseline_by_sample[sample_id]["mel_cosine"]))
        path = summary / "chirp_concat_improvement_by_speaker.png"
        speakers = sorted(grouped)
        values = [float(np.mean(grouped[speaker])) for speaker in speakers]
        fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
        ax.bar(speakers, values, color="#8a7fb2")
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_ylabel("concat - baseline mel")
        ax.set_title("ChirpConcat improvement by speaker")
        fig.savefig(path, dpi=150)
        plt.close(fig)
        outputs["chirp_concat_improvement_by_speaker"] = str(path)
        return outputs

    def save_example_outputs(
        self,
        test_rows: list[dict[str, Any]],
        baseline_test_rows: list[dict[str, str]],
        max_examples: int = 10,
    ) -> None:
        concat_by_sample = row_lookup(test_rows, "model_restored")
        h1_by_sample = row_lookup(test_rows, "h1_mag")
        baseline_by_sample = row_lookup(baseline_test_rows, "model_restored")
        candidates = []
        for sample_id in sorted(concat_by_sample):
            base_mel = float(h1_by_sample.get(sample_id, {}).get("mel_cosine", "nan"))
            concat_mel = float(concat_by_sample[sample_id]["mel_cosine"])
            candidates.append((concat_mel - base_mel, sample_id))
        selected = [sample_id for _, sample_id in sorted(candidates, reverse=True)[:max_examples]]
        sample_rate = int(self.cfg["dataset"].get("sample_rate", 16000))
        voice_rows = load_voice_manifest_by_case(self.cfg)
        for sample_id in selected:
            row = self.manifest_rows[sample_id]
            x = np.load(row["input_path"]).astype(np.float32)
            target = np.load(row["target_path"]).astype(np.float32)
            target_1d = target[0] if target.ndim == 2 else target
            arrays = {
                "target": target_1d,
                "h1_mag": x[2],
                "hilbert": hilbert_for_sample(self.cfg, row, voice_rows, len(target_1d)),
                "restored": self.predict_one(x, row["scene_id"]),
            }
            prefix = safe_id(sample_id)
            save_wav(self.paths["prediction_wav"] / f"{prefix}_chirp_concat.wav", arrays["restored"], sample_rate)
            fig, axes = plt.subplots(4, 2, figsize=(14, 12), constrained_layout=True)
            add_waveform_panel(
                axes[0, 0],
                {
                    "target": arrays["target"],
                    "H1_mag": arrays["h1_mag"],
                    "ChirpConcat": arrays["restored"],
                },
                sample_rate,
            )
            axes[0, 0].set_title("Waveform comparison")
            add_waveform_panel(axes[1, 0], {"error": arrays["restored"] - arrays["target"]}, sample_rate)
            axes[2, 0].axis("off")
            axes[3, 0].axis("off")
            metric = concat_by_sample[sample_id]
            axes[2, 0].text(
                0.01,
                0.9,
                f"{sample_id}\nscene={row['scene_id']} speaker={row['speaker_id']}\n"
                f"concat mel={float(metric['mel_cosine']):.4f} corr={float(metric['corr_envelope']):.4f}",
                va="top",
            )
            add_mel_panel(axes[0, 1], arrays["target"], sample_rate, "target mel")
            add_mel_panel(axes[1, 1], arrays["h1_mag"], sample_rate, "H1_mag mel")
            add_mel_panel(axes[2, 1], arrays["restored"], sample_rate, "ChirpConcat mel")
            add_mel_panel(axes[3, 1], arrays["hilbert"], sample_rate, "Hilbert mel")
            fig.savefig(self.paths["visual_examples"] / f"{prefix}_comparison.png", dpi=150)
            plt.close(fig)

    def write_report(
        self,
        split_metric_rows: dict[str, list[dict[str, Any]]],
        summary_rows: dict[str, list[dict[str, Any]]],
        baseline_test_rows: list[dict[str, str]],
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
        split_table = markdown_table(
            ["split", "method", "count", *METRIC_FIELDS],
            [
                [
                    row.get("split"),
                    "H1_UNet_ChirpConcat" if row.get("method") == "model_restored" else row.get("method"),
                    row.get("count"),
                    *[fmt(row.get(metric), 4 if metric != "waveform_l1" else 6) for metric in METRIC_FIELDS],
                ]
                for row in summary_rows.get("by_split", [])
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
        baseline_by_sample = row_lookup(baseline_test_rows, "model_restored")
        concat_by_sample = row_lookup(test_rows, "model_restored")
        h1_by_sample = row_lookup(test_rows, "h1_mag")
        speaker_rows = []
        speaker_ids = sorted({row.get("speaker_id", "unknown") for row in concat_by_sample.values()})
        for speaker in speaker_ids:
            sample_ids = [sid for sid, row in concat_by_sample.items() if row.get("speaker_id") == speaker]
            speaker_rows.append(
                [
                    speaker,
                    len(sample_ids),
                    fmt(np.mean([float(h1_by_sample[sid]["mel_cosine"]) for sid in sample_ids])),
                    fmt(np.mean([float(baseline_by_sample.get(sid, {}).get("mel_cosine", "nan")) for sid in sample_ids])),
                    fmt(np.mean([float(concat_by_sample[sid]["mel_cosine"]) for sid in sample_ids])),
                    fmt(np.mean([float(concat_by_sample[sid]["mel_cosine"]) - float(baseline_by_sample.get(sid, {}).get("mel_cosine", "nan")) for sid in sample_ids])),
                    fmt(np.mean([float(h1_by_sample[sid]["corr_envelope"]) for sid in sample_ids])),
                    fmt(np.mean([float(baseline_by_sample.get(sid, {}).get("corr_envelope", "nan")) for sid in sample_ids])),
                    fmt(np.mean([float(concat_by_sample[sid]["corr_envelope"]) for sid in sample_ids])),
                    fmt(np.mean([float(concat_by_sample[sid]["corr_envelope"]) - float(baseline_by_sample.get(sid, {}).get("corr_envelope", "nan")) for sid in sample_ids])),
                    fmt(np.mean([float(h1_by_sample[sid]["lsd"]) for sid in sample_ids])),
                    fmt(np.mean([float(baseline_by_sample.get(sid, {}).get("lsd", "nan")) for sid in sample_ids])),
                    fmt(np.mean([float(concat_by_sample[sid]["lsd"]) for sid in sample_ids])),
                    fmt(np.mean([float(concat_by_sample[sid]["lsd"]) - float(baseline_by_sample.get(sid, {}).get("lsd", "nan")) for sid in sample_ids])),
                ]
            )
        speaker_table = markdown_table(
            [
                "speaker_id",
                "count",
                "h1_mag_mel",
                "baseline_mel",
                "concat_mel",
                "concat_minus_baseline_mel",
                "h1_mag_corr",
                "baseline_corr",
                "concat_corr",
                "concat_minus_baseline_corr",
                "h1_mag_lsd",
                "baseline_lsd",
                "concat_lsd",
                "concat_minus_baseline_lsd",
            ],
            speaker_rows,
        )

        sample_rows = []
        for sample_id in sorted(set(concat_by_sample) & set(h1_by_sample)):
            b = baseline_by_sample.get(sample_id, {})
            c = concat_by_sample[sample_id]
            h = h1_by_sample[sample_id]
            sample_rows.append(
                {
                    "sample_id": sample_id,
                    "speaker_id": c.get("speaker_id", "unknown"),
                    "h1_mel": float(h["mel_cosine"]),
                    "baseline_mel": float(b.get("mel_cosine", "nan")),
                    "concat_mel": float(c["mel_cosine"]),
                    "concat_minus_h1": float(c["mel_cosine"]) - float(h["mel_cosine"]),
                    "concat_minus_baseline": float(c["mel_cosine"]) - float(b.get("mel_cosine", "nan")),
                    "h1_corr": float(h["corr_envelope"]),
                    "baseline_corr": float(b.get("corr_envelope", "nan")),
                    "concat_corr": float(c["corr_envelope"]),
                    "concat_lsd": float(c["lsd"]),
                    "baseline_lsd": float(b.get("lsd", "nan")),
                    "concat_minus_baseline_lsd": float(c["lsd"]) - float(b.get("lsd", "nan")),
                }
            )
        sample_fieldnames = [
            "sample_id",
            "speaker_id",
            "h1_mel",
            "baseline_mel",
            "concat_mel",
            "concat_minus_h1",
            "concat_minus_baseline",
            "h1_corr",
            "baseline_corr",
            "concat_corr",
            "concat_lsd",
            "baseline_lsd",
            "concat_minus_baseline_lsd",
        ]

        def sample_table(rows: list[dict[str, Any]]) -> str:
            return markdown_table(sample_fieldnames, [[fmt(row.get(key), 4) if key != "sample_id" and key != "speaker_id" else row.get(key) for key in sample_fieldnames] for row in rows])

        by_h1 = sorted(sample_rows, key=lambda r: r["concat_minus_h1"], reverse=True)[:10]
        by_base = sorted(sample_rows, key=lambda r: r["concat_minus_baseline"], reverse=True)[:10]
        worst_base = sorted(sample_rows, key=lambda r: r["concat_minus_baseline"])[:10]
        best_model = sorted(sample_rows, key=lambda r: r["concat_mel"], reverse=True)[:10]
        worst_model = sorted(sample_rows, key=lambda r: r["concat_mel"])[:10]
        concat_summary = {row["method"]: row for row in comparison_rows}
        delta_base_mel = float(concat_summary.get("delta_concat_over_no_chirp_baseline", {}).get("mel_cosine", "nan"))
        delta_h1_mel = float(concat_summary.get("delta_concat_over_h1_mag", {}).get("mel_cosine", "nan"))
        conclusion = (
            "ChirpConcat 在 mel_cosine 上优于 no-chirp baseline，说明 chirp fingerprint 对未见场景恢复有帮助。"
            if math.isfinite(delta_base_mel) and delta_base_mel > 0
            else "ChirpConcat 没有明显优于 no-chirp baseline，当前 concat 使用方式可能不足，后续建议尝试 FiLM 或更强 chirp encoder。"
        )

        report = f"""# H1 U-Net + Chirp Concat LOSO 报告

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
- 是否加载 baseline checkpoint：false
- best epoch：{best_epoch}
- best val loss：{fmt(best_val, 6)}
- best checkpoint：`{self.paths['best']}`
- 参数量：{count_parameters(self.model)}
- split 使用概况：{usage}

## 2. Chirp 条件使用说明

本实验中，test scene 的语音样本及 mic_ref 不参与训练；test scene 的 chirp fingerprint 仅作为无语音场景校准条件。该实验属于 calibration-assisted LOSO，chirp condition 来自 CH1 接收端 PZT，CH2 麦克风不作为 chirp condition 主输入。

## 3. 模型结构说明

audio branch 输入 H1_I/Q/mag；chirp branch 输入 scene-level chirp fingerprint；chirp encoder 输出 64 维 scene embedding；scene embedding 在 U-Net bottleneck 处 repeat 后 concat；decoder 输出 residual；`restored = H1_mag + residual`。

## 4. Train / Val / Test 指标

{split_table}

## 5. Test Scene 核心结果

{comparison_table}

{conclusion}

## 6. 按 Speaker 的 Test Scene 结果

{speaker_table}

## 7. 样本级分析

### Best concat improvement over H1_mag top 10

{sample_table(by_h1)}

### Best concat improvement over baseline top 10

{sample_table(by_base)}

### Worst concat degradation over baseline top 10

{sample_table(worst_base)}

### Best concat model top 10

{sample_table(best_model)}

### Worst concat model top 10

{sample_table(worst_model)}

## 8. 可视化输出

{markdown_table(['name', 'path'], [[key, value] for key, value in sorted(visuals.items())])}

## 9. 结论判断

1. test scene voice 是否完全未见：是。
2. test scene chirp 是否作为 calibration condition 使用：是，仅使用无语音 chirp fingerprint。
3. ChirpConcat 是否优于 H1_mag：{"是" if math.isfinite(delta_h1_mel) and delta_h1_mel > 0 else "否或不明显"}。
4. ChirpConcat 是否优于 NoChirpBaseline：{"是" if math.isfinite(delta_base_mel) and delta_base_mel > 0 else "否或不明显"}。
5. 20cm / 25cm 哪个场景更受益于 chirp：见汇总报告。
6. 如果 concat 不明显优于 baseline，是否建议进入 FiLM：建议。
7. 是否建议扩展到完整 8 折 LOSO：若 20cm/25cm 至少一个场景有稳定收益，建议扩展；否则先改 FiLM。
"""
        write_text(self.paths["report"], report)

    def evaluate_and_report(self) -> None:
        self.load_best_or_checkpoint()
        split_rows, summaries = self.evaluate_by_split()
        test_rows = split_rows.get("test") or next(iter(split_rows.values()))
        test_scene = self.split_scene_list("test")[0] if self.split_scene_list("test") else "unknown"
        baseline_test_rows, baseline_summary_rows = self.load_no_chirp_baseline(test_scene)
        comparison_rows = self.write_concat_vs_baseline(test_rows, baseline_test_rows, baseline_summary_rows)
        visuals: dict[str, str] = {}
        if self.save_visuals and bool(self.cfg.get("visualization", {}).get("enabled", True)):
            visuals.update(make_summary_visuals(self.epoch_rows, test_rows, self.paths))
            visuals.update(make_split_summary_visuals(split_rows, self.paths))
            visuals.update(make_loso_summary_visuals(split_rows, self.paths))
            visuals.update(self.plot_chirp_condition())
            visuals.update(self.plot_baseline_comparison_visuals(test_rows, baseline_test_rows, comparison_rows))
            self.save_example_outputs(
                test_rows,
                baseline_test_rows,
                int(self.cfg.get("eval", {}).get("max_prediction_wavs", 10)),
            )
        self.write_report(split_rows, summaries, baseline_test_rows, comparison_rows, visuals)

    def run(self) -> None:
        if self.eval_only:
            self.evaluate_and_report()
            return
        self.train()
        self.evaluate_and_report()
