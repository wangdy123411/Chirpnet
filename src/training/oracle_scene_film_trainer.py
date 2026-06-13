from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from src.data.h1_dataset import read_dataset_manifest, split_usage_summary
from src.data.h1_oracle_scene_dataset import (
    H1OracleSceneDataset,
    build_scene_index_map,
    load_or_make_closed_set_split,
)
from src.evaluation.baseline_compare import METRIC_FIELDS, finite_mean, write_csv, write_multi_split_metric_outputs
from src.evaluation.evaluator import hilbert_for_sample, load_voice_manifest_by_case
from src.losses.combined_loss import CombinedH1Loss
from src.metrics.audio_metrics import metric_bundle
from src.models.h1_unet import H1UNetBaseline, restore_from_residual
from src.models.model_utils import build_model, choose_device, count_parameters
from src.training.checkpoint import load_checkpoint, save_checkpoint
from src.training.early_stopping import EarlyStopping
from src.utils.audio_io import save_wav
from src.utils.path_utils import (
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
from src.visualization.visualize_h1 import make_split_summary_visuals, make_summary_visuals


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


def fmt(value: Any, decimals: int = 4) -> str:
    try:
        number = float(value)
    except Exception:
        return "NaN"
    if not math.isfinite(number):
        return "NaN"
    return f"{number:.{decimals}f}"


def as_float(value: Any) -> float:
    try:
        number = float(value)
    except Exception:
        return float("nan")
    return number if math.isfinite(number) else float("nan")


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


def source_record(source: dict[str, dict[str, Any]], method: str) -> dict[str, Any]:
    record = source.get(method, {})
    return {
        "count": record.get("count", "0"),
        **{metric: record.get(metric, "NaN") for metric in METRIC_FIELDS},
    }


def delta_record(name: str, left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    row = {"method": name, "count": left.get("count", "0")}
    for metric in METRIC_FIELDS:
        row[metric] = as_float(left.get(metric)) - as_float(right.get(metric))
    return row


def finite_mean_values(values: list[float]) -> float:
    clean = [value for value in values if math.isfinite(value)]
    if not clean:
        return float("nan")
    return float(np.mean(clean))


class H1OracleSceneFiLMTrainer:
    def __init__(
        self,
        cfg: dict[str, Any],
        *,
        split_override: str | None = None,
        batch_size_override: int | None = None,
        epochs_override: int | None = None,
        lr_override: float | None = None,
        device_override: str | None = None,
        seed_override: int | None = None,
        mode: str = "from_scratch",
        baseline_checkpoint: str | None = None,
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
        if seed_override is not None:
            self.cfg["train"]["seed"] = seed_override

        self.mode = mode
        self.eval_splits = eval_splits or list(self.cfg.get("eval", {}).get("eval_splits", ["train", "val", "test"]))
        self.save_visuals = save_visuals
        self.eval_only = eval_only
        self.checkpoint = checkpoint
        self.max_batches = max_batches
        self.baseline_checkpoint = baseline_checkpoint or self.cfg.get("baseline", {}).get("checkpoint")
        self.overwrite_output = (
            bool(self.cfg["experiment"].get("overwrite_output", False))
            if overwrite_output is None
            else overwrite_output
        )

        set_global_seed(int(self.cfg["train"].get("seed", 2026)))
        self.paths = experiment_paths(self.cfg)
        self.paths["scene_index_map"] = self.paths["logs"] / "scene_index_map.json"
        self.paths["closed_set_split_check"] = self.paths["logs"] / "closed_set_split_check.json"
        self.paths["oracle_film_condition_log"] = self.paths["logs"] / "oracle_film_condition_log.csv"
        self.paths["oracle_debug_shapes"] = self.paths["logs"] / "oracle_debug_shapes.txt"
        self.paths["oracle_film_stats_epoch"] = self.paths["logs"] / "oracle_film_stats_epoch.csv"
        self.paths["oracle_vs_baseline"] = self.paths["metrics"] / "oracle_vs_baseline.csv"
        self.paths["method_comparison"] = self.paths["metrics"] / "method_comparison.csv"
        self.paths["method_comparison_by_split"] = self.paths["metrics"] / "method_comparison_by_split.csv"
        self.paths["oracle_vs_baseline_by_scene"] = self.paths["metrics"] / "oracle_vs_baseline_by_scene.csv"
        self.paths["oracle_vs_baseline_by_speaker"] = self.paths["metrics"] / "oracle_vs_baseline_by_speaker.csv"
        self.paths["sample_level_oracle_vs_baseline"] = self.paths["metrics"] / "sample_level_oracle_vs_baseline.csv"
        self.paths["scene_embedding_vectors"] = self.paths["metrics"] / "scene_embedding_vectors.csv"
        self.paths["visual_film_statistics"] = self.paths["visuals"] / "film_statistics"
        self.paths["visual_scene_embedding"] = self.paths["visuals"] / "scene_embedding"
        if self.overwrite_output and not self.eval_only and not self.checkpoint:
            overwrite_experiment_dir(self.cfg)
        ensure_experiment_dirs(self.paths)
        self.paths["visual_film_statistics"].mkdir(parents=True, exist_ok=True)
        self.paths["visual_scene_embedding"].mkdir(parents=True, exist_ok=True)

        self.device = choose_device(str(self.cfg["train"].get("device", "cuda")))
        self.manifest_rows = read_dataset_manifest(self.cfg["dataset"]["manifest_path"])
        self.split_payload, self.selection, self.effective_split_path, self.split_check = load_or_make_closed_set_split(
            self.manifest_rows,
            self.cfg["dataset"]["split_file"],
            dataset_root=self.cfg["dataset"]["dataset_root"],
            seed=int(self.cfg["train"].get("seed", 2026)),
            auto_exclude_special_cases=bool(self.cfg["dataset"].get("auto_exclude_special_cases", True)),
            auto_make_if_needed=bool(self.cfg["dataset"].get("auto_make_scene_stratified_split_if_needed", True)),
        )
        self.cfg["dataset"]["split_file"] = str(self.effective_split_path)
        self.scene_index_map = build_scene_index_map(self.manifest_rows, self.selection.sample_ids)
        self.cfg.setdefault("condition", {})["num_scenes"] = len(self.scene_index_map)
        self.write_runtime_config()
        self.write_scene_index_map()
        self.write_closed_set_check()
        self.write_oracle_condition_log()

        self.model = build_model(self.cfg).to(self.device)
        if self.mode == "finetune":
            self.load_baseline_weights()
        self.criterion = CombinedH1Loss(self.cfg).to(self.device)
        self.optimizer = self.build_optimizer()
        self.scheduler = self.build_scheduler()
        self.epoch_rows: list[dict[str, Any]] = []

    def write_runtime_config(self) -> None:
        self.paths["config_used"].write_text(
            yaml.safe_dump(self.cfg, allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )

    def write_scene_index_map(self) -> None:
        self.paths["scene_index_map"].write_text(
            json.dumps(self.scene_index_map, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def write_closed_set_check(self) -> None:
        self.paths["closed_set_split_check"].write_text(
            json.dumps(self.split_check, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def write_oracle_condition_log(self) -> None:
        rows = []
        for split in ("train", "val", "test"):
            grouped: dict[str, list[str]] = defaultdict(list)
            for sample_id in self.selection.sample_ids.get(split, []):
                grouped[self.manifest_rows[sample_id].get("scene_id", "unknown")].append(sample_id)
            for scene_id in sorted(grouped):
                case_ids = {self.manifest_rows[sample_id].get("case_id", sample_id) for sample_id in grouped[scene_id]}
                rows.append(
                    {
                        "split": split,
                        "scene_id": scene_id,
                        "scene_index": self.scene_index_map[scene_id],
                        "sample_count": len(grouped[scene_id]),
                        "case_count": len(case_ids),
                        "condition_type": "oracle_scene_id_embedding",
                        "use_chirp_fingerprint": False,
                        "use_approx_channel": False,
                        "use_ch2_as_condition": False,
                    }
                )
        write_csv(
            self.paths["oracle_film_condition_log"],
            rows,
            [
                "split",
                "scene_id",
                "scene_index",
                "sample_count",
                "case_count",
                "condition_type",
                "use_chirp_fingerprint",
                "use_approx_channel",
                "use_ch2_as_condition",
            ],
        )

    def load_baseline_weights(self) -> None:
        if not self.baseline_checkpoint:
            raise ValueError("--mode finetune requires --baseline-checkpoint or baseline.checkpoint in config.")
        checkpoint_path = Path(self.baseline_checkpoint)
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Baseline checkpoint not found: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        result = self.model.load_state_dict(checkpoint["model_state"], strict=False)
        payload = {
            "baseline_checkpoint": str(checkpoint_path),
            "baseline_model_name": checkpoint.get("model_name", "unknown"),
            "missing_keys": list(result.missing_keys),
            "unexpected_keys": list(result.unexpected_keys),
        }
        (self.paths["logs"] / "finetune_baseline_load.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def build_optimizer(self) -> torch.optim.Optimizer:
        weight_decay = float(self.cfg["train"].get("weight_decay", 1e-5))
        if self.mode != "finetune":
            return torch.optim.AdamW(
                self.model.parameters(),
                lr=float(self.cfg["train"].get("learning_rate", 2e-4)),
                weight_decay=weight_decay,
            )

        finetune_cfg = self.cfg.get("finetune", {})
        groups = {"condition": [], "decoder": [], "encoder": []}
        for name, param in self.model.named_parameters():
            if "scene_embedding" in name or "film_generator" in name:
                groups["condition"].append(param)
            elif name.startswith(("bottleneck", "up", "dec", "out")):
                groups["decoder"].append(param)
            else:
                groups["encoder"].append(param)
        return torch.optim.AdamW(
            [
                {"params": groups["condition"], "lr": float(finetune_cfg.get("condition_lr", 1e-3))},
                {"params": groups["decoder"], "lr": float(finetune_cfg.get("decoder_lr", 5e-5))},
                {"params": groups["encoder"], "lr": float(finetune_cfg.get("encoder_lr", 1e-5))},
            ],
            weight_decay=weight_decay,
        )

    def set_finetune_trainable(self, epoch: int) -> None:
        if self.mode != "finetune":
            return
        freeze_epochs = int(self.cfg.get("finetune", {}).get("freeze_audio_epochs", 8))
        condition_only = epoch <= freeze_epochs
        for name, param in self.model.named_parameters():
            if condition_only:
                param.requires_grad = "scene_embedding" in name or "film_generator" in name
            else:
                param.requires_grad = True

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

    def make_loader(self, split_name: str, shuffle: bool) -> DataLoader:
        return DataLoader(
            H1OracleSceneDataset(
                self.manifest_rows,
                self.selection.sample_ids[split_name],
                self.scene_index_map,
                split_name,
            ),
            batch_size=int(self.cfg["data_loader"].get("batch_size", 4)),
            shuffle=shuffle,
            num_workers=int(self.cfg["data_loader"].get("num_workers", 0)),
            pin_memory=bool(self.cfg["data_loader"].get("pin_memory", True)) and self.device.type == "cuda",
        )

    def restored_from_batch(self, x: torch.Tensor, scene_index: torch.Tensor) -> torch.Tensor:
        residual = self.model(x, scene_index)
        return restore_from_residual(x, residual)

    def _run_loss_epoch(self, loader: DataLoader, training: bool) -> dict[str, float]:
        self.model.train(training)
        totals = {key: 0.0 for key in ("total", "l1", "mrstft", "mel", "si_sdr")}
        count = 0
        grad_clip = float(self.cfg["train"].get("grad_clip_norm", 5.0))
        l2_weight = float(self.cfg.get("loss", {}).get("scene_embedding_l2_weight", 0.0))
        for batch_idx, batch in enumerate(loader):
            if self.max_batches is not None and batch_idx >= self.max_batches:
                break
            x = batch["input"].to(self.device, non_blocking=True)
            scene_index = batch["scene_index"].to(self.device, non_blocking=True)
            target = batch["target"].to(self.device, non_blocking=True)
            with torch.set_grad_enabled(training):
                restored = self.restored_from_batch(x, scene_index)
                losses = self.criterion(restored, target)
                if l2_weight > 0:
                    losses["total"] = losses["total"] + l2_weight * self.model.scene_embedding.weight.square().mean()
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

    def load_epoch_rows_from_log(self) -> None:
        if self.epoch_rows or not self.paths["train_log"].exists():
            return
        with self.paths["train_log"].open("r", encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                parsed: dict[str, Any] = {"epoch": int(row["epoch"])}
                for key in TRAIN_LOG_FIELDS:
                    if key == "epoch":
                        continue
                    parsed[key] = as_float(row.get(key))
                self.epoch_rows.append(parsed)

    @torch.no_grad()
    def collect_film_stats(self, loader: DataLoader) -> list[dict[str, Any]]:
        self.model.eval()
        try:
            batch = next(iter(loader))
        except StopIteration:
            return []
        x = batch["input"].to(self.device)
        scene_index = batch["scene_index"].to(self.device)
        _ = self.model(x, scene_index)
        return [dict(row) for row in getattr(self.model, "latest_film_debug", [])]

    def append_film_stats(self, epoch: int, rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        path = self.paths["oracle_film_stats_epoch"]
        exists = path.exists()
        with path.open("a", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=FILM_STAT_FIELDS, extrasaction="ignore")
            if not exists:
                writer.writeheader()
            for row in rows:
                writer.writerow({"epoch": epoch, **row})

    def write_oracle_debug_shapes(self) -> None:
        loader = self.make_loader("train", shuffle=False)
        batch = next(iter(loader))
        x = batch["input"].to(self.device)
        scene_index = batch["scene_index"].to(self.device)
        target = batch["target"].to(self.device)
        self.model.eval()
        with torch.no_grad():
            residual = self.model(x, scene_index)
            restored = restore_from_residual(x, residual)
            losses = self.criterion(restored, target)
        debug_rows = getattr(self.model, "latest_film_debug", [])
        lines = [
            "H1_UNet_OracleSceneFiLM sanity check",
            f"audio_input shape: {list(x.shape)}",
            f"scene_index shape: {list(scene_index.shape)}",
            f"scene_index values: {scene_index.detach().cpu().tolist()}",
            f"scene_embedding shape: {list(getattr(self.model, 'latest_scene_embedding_shape', []) or [])}",
            f"residual shape: {list(residual.shape)}",
            f"restored shape: {list(restored.shape)}",
            f"target shape: {list(target.shape)}",
            f"loss_total: {float(losses['total'].detach().cpu()):.8f}",
            f"train scenes: {self.split_scene_list('train')}",
            f"val scenes: {self.split_scene_list('val')}",
            f"test scenes: {self.split_scene_list('test')}",
            f"closed_set_passed: {self.split_check.get('passed')}",
            f"all_test_scenes_seen_in_train: {self.split_check.get('all_test_scenes_seen_in_train')}",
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
        write_text(self.paths["oracle_debug_shapes"], "\n".join(lines) + "\n")

    def train(self) -> None:
        train_loader = self.make_loader("train", shuffle=True)
        val_loader = self.make_loader("val", shuffle=False)
        stopper = EarlyStopping(int(self.cfg["train"].get("early_stopping_patience", 25)))
        max_epochs = int(self.cfg["train"].get("max_epochs", 120))
        for epoch in range(1, max_epochs + 1):
            self.set_finetune_trainable(epoch)
            train_loss = self._run_loss_epoch(train_loader, training=True)
            with torch.no_grad():
                val_loss = self._run_loss_epoch(val_loader, training=False)
            improved = stopper.update(val_loss["total"], epoch)
            if self.scheduler is not None:
                self.scheduler.step(val_loss["total"])
            extra = {
                "config": self.cfg,
                "scheduler_state": self.scheduler.state_dict() if self.scheduler else None,
                "scene_index_map": self.scene_index_map,
                "split_check": self.split_check,
                "mode": self.mode,
            }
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
            self.append_film_stats(epoch, self.collect_film_stats(val_loader))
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
        scene_index = self.scene_index_map[scene_id]
        x_t = torch.from_numpy(x[None].astype(np.float32)).to(self.device)
        scene_t = torch.tensor([scene_index], dtype=torch.long, device=self.device)
        restored = self.restored_from_batch(x_t, scene_t)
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

    def baseline_root(self) -> Path:
        configured = self.cfg.get("baseline", {}).get("metrics_root")
        if configured:
            return Path(configured)
        return output_root_from_dataset(self.cfg) / "Experiments" / "H1_UNet_Baseline"

    def baseline_checkpoint_path(self) -> Path | None:
        configured = self.baseline_checkpoint or self.cfg.get("baseline", {}).get("checkpoint")
        if configured:
            return Path(configured)
        candidate = self.baseline_root() / "checkpoints" / "best.pt"
        return candidate if candidate.exists() else None

    def load_existing_baseline_rows(self, split: str, sample_ids: list[str]) -> list[dict[str, str]]:
        path = self.baseline_root() / "metrics" / f"{split}_metrics.csv"
        rows = [row for row in read_csv_rows(path) if row.get("method") == "model_restored"]
        wanted = set(sample_ids)
        filtered = [row for row in rows if row.get("sample_id") in wanted]
        return filtered if len(filtered) == len(wanted) else []

    @torch.no_grad()
    def compute_baseline_rows(self, split: str, sample_ids: list[str]) -> list[dict[str, Any]]:
        checkpoint_path = self.baseline_checkpoint_path()
        if checkpoint_path is None or not checkpoint_path.exists():
            return []
        model_cfg = self.cfg.get("model", {})
        baseline = H1UNetBaseline(
            input_channels=int(self.cfg["dataset"].get("input_channels", 3)),
            base_channels=int(model_cfg.get("base_channels", 32)),
            bottleneck_channels=int(model_cfg.get("bottleneck_channels", 256)),
        ).to(self.device)
        load_checkpoint(checkpoint_path, baseline, None, self.device)
        baseline.eval()
        sample_rate = int(self.cfg["dataset"].get("sample_rate", 16000))
        rows: list[dict[str, Any]] = []
        for sample_id in sample_ids:
            row = self.manifest_rows[sample_id]
            x = np.load(row["input_path"]).astype(np.float32)
            target = np.load(row["target_path"]).astype(np.float32)
            target_1d = target[0] if target.ndim == 2 else target
            x_t = torch.from_numpy(x[None].astype(np.float32)).to(self.device)
            restored = restore_from_residual(x_t, baseline(x_t)).squeeze().detach().cpu().numpy().astype(np.float32)
            rows.append(
                {
                    "sample_id": sample_id,
                    "case_id": row.get("case_id", ""),
                    "scene_id": row.get("scene_id", ""),
                    "speaker_id": row.get("speaker_id", ""),
                    "method": "model_restored",
                    **metric_bundle(restored, target_1d, sample_rate),
                }
            )
        write_csv(
            self.paths["metrics"] / f"no_chirp_baseline_{split}_metrics.csv",
            rows,
            ["sample_id", "case_id", "scene_id", "speaker_id", "method", *METRIC_FIELDS],
        )
        return rows

    def load_baseline_rows_by_split(self) -> dict[str, list[dict[str, Any]]]:
        out: dict[str, list[dict[str, Any]]] = {}
        for split in self.eval_splits:
            sample_ids = self.selection.sample_ids.get(split, [])
            if not sample_ids:
                continue
            rows = self.load_existing_baseline_rows(split, sample_ids)
            if not rows:
                rows = self.compute_baseline_rows(split, sample_ids)
            out[split] = [dict(row) for row in rows]
        return out

    def split_reference_rows(
        self,
        current_summary_rows: dict[str, list[dict[str, Any]]],
        baseline_rows_by_split: dict[str, list[dict[str, Any]]],
    ) -> list[dict[str, Any]]:
        current = {
            (str(row.get("split")), str(row.get("method"))): row
            for row in current_summary_rows.get("by_split", [])
        }
        baseline_summary_by_split = {
            split: method_summary(rows).get("model_restored", {})
            for split, rows in baseline_rows_by_split.items()
        }
        rows = []
        for split in [name for name in ("train", "val", "test") if name in self.eval_splits]:
            sources = [
                ("H1_mag", current.get((split, "h1_mag"), {})),
                ("Hilbert", current.get((split, "hilbert"), {})),
                ("NoChirpBaseline", baseline_summary_by_split.get(split, {})),
                ("OracleSceneFiLM", current.get((split, "model_restored"), {})),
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
        write_csv(self.paths["method_comparison_by_split"], rows, ["split", "method", "count", *METRIC_FIELDS])
        return rows

    def write_oracle_comparisons(
        self,
        split_metric_rows: dict[str, list[dict[str, Any]]],
        baseline_rows_by_split: dict[str, list[dict[str, Any]]],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        test_rows = split_metric_rows.get("test") or next(iter(split_metric_rows.values()))
        baseline_test = baseline_rows_by_split.get("test") or next(iter(baseline_rows_by_split.values()), [])
        current_summary = method_summary(test_rows)
        baseline_summary = method_summary(baseline_test)
        h1 = {"method": "H1_mag", **source_record(current_summary, "h1_mag")}
        hilbert = {"method": "Hilbert", **source_record(current_summary, "hilbert")}
        baseline = {"method": "NoChirpBaseline", **source_record(baseline_summary, "model_restored")}
        oracle = {"method": "OracleSceneFiLM", **source_record(current_summary, "model_restored")}
        delta_h1 = delta_record("oracle_minus_h1_mag", oracle, h1)
        delta_base = delta_record("oracle_minus_baseline", oracle, baseline)
        comparison_rows = [h1, hilbert, baseline, oracle, delta_h1, delta_base]
        write_csv(self.paths["method_comparison"], comparison_rows, ["method", "count", *METRIC_FIELDS])

        delta_rows = []
        for split in [name for name in ("train", "val", "test") if name in split_metric_rows]:
            cur = method_summary(split_metric_rows[split]).get("model_restored", {})
            base = method_summary(baseline_rows_by_split.get(split, [])).get("model_restored", {})
            row = {"split": split, "count": cur.get("count", "0")}
            for metric in METRIC_FIELDS:
                row[f"oracle_{metric}"] = cur.get(metric, "NaN")
                row[f"baseline_{metric}"] = base.get(metric, "NaN")
                row[f"oracle_minus_baseline_{metric}"] = as_float(cur.get(metric)) - as_float(base.get(metric))
            delta_rows.append(row)
        delta_fields = ["split", "count"]
        for metric in METRIC_FIELDS:
            delta_fields.extend([f"oracle_{metric}", f"baseline_{metric}", f"oracle_minus_baseline_{metric}"])
        write_csv(self.paths["oracle_vs_baseline"], delta_rows, delta_fields)
        return comparison_rows, delta_rows

    def comparison_by_group(
        self,
        split_metric_rows: dict[str, list[dict[str, Any]]],
        baseline_rows_by_split: dict[str, list[dict[str, Any]]],
        group_key: str,
        path: Path,
    ) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for split, rows in split_metric_rows.items():
            h1 = row_lookup(rows, "h1_mag")
            oracle = row_lookup(rows, "model_restored")
            baseline = row_lookup(baseline_rows_by_split.get(split, []), "model_restored")
            grouped: dict[str, list[str]] = defaultdict(list)
            for sample_id, row in oracle.items():
                grouped[str(row.get(group_key, "unknown"))].append(sample_id)
            for group_value in sorted(grouped):
                sample_ids = grouped[group_value]
                record = {group_key: group_value, "split": split, "count": len(sample_ids)}
                for source_name, source_rows in (
                    ("h1_mag", h1),
                    ("baseline", baseline),
                    ("oracle", oracle),
                ):
                    for metric in ("mel_cosine", "corr_envelope", "lsd"):
                        record[f"{source_name}_{metric}"] = finite_mean_values(
                            [as_float(source_rows.get(sample_id, {}).get(metric)) for sample_id in sample_ids]
                        )
                record["oracle_minus_baseline_mel"] = (
                    as_float(record["oracle_mel_cosine"]) - as_float(record["baseline_mel_cosine"])
                )
                record["oracle_minus_baseline_corr"] = (
                    as_float(record["oracle_corr_envelope"]) - as_float(record["baseline_corr_envelope"])
                )
                record["oracle_minus_baseline_lsd"] = as_float(record["oracle_lsd"]) - as_float(record["baseline_lsd"])
                out.append(record)
        fields = [
            group_key,
            "split",
            "count",
            "h1_mag_mel_cosine",
            "baseline_mel_cosine",
            "oracle_mel_cosine",
            "oracle_minus_baseline_mel",
            "h1_mag_corr_envelope",
            "baseline_corr_envelope",
            "oracle_corr_envelope",
            "oracle_minus_baseline_corr",
            "h1_mag_lsd",
            "baseline_lsd",
            "oracle_lsd",
            "oracle_minus_baseline_lsd",
        ]
        write_csv(path, out, fields)
        return out

    def sample_level_analysis(
        self,
        test_rows: list[dict[str, Any]],
        baseline_test_rows: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        h1 = row_lookup(test_rows, "h1_mag")
        oracle = row_lookup(test_rows, "model_restored")
        baseline = row_lookup(baseline_test_rows, "model_restored")
        rows = []
        for sample_id in sorted(set(oracle) & set(h1)):
            row = oracle[sample_id]
            base = baseline.get(sample_id, {})
            h1_row = h1[sample_id]
            rows.append(
                {
                    "sample_id": sample_id,
                    "scene_id": row.get("scene_id", "unknown"),
                    "speaker_id": row.get("speaker_id", "unknown"),
                    "h1_mel": as_float(h1_row.get("mel_cosine")),
                    "baseline_mel": as_float(base.get("mel_cosine")),
                    "oracle_mel": as_float(row.get("mel_cosine")),
                    "oracle_minus_baseline_mel": as_float(row.get("mel_cosine")) - as_float(base.get("mel_cosine")),
                    "h1_corr": as_float(h1_row.get("corr_envelope")),
                    "baseline_corr": as_float(base.get("corr_envelope")),
                    "oracle_corr": as_float(row.get("corr_envelope")),
                    "baseline_lsd": as_float(base.get("lsd")),
                    "oracle_lsd": as_float(row.get("lsd")),
                    "oracle_minus_baseline_lsd": as_float(row.get("lsd")) - as_float(base.get("lsd")),
                }
            )
        fields = [
            "sample_id",
            "scene_id",
            "speaker_id",
            "h1_mel",
            "baseline_mel",
            "oracle_mel",
            "oracle_minus_baseline_mel",
            "h1_corr",
            "baseline_corr",
            "oracle_corr",
            "baseline_lsd",
            "oracle_lsd",
            "oracle_minus_baseline_lsd",
        ]
        write_csv(self.paths["sample_level_oracle_vs_baseline"], rows, fields)
        return rows

    def plot_film_statistics(self) -> dict[str, str]:
        out_dir = self.paths["visual_film_statistics"]
        outputs: dict[str, str] = {}
        rows = read_csv_rows(self.paths["oracle_film_stats_epoch"])
        if not rows:
            rows = self.collect_film_stats(self.make_loader("val", shuffle=False))
            self.append_film_stats(0, rows)
            rows = read_csv_rows(self.paths["oracle_film_stats_epoch"])
        if not rows:
            return outputs

        epochs = sorted({int(float(row["epoch"])) for row in rows})
        latest = [row for row in rows if int(float(row["epoch"])) == epochs[-1]]
        layers = [row["layer_name"] for row in latest]
        gamma_abs = [as_float(row["gamma_abs_mean"]) for row in latest]
        beta_abs = [as_float(row["beta_abs_mean"]) for row in latest]
        x = np.arange(len(layers))
        width = 0.35
        path = out_dir / "oracle_film_gamma_beta_by_layer.png"
        fig, ax = plt.subplots(figsize=(max(9, len(layers) * 1.1), 5), constrained_layout=True)
        ax.bar(x - width / 2, gamma_abs, width, label="gamma_abs_mean", color="#6f8ab7")
        ax.bar(x + width / 2, beta_abs, width, label="beta_abs_mean", color="#c1735d")
        ax.set_xticks(x)
        ax.set_xticklabels(layers, rotation=20, ha="right")
        ax.set_ylabel("abs mean")
        ax.set_title(f"Oracle FiLM gamma/beta by layer (epoch {epochs[-1]})")
        ax.legend()
        fig.savefig(path, dpi=150)
        plt.close(fig)
        outputs["oracle_film_gamma_beta_by_layer"] = str(path)

        trend = []
        for epoch in epochs:
            epoch_rows = [row for row in rows if int(float(row["epoch"])) == epoch]
            trend.append(
                (
                    epoch,
                    finite_mean_values([as_float(row["gamma_abs_mean"]) for row in epoch_rows]),
                    finite_mean_values([as_float(row["beta_abs_mean"]) for row in epoch_rows]),
                )
            )
        path = out_dir / "oracle_film_gamma_beta_epoch_trend.png"
        fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
        ax.plot([row[0] for row in trend], [row[1] for row in trend], label="gamma_abs_mean", color="#6f8ab7")
        ax.plot([row[0] for row in trend], [row[2] for row in trend], label="beta_abs_mean", color="#c1735d")
        ax.set_xlabel("epoch")
        ax.set_ylabel("abs mean")
        ax.set_title("Oracle FiLM gamma/beta epoch trend")
        ax.legend()
        fig.savefig(path, dpi=150)
        plt.close(fig)
        outputs["oracle_film_gamma_beta_epoch_trend"] = str(path)
        return outputs

    def plot_scene_embedding(self) -> dict[str, str]:
        out_dir = self.paths["visual_scene_embedding"]
        outputs: dict[str, str] = {}
        weight = self.model.scene_embedding.weight.detach().float().cpu().numpy()
        inverse = {index: scene_id for scene_id, index in self.scene_index_map.items()}
        vector_rows = []
        for index in range(weight.shape[0]):
            row = {"scene_id": inverse[index], "scene_index": index}
            for dim, value in enumerate(weight[index]):
                row[f"emb_{dim:03d}"] = float(value)
            vector_rows.append(row)
        write_csv(
            self.paths["scene_embedding_vectors"],
            vector_rows,
            ["scene_id", "scene_index", *[f"emb_{dim:03d}" for dim in range(weight.shape[1])]],
        )
        outputs["scene_embedding_vectors"] = str(self.paths["scene_embedding_vectors"])

        centered = weight - weight.mean(axis=0, keepdims=True)
        if weight.shape[0] >= 2:
            _, _, vt = np.linalg.svd(centered, full_matrices=False)
            coords = centered @ vt[:2].T
        else:
            coords = np.zeros((weight.shape[0], 2), dtype=np.float32)
        path = out_dir / "scene_embedding_pca.png"
        fig, ax = plt.subplots(figsize=(9, 6), constrained_layout=True)
        ax.scatter(coords[:, 0], coords[:, 1], s=70, color="#6f8ab7")
        for index in range(weight.shape[0]):
            ax.annotate(inverse[index], (coords[index, 0], coords[index, 1]), fontsize=8)
        ax.set_title("Oracle scene embedding PCA")
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        fig.savefig(path, dpi=150)
        plt.close(fig)
        outputs["scene_embedding_pca"] = str(path)

        norm = weight / (np.linalg.norm(weight, axis=1, keepdims=True) + 1e-8)
        cosine = norm @ norm.T
        path = out_dir / "scene_embedding_cosine_similarity.png"
        fig, ax = plt.subplots(figsize=(8, 7), constrained_layout=True)
        im = ax.imshow(cosine, vmin=-1.0, vmax=1.0, cmap="coolwarm")
        labels = [inverse[index] for index in range(weight.shape[0])]
        ax.set_xticks(range(len(labels)))
        ax.set_yticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7)
        ax.set_yticklabels(labels, fontsize=7)
        ax.set_title("Oracle scene embedding cosine similarity")
        fig.colorbar(im, ax=ax, shrink=0.85)
        fig.savefig(path, dpi=150)
        plt.close(fig)
        outputs["scene_embedding_cosine_similarity"] = str(path)
        return outputs

    def plot_reference_comparison_visuals(
        self,
        comparison_rows: list[dict[str, Any]],
        sample_rows: list[dict[str, Any]],
        scene_rows: list[dict[str, Any]],
    ) -> dict[str, str]:
        outputs: dict[str, str] = {}
        summary = self.paths["visual_summary"]
        lookup = {row["method"]: row for row in comparison_rows}

        def bar_plot(filename: str, metric: str, title: str) -> None:
            methods = ["H1_mag", "NoChirpBaseline", "OracleSceneFiLM"]
            values = [as_float(lookup.get(method, {}).get(metric)) for method in methods]
            path = summary / filename
            fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
            ax.bar(methods, values, color=["#6f8ab7", "#999999", "#c1735d"])
            ax.set_title(title)
            ax.set_ylabel(metric)
            ax.tick_params(axis="x", rotation=15)
            fig.savefig(path, dpi=150)
            plt.close(fig)
            outputs[path.stem] = str(path)

        bar_plot("oracle_vs_baseline_mel.png", "mel_cosine", "OracleSceneFiLM vs baseline (mel)")
        bar_plot("oracle_vs_baseline_corr.png", "corr_envelope", "OracleSceneFiLM vs baseline (corr)")
        bar_plot("oracle_vs_baseline_lsd.png", "lsd", "OracleSceneFiLM vs baseline (LSD)")

        path = summary / "oracle_minus_baseline_scatter.png"
        fig, ax = plt.subplots(figsize=(7, 5), constrained_layout=True)
        ax.scatter(
            [row["baseline_mel"] for row in sample_rows],
            [row["oracle_minus_baseline_mel"] for row in sample_rows],
            s=18,
            alpha=0.75,
        )
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_xlabel("NoChirpBaseline mel")
        ax.set_ylabel("Oracle - baseline mel")
        ax.set_title("Sample-level oracle improvement")
        fig.savefig(path, dpi=150)
        plt.close(fig)
        outputs["oracle_minus_baseline_scatter"] = str(path)

        test_scene_rows = [row for row in scene_rows if row.get("split") == "test"]
        path = summary / "oracle_by_scene_mel.png"
        fig, ax = plt.subplots(figsize=(max(10, len(test_scene_rows) * 1.5), 5), constrained_layout=True)
        ax.bar(
            [row["scene_id"] for row in test_scene_rows],
            [as_float(row["oracle_minus_baseline_mel"]) for row in test_scene_rows],
            color="#8a7fb2",
        )
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_ylabel("Oracle - baseline mel")
        ax.set_title("Oracle improvement by test scene")
        ax.tick_params(axis="x", rotation=35)
        fig.savefig(path, dpi=150)
        plt.close(fig)
        outputs["oracle_by_scene_mel"] = str(path)
        return outputs

    def save_example_outputs(self, sample_rows: list[dict[str, Any]], max_examples: int = 10) -> dict[str, str]:
        outputs: dict[str, str] = {}
        if not sample_rows:
            return outputs
        selected = (
            sorted(sample_rows, key=lambda row: row["oracle_minus_baseline_mel"], reverse=True)[: max_examples // 2]
            + sorted(sample_rows, key=lambda row: row["oracle_minus_baseline_mel"])[: max_examples // 2]
        )
        sample_rate = int(self.cfg["dataset"].get("sample_rate", 16000))
        voice_rows = load_voice_manifest_by_case(self.cfg)
        csv_rows = []
        for row in selected:
            sample_id = row["sample_id"]
            manifest_row = self.manifest_rows[sample_id]
            x = np.load(manifest_row["input_path"]).astype(np.float32)
            target = np.load(manifest_row["target_path"]).astype(np.float32)
            target_1d = target[0] if target.ndim == 2 else target
            arrays = {
                "target": target_1d,
                "h1_mag": x[2],
                "hilbert": hilbert_for_sample(self.cfg, manifest_row, voice_rows, len(target_1d)),
                "restored": self.predict_one(x, manifest_row["scene_id"]),
            }
            prefix = safe_id(sample_id)
            restored_wav = self.paths["prediction_wav"] / f"{prefix}_oracle_scene_film.wav"
            save_wav(restored_wav, arrays["restored"], sample_rate)
            png = self.paths["visual_examples"] / f"{prefix}_oracle_scene_film_comparison.png"
            fig, axes = plt.subplots(4, 2, figsize=(14, 12), constrained_layout=True)
            add_waveform_panel(
                axes[0, 0],
                {
                    "target": arrays["target"],
                    "H1_mag": arrays["h1_mag"],
                    "Oracle": arrays["restored"],
                },
                sample_rate,
            )
            axes[0, 0].set_title("Waveform comparison")
            add_waveform_panel(axes[1, 0], {"residual": arrays["restored"] - arrays["h1_mag"]}, sample_rate)
            add_waveform_panel(axes[2, 0], {"error": arrays["restored"] - arrays["target"]}, sample_rate)
            axes[3, 0].axis("off")
            axes[3, 0].text(
                0.01,
                0.9,
                f"{sample_id}\nscene={row['scene_id']} speaker={row['speaker_id']}\n"
                f"oracle-baseline mel={row['oracle_minus_baseline_mel']:.4f}",
                va="top",
            )
            add_mel_panel(axes[0, 1], arrays["target"], sample_rate, "target mel")
            add_mel_panel(axes[1, 1], arrays["h1_mag"], sample_rate, "H1_mag mel")
            add_mel_panel(axes[2, 1], arrays["restored"], sample_rate, "Oracle mel")
            add_mel_panel(axes[3, 1], arrays["hilbert"], sample_rate, "Hilbert mel")
            fig.savefig(png, dpi=150)
            plt.close(fig)
            csv_rows.append({**row, "restored_wav_path": str(restored_wav), "comparison_png_path": str(png)})
        path = self.paths["visual_examples"] / "oracle_selected_examples.csv"
        write_csv(
            path,
            csv_rows,
            [
                "sample_id",
                "scene_id",
                "speaker_id",
                "h1_mel",
                "baseline_mel",
                "oracle_mel",
                "oracle_minus_baseline_mel",
                "h1_corr",
                "baseline_corr",
                "oracle_corr",
                "baseline_lsd",
                "oracle_lsd",
                "oracle_minus_baseline_lsd",
                "restored_wav_path",
                "comparison_png_path",
            ],
        )
        outputs["oracle_selected_examples"] = str(path)
        return outputs

    def latest_film_stats_table(self) -> tuple[str, str]:
        rows = read_csv_rows(self.paths["oracle_film_stats_epoch"])
        if not rows:
            return "无可用 FiLM 统计。", "gamma / beta 尚无记录。"
        epochs = sorted({int(float(row["epoch"])) for row in rows})
        latest = [row for row in rows if int(float(row["epoch"])) == epochs[-1]]
        gamma_abs = finite_mean_values([as_float(row["gamma_abs_mean"]) for row in latest])
        beta_abs = finite_mean_values([as_float(row["beta_abs_mean"]) for row in latest])
        comment = (
            "gamma / beta 仍接近 0，说明 oracle condition 的实际调制较弱。"
            if max(abs(gamma_abs), abs(beta_abs)) < 1e-4
            else "gamma / beta 已明显非零，说明 scene embedding 确实在调制 U-Net 中间特征。"
        )
        return (
            markdown_table(
                [
                    "layer_name",
                    "gamma_mean",
                    "gamma_std",
                    "beta_mean",
                    "beta_std",
                    "gamma_abs_mean",
                    "beta_abs_mean",
                ],
                [
                    [
                        row["layer_name"],
                        fmt(row["gamma_mean"], 6),
                        fmt(row["gamma_std"], 6),
                        fmt(row["beta_mean"], 6),
                        fmt(row["beta_std"], 6),
                        fmt(row["gamma_abs_mean"], 6),
                        fmt(row["beta_abs_mean"], 6),
                    ]
                    for row in latest
                ],
            ),
            comment,
        )

    def sample_tables(self, sample_rows: list[dict[str, Any]]) -> dict[str, str]:
        fields = [
            "sample_id",
            "scene_id",
            "speaker_id",
            "h1_mel",
            "baseline_mel",
            "oracle_mel",
            "oracle_minus_baseline_mel",
            "h1_corr",
            "baseline_corr",
            "oracle_corr",
            "baseline_lsd",
            "oracle_lsd",
            "oracle_minus_baseline_lsd",
        ]

        def table(rows: list[dict[str, Any]]) -> str:
            return markdown_table(
                fields,
                [
                    [
                        row.get(key)
                        if key in {"sample_id", "scene_id", "speaker_id"}
                        else fmt(row.get(key), 4)
                        for key in fields
                    ]
                    for row in rows
                ],
            )

        return {
            "best_improvement": table(sorted(sample_rows, key=lambda row: row["oracle_minus_baseline_mel"], reverse=True)[:10]),
            "worst_degradation": table(sorted(sample_rows, key=lambda row: row["oracle_minus_baseline_mel"])[:10]),
            "best_model": table(sorted(sample_rows, key=lambda row: row["oracle_mel"], reverse=True)[:10]),
            "worst_model": table(sorted(sample_rows, key=lambda row: row["oracle_mel"])[:10]),
        }

    def write_report(
        self,
        split_metric_rows: dict[str, list[dict[str, Any]]],
        summary_rows: dict[str, list[dict[str, Any]]],
        baseline_rows_by_split: dict[str, list[dict[str, Any]]],
        comparison_rows: list[dict[str, Any]],
        split_comparison_rows: list[dict[str, Any]],
        delta_rows: list[dict[str, Any]],
        scene_rows: list[dict[str, Any]],
        speaker_rows: list[dict[str, Any]],
        sample_rows: list[dict[str, Any]],
        visuals: dict[str, str],
    ) -> None:
        checkpoint = torch.load(self.paths["best"], map_location="cpu") if self.paths["best"].exists() else {}
        best_epoch = checkpoint.get("best_epoch", checkpoint.get("epoch", "NaN"))
        best_val = checkpoint.get("best_val", float("nan"))
        usage = split_usage_summary(self.manifest_rows, self.selection)
        split_table = markdown_table(
            ["split", "method", "count", *METRIC_FIELDS],
            [
                [
                    row.get("split"),
                    row.get("method"),
                    row.get("count"),
                    *[fmt(row.get(metric), 4 if metric != "waveform_l1" else 6) for metric in METRIC_FIELDS],
                ]
                for row in split_comparison_rows
            ],
        )
        scene_table = markdown_table(
            [
                "scene_id",
                "split",
                "count",
                "h1_mag_mel",
                "baseline_mel",
                "oracle_mel",
                "oracle_minus_baseline_mel",
                "h1_mag_corr",
                "baseline_corr",
                "oracle_corr",
                "oracle_minus_baseline_corr",
                "h1_mag_lsd",
                "baseline_lsd",
                "oracle_lsd",
                "oracle_minus_baseline_lsd",
            ],
            [
                [
                    row["scene_id"],
                    row["split"],
                    row["count"],
                    fmt(row["h1_mag_mel_cosine"]),
                    fmt(row["baseline_mel_cosine"]),
                    fmt(row["oracle_mel_cosine"]),
                    fmt(row["oracle_minus_baseline_mel"]),
                    fmt(row["h1_mag_corr_envelope"]),
                    fmt(row["baseline_corr_envelope"]),
                    fmt(row["oracle_corr_envelope"]),
                    fmt(row["oracle_minus_baseline_corr"]),
                    fmt(row["h1_mag_lsd"]),
                    fmt(row["baseline_lsd"]),
                    fmt(row["oracle_lsd"]),
                    fmt(row["oracle_minus_baseline_lsd"]),
                ]
                for row in scene_rows
            ],
        )
        speaker_table = markdown_table(
            [
                "speaker_id",
                "split",
                "count",
                "h1_mag_mel",
                "baseline_mel",
                "oracle_mel",
                "oracle_minus_baseline_mel",
                "h1_mag_corr",
                "baseline_corr",
                "oracle_corr",
                "oracle_minus_baseline_corr",
                "h1_mag_lsd",
                "baseline_lsd",
                "oracle_lsd",
                "oracle_minus_baseline_lsd",
            ],
            [
                [
                    row["speaker_id"],
                    row["split"],
                    row["count"],
                    fmt(row["h1_mag_mel_cosine"]),
                    fmt(row["baseline_mel_cosine"]),
                    fmt(row["oracle_mel_cosine"]),
                    fmt(row["oracle_minus_baseline_mel"]),
                    fmt(row["h1_mag_corr_envelope"]),
                    fmt(row["baseline_corr_envelope"]),
                    fmt(row["oracle_corr_envelope"]),
                    fmt(row["oracle_minus_baseline_corr"]),
                    fmt(row["h1_mag_lsd"]),
                    fmt(row["baseline_lsd"]),
                    fmt(row["oracle_lsd"]),
                    fmt(row["oracle_minus_baseline_lsd"]),
                ]
                for row in speaker_rows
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
        film_table, film_comment = self.latest_film_stats_table()
        sample_tables = self.sample_tables(sample_rows)
        lookup = {row["method"]: row for row in comparison_rows}
        h1 = lookup.get("H1_mag", {})
        baseline = lookup.get("NoChirpBaseline", {})
        oracle = lookup.get("OracleSceneFiLM", {})
        oracle_beats_h1 = as_float(oracle.get("mel_cosine")) > as_float(h1.get("mel_cosine"))
        oracle_beats_baseline = as_float(oracle.get("mel_cosine")) > as_float(baseline.get("mel_cosine"))
        test_scene_rows = [row for row in scene_rows if row.get("split") == "test"]
        best_scenes = sorted(test_scene_rows, key=lambda row: as_float(row["oracle_minus_baseline_mel"]), reverse=True)[:3]
        worst_scenes = sorted(test_scene_rows, key=lambda row: as_float(row["oracle_minus_baseline_mel"]))[:3]
        gamma_used = "是" if "明显非零" in film_comment else "否或不明显"
        continue_chirp = (
            "支持继续优化 chirp condition：oracle scene condition 有上界收益，当前 chirp 失败更可能来自条件表征或注入方式。"
            if oracle_beats_baseline
            else "暂不支持盲目强化 chirp 分支：oracle scene condition 也没有超过 no-chirp baseline，场景条件额外收益有限。"
        )
        pretrained_advice = (
            "建议继续尝试 pretrained baseline + small-FiLM finetune，用强 baseline 权重测试小幅场景补偿是否更稳。"
            if not oracle_beats_baseline
            else "仍建议追加 pretrained baseline + small-FiLM finetune，确认收益不是从头训练结构差异带来的。"
        )
        report = f"""# Closed-set Oracle Scene Embedding FiLM 上界实验报告

## 1. 实验概况

| 项目 | 内容 |
| --- | --- |
| 报告时间 | {now_text()} |
| 实验名 | {self.cfg['experiment']['name']} |
| mode | {self.mode} |
| split 文件 | {self.cfg['dataset']['split_file']} |
| split 类型 | closed-set |
| 是否自动生成 scene-stratified split | {self.split_check.get('scene_stratified_generated')} |
| scene 数量 | {len(self.scene_index_map)} |
| train/val/test 样本数 | {usage['train_samples']} / {usage['val_samples']} / {usage['test_samples']} |
| train/val/test case 数 | {usage['train_cases']} / {usage['val_cases']} / {usage['test_cases']} |
| train scenes | {', '.join(self.split_scene_list('train'))} |
| val scenes | {', '.join(self.split_scene_list('val'))} |
| test scenes | {', '.join(self.split_scene_list('test'))} |
| 所有 test scene 是否在 train 出现 | {self.split_check.get('all_test_scenes_seen_in_train')} |
| 是否使用 chirp | false |
| 是否使用 approx_channel | false |
| 是否使用 CH2 作为条件 | false |
| 是否使用 oracle scene_id embedding | true |
| best epoch | {best_epoch} |
| best val loss | {fmt(best_val, 6)} |
| best checkpoint | {self.paths['best']} |
| 模型参数量 | {count_parameters(self.model)} |

## 2. Oracle 实验意义说明

本实验不作为实际部署结果，也不验证未见场景泛化。它直接使用 `scene_id -> nn.Embedding -> FiLM` 替代 chirp encoder 输出，只用于估计理想场景条件下 FiLM 调制的潜在上界。

如果 OracleSceneFiLM 优于 no-chirp baseline，说明场景条件调制具有潜在收益，后续应优化 chirp 表征和条件注入结构；如果它仍不优于 no-chirp baseline，则说明当前数据和模型下场景条件带来的额外收益有限。

## 3. 模型结构说明

audio branch 输入 `[H1_I, H1_Q, H1_mag]`；oracle branch 输入 scene_id index，经 `nn.Embedding({len(self.scene_index_map)}, {self.cfg['condition'].get('scene_embedding_dim', 128)})` 得到 scene embedding；FiLM generator 根据 embedding 生成各层 `gamma / beta`，调制形式为 `F' = (1 + gamma) * F + beta`；decoder 输出 residual，最终 `restored = H1_mag + residual`。

## 4. Train / Val / Test 总体指标

{split_table}

## 5. Test 核心对比

{comparison_table}

## 6. 按 Scene 的结果

{scene_table}

## 7. 按 Speaker 的结果

{speaker_table}

## 8. FiLM 参数统计

{film_table}

{film_comment}

## 9. Scene Embedding 可视化

{markdown_table(['name', 'path'], [[key, value] for key, value in sorted(visuals.items()) if 'scene_embedding' in key])}

embedding 向量表：`{self.paths['scene_embedding_vectors']}`

## 10. 样本级分析

### Best oracle improvement over baseline top 10

{sample_tables['best_improvement']}

### Worst oracle degradation over baseline top 10

{sample_tables['worst_degradation']}

### Best oracle model top 10

{sample_tables['best_model']}

### Worst oracle model top 10

{sample_tables['worst_model']}

## 11. 可视化与输出

{markdown_table(['name', 'path'], [[key, value] for key, value in sorted(visuals.items())])}

## 12. 结论判断

1. 这是 closed-set，不是 LOSO。
2. 所有 test scene 是否在 train 中出现：{self.split_check.get('all_test_scenes_seen_in_train')}。
3. OracleSceneFiLM 是否优于 H1_mag：{"是" if oracle_beats_h1 else "否或不明显"}。
4. OracleSceneFiLM 是否优于 no-chirp baseline：{"是" if oracle_beats_baseline else "否或不明显"}。
5. 最受益 scene：{'; '.join(f"{row['scene_id']} ({fmt(row['oracle_minus_baseline_mel'])})" for row in best_scenes)}。
6. 变差最多 scene：{'; '.join(f"{row['scene_id']} ({fmt(row['oracle_minus_baseline_mel'])})" for row in worst_scenes)}。
7. gamma / beta 是否说明模型使用了 scene condition：{gamma_used}。
8. scene embedding 是否呈现物理相关聚类：见 `scene_embedding_pca.png` 与 `scene_embedding_cosine_similarity.png`，本报告不把可视聚类解释为部署能力。
9. 是否支持继续优化 chirp condition：{continue_chirp}
10. 是否建议尝试 pretrained baseline + small-FiLM：{pretrained_advice}
"""
        write_text(self.paths["report"], report)

    def evaluate_and_report(self) -> None:
        self.load_best_or_checkpoint()
        self.load_epoch_rows_from_log()
        split_rows, summaries = self.evaluate_by_split()
        baseline_rows_by_split = self.load_baseline_rows_by_split()
        comparison_rows, delta_rows = self.write_oracle_comparisons(split_rows, baseline_rows_by_split)
        split_comparison_rows = self.split_reference_rows(summaries, baseline_rows_by_split)
        scene_rows = self.comparison_by_group(split_rows, baseline_rows_by_split, "scene_id", self.paths["oracle_vs_baseline_by_scene"])
        speaker_rows = self.comparison_by_group(
            split_rows,
            baseline_rows_by_split,
            "speaker_id",
            self.paths["oracle_vs_baseline_by_speaker"],
        )
        test_rows = split_rows.get("test") or next(iter(split_rows.values()))
        baseline_test_rows = baseline_rows_by_split.get("test") or next(iter(baseline_rows_by_split.values()), [])
        sample_rows = self.sample_level_analysis(test_rows, baseline_test_rows)
        visuals: dict[str, str] = {}
        if self.save_visuals and bool(self.cfg.get("visualization", {}).get("enabled", True)):
            visuals.update(make_summary_visuals(self.epoch_rows, test_rows, self.paths))
            visuals.update(make_split_summary_visuals(split_rows, self.paths))
            visuals.update(self.plot_reference_comparison_visuals(comparison_rows, sample_rows, scene_rows))
            visuals.update(self.plot_film_statistics())
            visuals.update(self.plot_scene_embedding())
            visuals.update(self.save_example_outputs(sample_rows, int(self.cfg.get("eval", {}).get("max_prediction_wavs", 20))))
        self.write_report(
            split_rows,
            summaries,
            baseline_rows_by_split,
            comparison_rows,
            split_comparison_rows,
            delta_rows,
            scene_rows,
            speaker_rows,
            sample_rows,
            visuals,
        )

    def run(self) -> None:
        if self.eval_only:
            self.evaluate_and_report()
            return
        self.write_oracle_debug_shapes()
        self.train()
        self.evaluate_and_report()
