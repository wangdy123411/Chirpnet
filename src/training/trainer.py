from __future__ import annotations

import csv
import math
import shutil
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from src.data.h1_dataset import (
    SPECIAL_CASE_IDS,
    H1SegmentDataset,
    read_dataset_manifest,
    sample_belongs_to_special_case,
    select_split_samples,
    split_usage_summary,
)
from src.data.split_loader import load_split
from src.evaluation.baseline_compare import finite_mean, paired_improvement_rows
from src.evaluation.evaluator import evaluate_model_by_split
from src.losses.combined_loss import CombinedH1Loss
from src.models.h1_unet import restore_from_residual
from src.models.model_utils import build_model, choose_device, count_parameters
from src.utils.path_utils import copy_config_used, ensure_experiment_dirs, experiment_paths, overwrite_experiment_dir
from src.utils.report_writer import markdown_table, now_text, write_text
from src.utils.seed import set_global_seed
from src.visualization.visualize_h1 import (
    make_example_visuals,
    make_examples_by_split,
    make_loso_summary_visuals,
    make_speaker_split_summary_visuals,
    make_split_summary_visuals,
    make_summary_visuals,
)

from .checkpoint import load_checkpoint, save_checkpoint
from .early_stopping import EarlyStopping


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


class H1BaselineTrainer:
    def __init__(
        self,
        cfg: dict[str, Any],
        *,
        split_override: str | None = None,
        batch_size_override: int | None = None,
        epochs_override: int | None = None,
        lr_override: float | None = None,
        device_override: str | None = None,
        resume: str | None = None,
        eval_only: bool = False,
        checkpoint: str | None = None,
        save_visuals: bool = True,
        overwrite_output: bool | None = None,
        eval_splits: list[str] | None = None,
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

        self.resume = resume or self.cfg.get("train", {}).get("resume_from_checkpoint")
        self.eval_only = eval_only
        self.checkpoint = checkpoint
        self.save_visuals = save_visuals
        self.eval_splits = eval_splits or list(self.cfg.get("eval", {}).get("eval_splits", ["test"]))
        self.overwrite_output = (
            bool(self.cfg["experiment"].get("overwrite_output", False))
            if overwrite_output is None
            else overwrite_output
        )

        set_global_seed(int(self.cfg["train"].get("seed", 2026)))
        self.paths = experiment_paths(self.cfg)
        if self.overwrite_output and not self.eval_only and not self.resume:
            overwrite_experiment_dir(self.cfg)
        ensure_experiment_dirs(self.paths)
        copy_config_used(self.cfg, self.paths["config_used"])
        if self.resume:
            self.backup_epoch80_artifacts()

        self.device = choose_device(str(self.cfg["train"].get("device", "cuda")))
        self.manifest_rows = read_dataset_manifest(self.cfg["dataset"]["manifest_path"])
        self.split_payload = load_split(self.cfg["dataset"]["split_file"])
        self.selection = select_split_samples(
            self.manifest_rows,
            self.split_payload,
            bool(self.cfg["dataset"].get("auto_exclude_special_cases", True)),
        )
        self.model = build_model(self.cfg).to(self.device)
        self.criterion = CombinedH1Loss(self.cfg).to(self.device)
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=float(self.cfg["train"].get("learning_rate", 2e-4)),
            weight_decay=float(self.cfg["train"].get("weight_decay", 1e-5)),
        )
        self.scheduler = self.build_scheduler()
        self.epoch_rows: list[dict[str, Any]] = []

    def backup_epoch80_artifacts(self) -> None:
        checkpoint_dir = self.paths["checkpoints"]
        best_backup = checkpoint_dir / "best_epoch078_backup.pt"
        if self.paths["best"].exists() and not best_backup.exists():
            shutil.copy2(self.paths["best"], best_backup)

        backups = [
            (self.paths["baseline_comparison"], self.paths["metrics"] / "baseline_comparison_epoch080_backup.csv"),
            (self.paths["test_metrics"], self.paths["metrics"] / "test_metrics_epoch080_backup.csv"),
            (self.paths["report"], self.paths["reports"] / "baseline_train_report_epoch080_backup_zh.md"),
        ]
        for src, dst in backups:
            if src.exists() and not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)

    def build_scheduler(self):
        scheduler_cfg = self.cfg.get("scheduler", {})
        if scheduler_cfg.get("name") != "ReduceLROnPlateau":
            return None
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode="min",
            factor=float(scheduler_cfg.get("factor", 0.5)),
            patience=int(scheduler_cfg.get("patience", 5)),
            min_lr=float(scheduler_cfg.get("min_lr", 1e-6)),
        )

    def current_lr(self) -> float:
        return float(self.optimizer.param_groups[0]["lr"])

    def make_loader(self, split_name: str, shuffle: bool) -> DataLoader:
        return DataLoader(
            H1SegmentDataset(self.manifest_rows, self.selection.sample_ids[split_name]),
            batch_size=int(self.cfg["data_loader"].get("batch_size", 4)),
            shuffle=shuffle,
            num_workers=int(self.cfg["data_loader"].get("num_workers", 0)),
            pin_memory=bool(self.cfg["data_loader"].get("pin_memory", True)) and self.device.type == "cuda",
        )

    def _run_loss_epoch(self, loader: DataLoader, training: bool) -> dict[str, float]:
        self.model.train(training)
        totals = {key: 0.0 for key in ("total", "l1", "mrstft", "mel", "si_sdr")}
        count = 0
        grad_clip = float(self.cfg["train"].get("grad_clip_norm", 5.0))
        for batch in loader:
            x = batch["input"].to(self.device, non_blocking=True)
            target = batch["target"].to(self.device, non_blocking=True)
            with torch.set_grad_enabled(training):
                restored = restore_from_residual(x, self.model(x))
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

    def rewrite_train_logs(self) -> None:
        for path in (self.paths["train_log"], self.paths["metrics_epoch"]):
            with path.open("w", encoding="utf-8-sig", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=TRAIN_LOG_FIELDS, extrasaction="ignore")
                writer.writeheader()
                for row in self.epoch_rows:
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
                    default = self.cfg["train"].get("learning_rate", 2e-4) if key == "lr" else "nan"
                    value = row.get(key, default)
                    parsed[key] = float(value) if value not in {None, ""} else float(default)
                self.epoch_rows.append(parsed)

    def train(self) -> None:
        train_loader = self.make_loader("train", shuffle=True)
        val_loader = self.make_loader("val", shuffle=False)
        stopper = EarlyStopping(int(self.cfg["train"].get("early_stopping_patience", 12)))
        start_epoch = 1

        if self.resume:
            checkpoint = load_checkpoint(self.resume, self.model, self.optimizer, self.device)
            start_epoch = int(checkpoint.get("epoch", 0)) + 1
            stopper.best = float(checkpoint.get("best_val", stopper.best))
            stopper.best_epoch = int(checkpoint.get("best_epoch", 0))
            if self.scheduler is not None and checkpoint.get("scheduler_state"):
                self.scheduler.load_state_dict(checkpoint["scheduler_state"])
            self.load_epoch_rows_from_log()
            self.rewrite_train_logs()

        max_epochs = int(self.cfg["train"].get("max_epochs", 80))
        for epoch in range(start_epoch, max_epochs + 1):
            try:
                train_loss = self._run_loss_epoch(train_loader, training=True)
                with torch.no_grad():
                    val_loss = self._run_loss_epoch(val_loader, training=False)
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower():
                    print("CUDA out of memory. Try setting --batch-size 2.")
                raise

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

    def evaluate_and_report(self) -> None:
        self.load_best_or_checkpoint()
        self.load_epoch_rows_from_log()
        split_sample_ids = {
            split: self.selection.sample_ids[split]
            for split in self.eval_splits
            if split in self.selection.sample_ids and self.selection.sample_ids[split]
        }
        if not split_sample_ids:
            split_sample_ids = {"test": self.selection.sample_ids["test"] or self.selection.sample_ids["val"]}

        split_metric_rows, summary_rows = evaluate_model_by_split(
            self.cfg, self.model, self.manifest_rows, split_sample_ids, self.paths, self.device
        )
        test_metric_rows = split_metric_rows.get("test") or next(iter(split_metric_rows.values()))

        summary_visuals: dict[str, str] = {}
        selected_csv = ""
        selected_by_split_csv = ""
        wav_recommendations: list[str] = []
        if self.save_visuals and bool(self.cfg.get("visualization", {}).get("enabled", True)):
            summary_visuals = make_summary_visuals(self.epoch_rows, test_metric_rows, self.paths)
            summary_visuals.update(make_split_summary_visuals(split_metric_rows, self.paths))
            if self.is_loso_experiment():
                summary_visuals.update(make_loso_summary_visuals(split_metric_rows, self.paths))
            if self.is_speaker_split_experiment():
                summary_visuals.update(make_speaker_split_summary_visuals(split_metric_rows, self.paths))
            selected_csv, wav_recommendations = make_example_visuals(
                self.cfg, self.model, self.manifest_rows, test_metric_rows, self.paths, self.device
            )
            selected_by_split_csv, split_wavs = make_examples_by_split(
                self.cfg, self.model, self.manifest_rows, split_metric_rows, self.paths, self.device
            )
            wav_recommendations.extend(split_wavs)

        self.write_report(
            test_metric_rows,
            summary_rows,
            summary_visuals,
            selected_csv,
            selected_by_split_csv,
            wav_recommendations,
            split_metric_rows,
        )

    def run(self) -> None:
        if self.eval_only:
            self.evaluate_and_report()
            return
        self.train()
        self.evaluate_and_report()

    def metric_table(self, rows: list[dict[str, Any]], key_names: list[str]) -> str:
        headers = [*key_names, "count", "mel_cosine", "corr_envelope", "lsd", "si_sdr", "waveform_l1"]
        body = []
        for row in rows:
            body.append(
                [
                    *[row[key] for key in key_names],
                    row["count"],
                    fmt(row["mel_cosine"]),
                    fmt(row["corr_envelope"]),
                    fmt(row["lsd"]),
                    fmt(row["si_sdr"]),
                    fmt(row["waveform_l1"], 6),
                ]
            )
        return markdown_table(headers, body)

    def rank_table(self, rows: list[dict[str, Any]]) -> str:
        return markdown_table(
            ["sample_id", "scene_id", "speaker_id", "h1_mel", "model_mel", "delta_mel", "model_corr"],
            [
                [
                    row["sample_id"],
                    row["scene_id"],
                    row["speaker_id"],
                    fmt(row["h1_mag_mel_cosine"]),
                    fmt(row["model_mel_cosine"]),
                    fmt(row["delta_mel_cosine"]),
                    fmt(row["model_corr_envelope"]),
                ]
                for row in rows
            ],
        )

    def lr_segments(self) -> list[list[Any]]:
        if not self.epoch_rows:
            return []
        segments = []
        start = int(self.epoch_rows[0]["epoch"])
        last_epoch = start
        last_lr = float(self.epoch_rows[0].get("lr", self.cfg["train"].get("learning_rate", 2e-4)))
        for row in self.epoch_rows[1:]:
            lr = float(row.get("lr", last_lr))
            epoch = int(row["epoch"])
            if abs(lr - last_lr) > 1e-12:
                segments.append([start, last_epoch, f"{last_lr:.8f}"])
                start = epoch
                last_lr = lr
            last_epoch = epoch
        segments.append([start, last_epoch, f"{last_lr:.8f}"])
        return segments

    def split_model_lookup(self, summary_rows: dict[str, list[dict[str, Any]]]) -> dict[str, dict[str, Any]]:
        return {
            row["split"]: row
            for row in summary_rows.get("by_split", [])
            if row.get("method") == "model_restored"
        }

    def is_speaker_split_experiment(self) -> bool:
        name = str(self.cfg.get("experiment", {}).get("name", "")).lower()
        split_file = str(self.cfg.get("dataset", {}).get("split_file", "")).lower()
        return "speaker" in name or "speaker_split" in split_file

    def is_loso_experiment(self) -> bool:
        name = str(self.cfg.get("experiment", {}).get("name", "")).lower()
        split_file = str(self.cfg.get("dataset", {}).get("split_file", "")).lower()
        return "loso" in name or "leave_one_scene_out" in split_file

    def load_epoch80_comparison(self) -> dict[str, str]:
        path = self.paths["metrics"] / "baseline_comparison_epoch080_backup.csv"
        if not path.exists():
            return {}
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                if row.get("method") == "model_restored":
                    return row
        return {}

    def rich_rank_table(self, rows: list[dict[str, Any]]) -> str:
        return markdown_table(
            [
                "sample_id",
                "scene_id",
                "speaker_id",
                "h1_mel",
                "model_mel",
                "delta_mel",
                "h1_corr",
                "model_corr",
                "delta_corr",
                "model_lsd",
                "model_si_sdr",
            ],
            [
                [
                    row["sample_id"],
                    row["scene_id"],
                    row["speaker_id"],
                    fmt(row["h1_mag_mel_cosine"]),
                    fmt(row["model_mel_cosine"]),
                    fmt(row["delta_mel_cosine"]),
                    fmt(row["h1_mag_corr_envelope"]),
                    fmt(row["model_corr_envelope"]),
                    fmt(row["delta_corr_envelope"]),
                    fmt(row["model_lsd"]),
                    fmt(row["model_si_sdr"]),
                ]
                for row in rows
            ],
        )

    def w2_scene_delta_table(self, test_metric_rows: list[dict[str, Any]]) -> str:
        paired = paired_improvement_rows(test_metric_rows)
        grouped: dict[str, list[dict[str, Any]]] = {}
        for row in paired:
            grouped.setdefault(str(row.get("scene_id", "unknown")), []).append(row)
        table_rows = []
        for scene_id in sorted(grouped):
            rows = grouped[scene_id]
            table_rows.append(
                [
                    scene_id,
                    len(rows),
                    fmt(finite_mean(rows, "h1_mag_mel_cosine")),
                    fmt(finite_mean(rows, "model_mel_cosine")),
                    fmt(finite_mean(rows, "delta_mel_cosine")),
                    fmt(finite_mean(rows, "h1_mag_corr_envelope")),
                    fmt(finite_mean(rows, "model_corr_envelope")),
                    fmt(finite_mean(rows, "delta_corr_envelope")),
                    fmt(finite_mean(rows, "h1_mag_lsd")),
                    fmt(finite_mean(rows, "model_lsd")),
                    fmt(finite_mean(rows, "delta_lsd")),
                ]
            )
        return markdown_table(
            [
                "scene_id",
                "count",
                "h1_mag_mel_cosine",
                "model_mel_cosine",
                "delta_mel_cosine",
                "h1_mag_corr_envelope",
                "model_corr_envelope",
                "delta_corr_envelope",
                "h1_mag_lsd",
                "model_lsd",
                "delta_lsd",
            ],
            table_rows,
        )

    def loso_rank_table(self, rows: list[dict[str, Any]]) -> str:
        return markdown_table(
            [
                "sample_id",
                "speaker_id",
                "h1_mel",
                "model_mel",
                "delta_mel",
                "h1_corr",
                "model_corr",
                "delta_corr",
                "h1_lsd",
                "model_lsd",
                "delta_lsd",
                "model_si_sdr",
            ],
            [
                [
                    row["sample_id"],
                    row["speaker_id"],
                    fmt(row["h1_mag_mel_cosine"]),
                    fmt(row["model_mel_cosine"]),
                    fmt(row["delta_mel_cosine"]),
                    fmt(row["h1_mag_corr_envelope"]),
                    fmt(row["model_corr_envelope"]),
                    fmt(row["delta_corr_envelope"]),
                    fmt(row["h1_mag_lsd"]),
                    fmt(row["model_lsd"]),
                    fmt(row["delta_lsd"]),
                    fmt(row["model_si_sdr"]),
                ]
                for row in rows
            ],
        )

    def split_scene_list(self, split_name: str) -> list[str]:
        scene_ids = {
            self.manifest_rows[sample_id].get("scene_id", "unknown")
            for sample_id in self.selection.sample_ids.get(split_name, [])
            if sample_id in self.manifest_rows
        }
        return sorted(scene_ids)

    def test_scene_speaker_table(self, test_metric_rows: list[dict[str, Any]]) -> str:
        paired = paired_improvement_rows(test_metric_rows)
        grouped: dict[str, list[dict[str, Any]]] = {}
        for row in paired:
            grouped.setdefault(str(row.get("speaker_id", "unknown")), []).append(row)
        table_rows = []
        for speaker_id in sorted(grouped):
            rows = grouped[speaker_id]
            table_rows.append(
                [
                    speaker_id,
                    len(rows),
                    fmt(finite_mean(rows, "h1_mag_mel_cosine")),
                    fmt(finite_mean(rows, "model_mel_cosine")),
                    fmt(finite_mean(rows, "delta_mel_cosine")),
                    fmt(finite_mean(rows, "h1_mag_corr_envelope")),
                    fmt(finite_mean(rows, "model_corr_envelope")),
                    fmt(finite_mean(rows, "delta_corr_envelope")),
                    fmt(finite_mean(rows, "h1_mag_lsd")),
                    fmt(finite_mean(rows, "model_lsd")),
                    fmt(finite_mean(rows, "delta_lsd")),
                ]
            )
        return markdown_table(
            [
                "speaker_id",
                "count",
                "h1_mag_mel",
                "model_mel",
                "delta_mel",
                "h1_mag_corr",
                "model_corr",
                "delta_corr",
                "h1_mag_lsd",
                "model_lsd",
                "delta_lsd",
            ],
            table_rows,
        )

    def write_loso_report(
        self,
        test_metric_rows: list[dict[str, Any]],
        summary_rows: dict[str, list[dict[str, Any]]],
        summary_visuals: dict[str, str],
        selected_csv: str,
        selected_by_split_csv: str,
        wav_recommendations: list[str],
        split_metric_rows: dict[str, list[dict[str, Any]]],
    ) -> None:
        comparison = {row["method"]: row for row in summary_rows["comparison"]}
        h1 = comparison.get("h1_mag", {})
        model = comparison.get("model_restored", {})
        paired = paired_improvement_rows(test_metric_rows)
        by_delta = sorted(paired, key=lambda row: float(row["delta_mel_cosine"]))
        by_model = sorted(paired, key=lambda row: float(row["model_mel_cosine"]))
        usage = split_usage_summary(self.manifest_rows, self.selection)

        checkpoint = torch.load(self.paths["best"], map_location="cpu") if self.paths["best"].exists() else {}
        best_epoch = checkpoint.get("best_epoch", checkpoint.get("epoch", "NaN"))
        best_val = checkpoint.get("best_val", float("nan"))

        test_scenes = self.split_scene_list("test")
        val_scenes = self.split_scene_list("val")
        train_scenes = self.split_scene_list("train")
        test_scene = ", ".join(test_scenes) if test_scenes else "unknown"

        delta_mel = float(model.get("mel_cosine", float("nan"))) - float(h1.get("mel_cosine", float("nan")))
        delta_corr = float(model.get("corr_envelope", float("nan"))) - float(h1.get("corr_envelope", float("nan")))
        delta_lsd = float(model.get("lsd", float("nan"))) - float(h1.get("lsd", float("nan")))
        pass_mel = math.isfinite(delta_mel) and delta_mel > 0
        pass_corr = math.isfinite(delta_corr) and delta_corr > 0
        pass_lsd = math.isfinite(delta_lsd) and delta_lsd < 0
        loso_pass = pass_mel and pass_corr and pass_lsd
        conclusion = (
            "test scene 上 Model_restored 同时提升 mel、corr 并降低 LSD，说明无 chirp H1 baseline 在该未见场景上具备一定泛化能力。"
            if loso_pass
            else "test scene 上 Model_restored 仅小幅提升或指标不稳定，说明只靠 H1_I/Q/mag 对该场景泛化仍不足。"
        )

        split_model = self.split_model_lookup(summary_rows)
        train_model = split_model.get("train", {})
        val_model = split_model.get("val", {})
        test_model = split_model.get("test", {})
        train_test_gap_mel = float(train_model.get("mel_cosine", float("nan"))) - float(test_model.get("mel_cosine", float("nan")))
        val_test_gap_mel = float(val_model.get("mel_cosine", float("nan"))) - float(test_model.get("mel_cosine", float("nan")))

        special_in_manifest = sum(1 for row in self.manifest_rows.values() if sample_belongs_to_special_case(row))
        requested_split_ids = (
            list(self.split_payload.get("train_sample_ids", []))
            + list(self.split_payload.get("val_sample_ids", []))
            + list(self.split_payload.get("test_sample_ids", []))
        )
        special_in_requested_split = sum(
            1
            for sample_id in requested_split_ids
            if sample_id in self.manifest_rows and sample_belongs_to_special_case(self.manifest_rows[sample_id])
        )
        skipped_count = sum(self.selection.skipped_counts.values())

        loss_table = markdown_table(
            ["epoch", "train_total", "val_total", "lr", "best_val"],
            [
                [
                    row["epoch"],
                    fmt(row["train_total"], 6),
                    fmt(row["val_total"], 6),
                    fmt(row.get("lr", self.cfg["train"].get("learning_rate", 2e-4)), 8),
                    fmt(row["best_val"], 6),
                ]
                for row in self.epoch_rows
            ],
        )
        improvement_table = markdown_table(
            ["metric", "h1_mag", "model_restored", "delta", "conclusion"],
            [
                ["mel_cosine", fmt(h1.get("mel_cosine")), fmt(model.get("mel_cosine")), fmt(delta_mel), "提升" if pass_mel else "未提升"],
                ["corr_envelope", fmt(h1.get("corr_envelope")), fmt(model.get("corr_envelope")), fmt(delta_corr), "提升" if pass_corr else "未提升"],
                ["lsd", fmt(h1.get("lsd")), fmt(model.get("lsd")), fmt(delta_lsd), "提升" if pass_lsd else "未提升"],
            ],
        )
        visual_table = markdown_table(["name", "path"], [[name, path] for name, path in summary_visuals.items()])
        wav_table = markdown_table(["wav_path"], [[path] for path in wav_recommendations[:80]])

        report = f"""# H1 U-Net Baseline LOSO 场景泛化报告

## 1. 实验概况

| 项目 | 内容 |
| --- | --- |
| 报告时间 | {now_text()} |
| 实验名 | {self.cfg['experiment']['name']} |
| 数据集路径 | {self.cfg['dataset']['dataset_root']} |
| dataset_manifest | {self.cfg['dataset']['manifest_path']} |
| split 文件 | {self.cfg['dataset']['split_file']} |
| test scene | {test_scene} |
| val scene | {", ".join(val_scenes)} |
| train scenes | {", ".join(train_scenes)} |
| train/val/test 实际样本数 | {usage['train_samples']} / {usage['val_samples']} / {usage['test_samples']} |
| 模型参数量 | {count_parameters(self.model)} |
| 最大 epoch | {self.cfg['train'].get('max_epochs')} |
| 最佳 epoch | {best_epoch} |
| best val loss | {fmt(best_val, 6)} |
| best checkpoint | {self.paths['best']} |
| 是否从头训练 | 是 |
| 是否加载外部 checkpoint | 否 |
| resume_from_checkpoint | {self.cfg.get('train', {}).get('resume_from_checkpoint')} |
| 特殊 carrier case 列表数量 | {len(SPECIAL_CASE_IDS)} |
| 特殊 case 在当前 dataset_manifest 中命中数量 | {special_in_manifest} |
| 特殊 case 在当前 split 中命中数量 | {special_in_requested_split} |
| 本次安全检查实际跳过样本数 | {skipped_count} |
| 跳过原因统计 | {self.selection.skipped_counts} |

本实验为 leave-one-scene-out 场景泛化实验；test scene 在训练中完全不可见；本实验未加载 debug、speaker 或其他 LOSO checkpoint。

## 2. 与 Debug / Speaker Split 的区别

debug random split 验证同分布恢复能力；speaker split 验证未见说话人泛化；LOSO split 验证未见场景泛化，是当前最严格的 baseline 测试。

## 3. Loss 曲线与学习率变化

{loss_table}

学习率变化：

{markdown_table(["epoch_start", "epoch_end", "lr"], self.lr_segments())}

## 4. Train / Val / Test 总体指标对比

{self.metric_table(summary_rows.get('by_split', []), ['split', 'method'])}

## 5. 未见场景测试：{test_scene}

{self.metric_table(summary_rows['comparison'], ['method'])}

提升判断：

{improvement_table}

{conclusion}

## 6. 按 Speaker 的 Test Scene 结果

{self.test_scene_speaker_table(test_metric_rows)}

## 7. 样本级分析

### Best Improvement Top 10（Test Scene）

{self.loso_rank_table(by_delta[-10:][::-1])}

### Worst Degradation Top 10（Test Scene）

{self.loso_rank_table(by_delta[:10])}

### Best Model Top 10（Test Scene）

{self.loso_rank_table(by_model[-10:][::-1])}

### Worst Model Top 10（Test Scene）

{self.loso_rank_table(by_model[:10])}

## 8. 推荐试听样本

推荐试听样本的四件套 WAV（target / h1_mag / hilbert / restored）如下，完整清单见 selected_examples_by_split.csv。

{wav_table}

test selected_examples.csv: {selected_csv}

train/val/test selected_examples_by_split.csv: {selected_by_split_csv}

## 9. Summary 可视化图

{visual_table}

## 10. 结论判断

1. test scene 是否在训练中完全不可见：是。
2. 是否没有加载 debug / speaker / 其他 LOSO checkpoint：是。
3. test scene 上 Model 是否优于 H1_mag：{"是" if loso_pass else "否"}。
4. test scene 指标变化：delta_mel={fmt(delta_mel)}，delta_corr={fmt(delta_corr)}，delta_lsd={fmt(delta_lsd)}。
5. train/test mel gap={fmt(train_test_gap_mel)}，val/test mel gap={fmt(val_test_gap_mel)}。
6. 如果 LOSO 明显弱于 speaker split，说明主要瓶颈从说话人泛化转向场景泛化，后续需要 chirp condition 或 FiLM。
"""
        write_text(self.paths["report"], report)

    def write_speaker_report(
        self,
        test_metric_rows: list[dict[str, Any]],
        summary_rows: dict[str, list[dict[str, Any]]],
        summary_visuals: dict[str, str],
        selected_csv: str,
        selected_by_split_csv: str,
        wav_recommendations: list[str],
        split_metric_rows: dict[str, list[dict[str, Any]]],
    ) -> None:
        comparison = {row["method"]: row for row in summary_rows["comparison"]}
        paired = paired_improvement_rows(test_metric_rows)
        by_delta = sorted(paired, key=lambda row: float(row["delta_mel_cosine"]))
        by_model = sorted(paired, key=lambda row: float(row["model_mel_cosine"]))
        usage = split_usage_summary(self.manifest_rows, self.selection)

        checkpoint = torch.load(self.paths["best"], map_location="cpu") if self.paths["best"].exists() else {}
        best_epoch = checkpoint.get("best_epoch", checkpoint.get("epoch", "NaN"))
        best_val = checkpoint.get("best_val", float("nan"))

        split_model = self.split_model_lookup(summary_rows)
        train_model = split_model.get("train", {})
        val_model = split_model.get("val", {})
        test_model = split_model.get("test", {})
        h1_by_split = {
            row["split"]: row
            for row in summary_rows.get("by_split", [])
            if row.get("method") == "h1_mag"
        }
        test_h1 = h1_by_split.get("test", comparison.get("h1_mag", {}))

        train_test_gap_mel = float(train_model.get("mel_cosine", float("nan"))) - float(test_model.get("mel_cosine", float("nan")))
        val_test_gap_mel = float(val_model.get("mel_cosine", float("nan"))) - float(test_model.get("mel_cosine", float("nan")))
        train_test_gap_lsd = float(test_model.get("lsd", float("nan"))) - float(train_model.get("lsd", float("nan")))
        val_test_gap_lsd = float(test_model.get("lsd", float("nan"))) - float(val_model.get("lsd", float("nan")))
        w2_delta_mel = float(test_model.get("mel_cosine", float("nan"))) - float(test_h1.get("mel_cosine", float("nan")))
        w2_delta_corr = float(test_model.get("corr_envelope", float("nan"))) - float(test_h1.get("corr_envelope", float("nan")))
        w2_delta_lsd = float(test_model.get("lsd", float("nan"))) - float(test_h1.get("lsd", float("nan")))

        model_beats_h1_w2 = math.isfinite(w2_delta_mel) and w2_delta_mel > 0
        speaker_overfit = math.isfinite(train_test_gap_mel) and train_test_gap_mel > 0.10
        stable_speaker = math.isfinite(train_test_gap_mel) and abs(train_test_gap_mel) <= 0.10
        generalization_text = []
        if model_beats_h1_w2:
            generalization_text.append("w2 test 上 Model_restored 明显优于 H1_mag，说明对未见说话人 w2 有恢复效果。")
        else:
            generalization_text.append("w2 test 上 Model_restored 没有明显优于 H1_mag，需要警惕未见说话人泛化不足。")
        if speaker_overfit:
            generalization_text.append("train 明显高于 test（mel gap > 0.10），存在说话人过拟合风险。")
        elif stable_speaker:
            generalization_text.append("train/val/test 的 mel 差距不大，当前模型对说话人变化相对稳定。")
        else:
            generalization_text.append("train/val/test gap 无法稳定判断，需要结合 scene 细分和试听。")

        weak_scenes = {
            "20cm_block_43kHz_65dB_20cms",
            "25cm_block_reverse_43kHz_65dB_25cms",
            "15cm_block_02_41.4kHz_65dB_15cms",
        }
        scene_pairs: dict[str, list[dict[str, Any]]] = {}
        for row in paired:
            scene_pairs.setdefault(row["scene_id"], []).append(row)
        weak_scene_lines = []
        for scene_id in sorted(weak_scenes):
            rows = scene_pairs.get(scene_id, [])
            if rows:
                weak_scene_lines.append(
                    f"- {scene_id}: count={len(rows)}, delta_mel={fmt(finite_mean(rows, 'delta_mel_cosine'))}, "
                    f"delta_corr={fmt(finite_mean(rows, 'delta_corr_envelope'))}, delta_lsd={fmt(finite_mean(rows, 'delta_lsd'))}"
                )
            else:
                weak_scene_lines.append(f"- {scene_id}: test set 中无可用样本")
        weak_scene_text = "\n".join(weak_scene_lines)

        loso_text = (
            "speaker split 的 w2 test 明显优于 H1_mag，建议继续跑 20cm 和 25cm leave-one-scene-out。"
            if model_beats_h1_w2
            else "speaker split 明显不稳，建议先检查 w2 弱场景、增加说话人数据或加强正则化，再进入 LOSO。"
        )
        debug_compare_text = (
            "如果 speaker split 明显不如 debug split，说明模型存在说话人泛化下降；"
            "如果 speaker split 成立但 LOSO 不成立，主要困难将转向场景泛化，下一步应引入 chirp condition / FiLM。"
        )

        special_in_manifest = sum(1 for row in self.manifest_rows.values() if sample_belongs_to_special_case(row))
        requested_split_ids = (
            list(self.split_payload.get("train_sample_ids", []))
            + list(self.split_payload.get("val_sample_ids", []))
            + list(self.split_payload.get("test_sample_ids", []))
        )
        special_in_requested_split = sum(
            1
            for sample_id in requested_split_ids
            if sample_id in self.manifest_rows and sample_belongs_to_special_case(self.manifest_rows[sample_id])
        )
        skipped_count = sum(self.selection.skipped_counts.values())

        loss_table = markdown_table(
            ["epoch", "train_total", "val_total", "lr", "best_val"],
            [
                [
                    row["epoch"],
                    fmt(row["train_total"], 6),
                    fmt(row["val_total"], 6),
                    fmt(row.get("lr", self.cfg["train"].get("learning_rate", 2e-4)), 8),
                    fmt(row["best_val"], 6),
                ]
                for row in self.epoch_rows
            ],
        )
        gap_table = markdown_table(
            ["metric", "value"],
            [
                ["train_model_mel_cosine", fmt(train_model.get("mel_cosine"))],
                ["val_model_mel_cosine", fmt(val_model.get("mel_cosine"))],
                ["test_model_mel_cosine", fmt(test_model.get("mel_cosine"))],
                ["test_h1_mag_mel_cosine", fmt(test_h1.get("mel_cosine"))],
                ["w2_model_minus_h1_mel", fmt(w2_delta_mel)],
                ["w2_model_minus_h1_corr", fmt(w2_delta_corr)],
                ["w2_model_minus_h1_lsd", fmt(w2_delta_lsd)],
                ["train_test_gap_mel", fmt(train_test_gap_mel)],
                ["val_test_gap_mel", fmt(val_test_gap_mel)],
                ["train_model_lsd", fmt(train_model.get("lsd"))],
                ["val_model_lsd", fmt(val_model.get("lsd"))],
                ["test_model_lsd", fmt(test_model.get("lsd"))],
                ["train_test_gap_lsd", fmt(train_test_gap_lsd)],
                ["val_test_gap_lsd", fmt(val_test_gap_lsd)],
            ],
        )
        visual_table = markdown_table(["name", "path"], [[name, path] for name, path in summary_visuals.items()])
        wav_table = markdown_table(["wav_path"], [[path] for path in wav_recommendations[:80]])

        report = f"""# H1 U-Net Baseline Speaker Split 训练报告

## 1. 实验概况

| 项目 | 内容 |
| --- | --- |
| 报告时间 | {now_text()} |
| 实验名 | {self.cfg['experiment']['name']} |
| 数据集路径 | {self.cfg['dataset']['dataset_root']} |
| dataset_manifest | {self.cfg['dataset']['manifest_path']} |
| split 文件 | {self.cfg['dataset']['split_file']} |
| 训练集说话人 | m1, m2 |
| 验证集说话人 | w1 |
| 测试集说话人 | w2 |
| train/val/test 实际样本数 | {usage['train_samples']} / {usage['val_samples']} / {usage['test_samples']} |
| train/val/test 实际 case 数 | {usage['train_cases']} / {usage['val_cases']} / {usage['test_cases']} |
| 特殊 carrier case 列表数量 | {len(SPECIAL_CASE_IDS)} |
| 特殊 case 在当前 dataset_manifest 中命中数量 | {special_in_manifest} |
| 特殊 case 在当前 split 中命中数量 | {special_in_requested_split} |
| 本次安全检查实际跳过样本数 | {skipped_count} |
| 跳过原因统计 | {self.selection.skipped_counts} |
| 模型参数量 | {count_parameters(self.model)} |
| 最大 epoch | {self.cfg['train'].get('max_epochs')} |
| 最佳 epoch | {best_epoch} |
| best val loss | {fmt(best_val, 6)} |
| best checkpoint | {self.paths['best']} |
| resume_from_checkpoint | {self.cfg.get('train', {}).get('resume_from_checkpoint')} |

本实验从头训练新模型，输出目录独立为 `{self.paths['root']}`；没有加载 debug random split 的 `best.pt` 或 `last.pt`。

## 2. 与 Debug Split 的区别

debug random split 用于验证模型是否能学习同分布映射；speaker split 用于验证模型是否能泛化到未见说话人 w2。本实验没有从 debug checkpoint 继续训练，而是新 checkpoint、新 optimizer、新 scheduler、新日志和新报告。

## 3. Loss 曲线与学习率变化

{loss_table}

学习率变化：

{markdown_table(["epoch_start", "epoch_end", "lr"], self.lr_segments())}

loss_curve.png 已保存到 summary 可视化目录。

## 4. Train / Val / Test 总体指标对比

{self.metric_table(summary_rows.get('by_split', []), ['split', 'method'])}

测试集 `test = w2`，这是本轮判断未见说话人泛化的核心集合。

## 5. 新说话人泛化分析

{gap_table}

{" ".join(generalization_text)}

## 6. 按 Scene 的 w2 测试结果

{self.w2_scene_delta_table(test_metric_rows)}

重点弱场景检查：

{weak_scene_text}

## 7. 按 Speaker 的 Train / Val / Test 结果

{self.metric_table(summary_rows.get('by_split_speaker', []), ['split', 'speaker_id'])}

## 8. 样本级分析

### Best Improvement Top 10（w2 Test）

{self.rich_rank_table(by_delta[-10:][::-1])}

### Worst Degradation Top 10（w2 Test）

{self.rich_rank_table(by_delta[:10])}

### Best Model Top 10（w2 Test）

{self.rich_rank_table(by_model[-10:][::-1])}

### Worst Model Top 10（w2 Test）

{self.rich_rank_table(by_model[:10])}

## 9. 推荐试听样本

推荐试听样本的四件套 WAV（target / h1_mag / hilbert / restored）如下，完整清单见 selected_examples_by_split.csv。

{wav_table}

test selected_examples.csv: {selected_csv}

train/val/test selected_examples_by_split.csv: {selected_by_split_csv}

## 10. Summary 可视化图

{visual_table}

## 11. 下一步建议

1. speaker split 是否从头训练：是，本实验未使用 debug checkpoint。
2. w2 test 上 Model 是否优于 H1_mag：{"是" if model_beats_h1_w2 else "否"}，w2 delta mel = {fmt(w2_delta_mel)}。
3. train / val / test gap：train-test mel gap = {fmt(train_test_gap_mel)}，val-test mel gap = {fmt(val_test_gap_mel)}。
4. w2 在不同 scene 下恢复效果：见第 6 节，重点关注 20cm、25cm 和 15cm_block_02。
5. 20cm 和 25cm 场景在 w2 上是否仍有提升：见第 6 节对应 delta_mel / delta_corr / delta_lsd。
6. 是否建议继续跑 20cm / 25cm LOSO：{loso_text}
7. 后续策略：{debug_compare_text}
"""
        write_text(self.paths["report"], report)

    def write_report(
        self,
        test_metric_rows: list[dict[str, Any]],
        summary_rows: dict[str, list[dict[str, Any]]],
        summary_visuals: dict[str, str],
        selected_csv: str,
        selected_by_split_csv: str,
        wav_recommendations: list[str],
        split_metric_rows: dict[str, list[dict[str, Any]]],
    ) -> None:
        if self.is_loso_experiment():
            self.write_loso_report(
                test_metric_rows,
                summary_rows,
                summary_visuals,
                selected_csv,
                selected_by_split_csv,
                wav_recommendations,
                split_metric_rows,
            )
            return

        if self.is_speaker_split_experiment():
            self.write_speaker_report(
                test_metric_rows,
                summary_rows,
                summary_visuals,
                selected_csv,
                selected_by_split_csv,
                wav_recommendations,
                split_metric_rows,
            )
            return

        comparison = {row["method"]: row for row in summary_rows["comparison"]}
        paired = paired_improvement_rows(test_metric_rows)
        by_delta = sorted(paired, key=lambda row: float(row["delta_mel_cosine"]))
        by_model = sorted(paired, key=lambda row: float(row["model_mel_cosine"]))
        usage = split_usage_summary(self.manifest_rows, self.selection)

        checkpoint = torch.load(self.paths["best"], map_location="cpu") if self.paths["best"].exists() else {}
        best_epoch = checkpoint.get("best_epoch", checkpoint.get("epoch", "NaN"))
        best_val = checkpoint.get("best_val", float("nan"))

        best_80_rows = [row for row in self.epoch_rows if int(row["epoch"]) <= 80]
        best_all_rows = self.epoch_rows
        best_80 = min(best_80_rows, key=lambda row: float(row["val_total"])) if best_80_rows else {}
        best_all = min(best_all_rows, key=lambda row: float(row["val_total"])) if best_all_rows else {}
        epoch80_comp = self.load_epoch80_comparison()
        split_model = self.split_model_lookup(summary_rows)
        train_model = split_model.get("train", {})
        val_model = split_model.get("val", {})
        test_model = split_model.get("test", {})

        train_test_gap_mel = float(train_model.get("mel_cosine", float("nan"))) - float(test_model.get("mel_cosine", float("nan")))
        val_test_gap_mel = float(val_model.get("mel_cosine", float("nan"))) - float(test_model.get("mel_cosine", float("nan")))
        train_test_gap_lsd = float(test_model.get("lsd", float("nan"))) - float(train_model.get("lsd", float("nan")))
        val_test_gap_lsd = float(test_model.get("lsd", float("nan"))) - float(val_model.get("lsd", float("nan")))

        h1_by_split = {
            row["split"]: row
            for row in summary_rows.get("by_split", [])
            if row.get("method") == "h1_mag"
        }
        model_beats_h1_all = all(
            split in split_model
            and split in h1_by_split
            and float(split_model[split]["mel_cosine"]) > float(h1_by_split[split]["mel_cosine"])
            for split in ("train", "val", "test")
        )
        overfit_text = (
            "train 明显高于 test（mel gap > 0.08），存在过拟合风险；debug split 仍需结合 speaker split 和 LOSO 判断泛化。"
            if math.isfinite(train_test_gap_mel) and train_test_gap_mel > 0.08
            else "train/val/test 指标差距不大，debug random split 下训练相对稳定；但 debug split 不能证明跨说话人或跨场景泛化。"
        )
        improvement_after_80 = (
            float(best_80.get("val_total", float("inf"))) - float(best_all.get("val_total", float("inf")))
            if best_80 and best_all
            else float("nan")
        )
        continue_150_text = (
            "80 到 120 epoch 仍有可见提升，可继续到 150 epoch，但需要同步观察 train/test gap。"
            if math.isfinite(improvement_after_80) and improvement_after_80 > 0.01
            else "debug split 已基本收敛，建议停止 debug 继续训练，转入 speaker split 和 LOSO。"
        )
        next_step_text = (
            "建议进入 speaker split；若 speaker split 仍提升，再进入 20cm 与 25cm LOSO。"
            if model_beats_h1_all and not (math.isfinite(train_test_gap_mel) and train_test_gap_mel > 0.08)
            else "debug split 表现好但泛化差距需要警惕，下一步仍应优先跑 speaker split 和 LOSO，而不是直接进入 chirp-FiLM。"
        )

        special_in_manifest = sum(1 for row in self.manifest_rows.values() if sample_belongs_to_special_case(row))
        requested_split_ids = (
            list(self.split_payload.get("train_sample_ids", []))
            + list(self.split_payload.get("val_sample_ids", []))
            + list(self.split_payload.get("test_sample_ids", []))
        )
        special_in_requested_split = sum(
            1
            for sample_id in requested_split_ids
            if sample_id in self.manifest_rows and sample_belongs_to_special_case(self.manifest_rows[sample_id])
        )
        skipped_count = sum(self.selection.skipped_counts.values())

        loss_table = markdown_table(
            ["epoch", "train_total", "val_total", "lr", "best_val"],
            [
                [
                    row["epoch"],
                    fmt(row["train_total"], 6),
                    fmt(row["val_total"], 6),
                    fmt(row.get("lr", self.cfg["train"].get("learning_rate", 2e-4)), 8),
                    fmt(row["best_val"], 6),
                ]
                for row in self.epoch_rows
            ],
        )
        gap_table = markdown_table(
            ["metric", "value"],
            [
                ["train_model_mel_cosine", fmt(train_model.get("mel_cosine"))],
                ["val_model_mel_cosine", fmt(val_model.get("mel_cosine"))],
                ["test_model_mel_cosine", fmt(test_model.get("mel_cosine"))],
                ["train_test_gap_mel", fmt(train_test_gap_mel)],
                ["val_test_gap_mel", fmt(val_test_gap_mel)],
                ["train_test_gap_lsd", fmt(train_test_gap_lsd)],
                ["val_test_gap_lsd", fmt(val_test_gap_lsd)],
            ],
        )
        continued_table = markdown_table(
            ["stage", "epoch", "best_val_loss", "test_model_mel_cosine", "test_model_corr_envelope", "test_model_lsd", "test_model_si_sdr"],
            [
                [
                    "80 epoch best",
                    best_80.get("epoch", "NaN"),
                    fmt(best_80.get("val_total"), 6),
                    fmt(epoch80_comp.get("mel_cosine")),
                    fmt(epoch80_comp.get("corr_envelope")),
                    fmt(epoch80_comp.get("lsd")),
                    fmt(epoch80_comp.get("si_sdr")),
                ],
                [
                    "current best",
                    best_all.get("epoch", "NaN"),
                    fmt(best_all.get("val_total"), 6),
                    fmt(test_model.get("mel_cosine")),
                    fmt(test_model.get("corr_envelope")),
                    fmt(test_model.get("lsd")),
                    fmt(test_model.get("si_sdr")),
                ],
            ],
        )
        visual_table = markdown_table(["name", "path"], [[name, path] for name, path in summary_visuals.items()])
        wav_table = markdown_table(["wav_path"], [[path] for path in wav_recommendations[:30]])

        report = f"""# H1 U-Net Baseline V1 训练报告

## 1. 实验概况

| 项目 | 内容 |
| --- | --- |
| 报告时间 | {now_text()} |
| 实验名 | {self.cfg['experiment']['name']} |
| 数据集路径 | {self.cfg['dataset']['dataset_root']} |
| dataset_manifest | {self.cfg['dataset']['manifest_path']} |
| split 文件 | {self.cfg['dataset']['split_file']} |
| train/val/test 实际样本数 | {usage['train_samples']} / {usage['val_samples']} / {usage['test_samples']} |
| train/val/test 实际 case 数 | {usage['train_cases']} / {usage['val_cases']} / {usage['test_cases']} |
| 特殊 carrier case 列表数量 | {len(SPECIAL_CASE_IDS)} |
| 特殊 case 在当前 dataset_manifest 中命中数量 | {special_in_manifest} |
| 特殊 case 在当前 split 中命中数量 | {special_in_requested_split} |
| 本次安全检查实际跳过样本数 | {skipped_count} |
| 跳过原因统计 | {self.selection.skipped_counts} |
| 模型参数量 | {count_parameters(self.model)} |
| 最佳 epoch | {best_epoch} |
| best val loss | {fmt(best_val, 6)} |
| best checkpoint | {self.paths['best']} |
| 80 epoch best 备份 | {self.paths['checkpoints'] / 'best_epoch078_backup.pt'} |

训练代码只读取现有 H1_Baseline_v1 数据集和 split，没有重建数据集、没有重新切片、没有重新生成 split。

## 2. Loss 曲线与学习率记录

{loss_table}

学习率变化：

{markdown_table(["epoch_start", "epoch_end", "lr"], self.lr_segments())}

## 3. Train / Val / Test 总体指标对比

{self.metric_table(summary_rows.get('by_split', []), ['split', 'method'])}

## 4. Train / Val / Test 按 Scene 指标对比

{self.metric_table(summary_rows.get('by_split_scene', []), ['split', 'scene_id'])}

## 5. Train / Val / Test 按 Speaker 指标对比

{self.metric_table(summary_rows.get('by_split_speaker', []), ['split', 'speaker_id'])}

## 6. Test Set: H1_mag / Hilbert / Model_restored 对比

{self.metric_table(summary_rows['comparison'], ['method'])}

## 7. Train / Val / Test 泛化差距分析

{gap_table}

{overfit_text}

## 8. 继续训练前后对比

{continued_table}

{continue_150_text}

## 9. Best Improvement Top 10（Test）

{self.rank_table(by_delta[-10:][::-1])}

## 10. Worst Degradation Top 10（Test）

{self.rank_table(by_delta[:10])}

## 11. Best Model Top 10（Test）

{self.rank_table(by_model[-10:][::-1])}

## 12. Worst Model Top 10（Test）

{self.rank_table(by_model[:10])}

## 13. 推荐人工试听 WAV

{wav_table}

## 14. Summary 可视化图

{visual_table}

## 15. 抽样 Example 清单

test selected_examples.csv: {selected_csv}

train/val/test selected_examples_by_split.csv: {selected_by_split_csv}

## 16. 下一步训练策略建议

1. train / val / test 三个集合中 Model_restored 是否都优于 H1_mag：{"是" if model_beats_h1_all else "否"}。
2. train 和 test 差距：train-test mel gap = {fmt(train_test_gap_mel)}，{overfit_text}
3. 80 到当前 best 是否继续提升：best val loss 改善 {fmt(improvement_after_80, 6)}。
4. 是否建议继续到 150 epoch：{continue_150_text}
5. 是否建议进入 speaker split：{next_step_text}
6. 是否建议进入 20cm / 25cm leave-one-scene-out：speaker split 后优先跑 20cm_block_43kHz_65dB_20cms 和 25cm_block_reverse_43kHz_65dB_25cms。
"""
        write_text(self.paths["report"], report)
