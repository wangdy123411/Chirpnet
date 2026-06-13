from __future__ import annotations

import csv
import json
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
import yaml

from src.data.h1_dataset import (
    H1SegmentDataset,
    read_dataset_manifest,
    select_split_samples,
    split_usage_summary,
)
from src.data.split_loader import load_split
from src.evaluation.asr_consistency import run_asr_consistency
from src.evaluation.baseline_compare import METRIC_FIELDS, aggregate_by_keys, finite_mean, write_csv
from src.evaluation.evaluator import hilbert_for_sample, load_voice_manifest_by_case, slice_or_pad
from src.losses.restoration_loss import RestorationV2Loss
from src.metrics.audio_metrics import metric_bundle
from src.models.h1_restorenet_v2 import H1RestoreNetV2
from src.models.h1_unet import H1UNetBaseline, restore_from_residual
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
)
from src.utils.report_writer import markdown_table, now_text, write_text
from src.utils.seed import set_global_seed
from src.visualization.plot_spectrogram import add_mel_panel
from src.visualization.plot_waveform import add_waveform_panel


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
    "train_spectral_convergence",
    "val_spectral_convergence",
    "train_si_sdr_loss",
    "val_si_sdr_loss",
    "residual_scale_alpha",
    "lr",
    "best_val",
]

BASE_METHODS = ["H1_mag", "Hilbert", "Old_H1_UNet_Baseline"]
ORIGINAL_V2_METHOD = "H1_RestoreNet_v2"
STABLE_METHOD = "H1_RestoreNet_v2_stable"


def fmt(value: Any, digits: int = 4) -> str:
    try:
        number = float(value)
    except Exception:
        return "NaN"
    if not math.isfinite(number):
        return "NaN"
    return f"{number:.{digits}f}"


class H1RestoreNetV2Trainer:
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
        save_visuals: bool = True,
        overwrite_output: bool | None = None,
        run_asr_eval: bool = False,
        eval_only: bool = False,
        checkpoint: str | None = None,
        max_batches: int | None = None,
        eval_splits: list[str] | None = None,
        max_eval_samples: int | None = None,
    ) -> None:
        self.cfg = cfg
        if split_override:
            self.cfg.setdefault("dataset", {})["split_file"] = split_override
        if batch_size_override:
            self.cfg.setdefault("data_loader", {})["batch_size"] = batch_size_override
        if epochs_override:
            self.cfg.setdefault("train", {})["max_epochs"] = epochs_override
        if lr_override:
            self.cfg.setdefault("train", {})["learning_rate"] = lr_override
        if device_override:
            self.cfg.setdefault("train", {})["device"] = device_override
        if seed_override is not None:
            self.cfg.setdefault("train", {})["seed"] = seed_override
        model_name = str(self.cfg.get("model", {}).get("name", ORIGINAL_V2_METHOD))
        self.is_stable = model_name == "H1RestoreNetV2Stable"
        self.current_method = STABLE_METHOD if self.is_stable else ORIGINAL_V2_METHOD
        self.current_prefix = "stable" if self.is_stable else "v2"
        self.model_display_name = self.current_method
        self.methods = [*BASE_METHODS, ORIGINAL_V2_METHOD]
        if self.current_method not in self.methods:
            self.methods.append(self.current_method)
        self.save_visuals = save_visuals
        self.run_asr_eval = run_asr_eval
        self.eval_only = eval_only
        self.checkpoint = checkpoint
        self.max_batches = max_batches
        self.eval_splits = eval_splits or list(self.cfg.get("eval", {}).get("eval_splits", ["train", "val", "test"]))
        self.max_eval_samples = max_eval_samples
        self.overwrite_output = (
            bool(self.cfg.get("experiment", {}).get("overwrite_output", False))
            if overwrite_output is None
            else overwrite_output
        )

        set_global_seed(int(self.cfg.get("train", {}).get("seed", 2026)))
        self.paths = experiment_paths(self.cfg)
        self._add_paths()
        if self.overwrite_output and not self.eval_only:
            overwrite_experiment_dir(self.cfg)
        ensure_experiment_dirs(self.paths)
        self.paths["prediction_methods"].mkdir(parents=True, exist_ok=True)
        self.write_config_used()

        self.device = choose_device(str(self.cfg.get("train", {}).get("device", "cuda")))
        self.manifest_rows = read_dataset_manifest(self.cfg["dataset"]["manifest_path"])
        self.split_payload = load_split(self.cfg["dataset"]["split_file"])
        self.selection = select_split_samples(
            self.manifest_rows,
            self.split_payload,
            bool(self.cfg.get("dataset", {}).get("auto_exclude_special_cases", True)),
        )
        self.model = build_model(self.cfg).to(self.device)
        self.old_model = self.build_old_unet().to(self.device)
        self.original_v2_model = self.build_original_v2_model().to(self.device) if self.is_stable else None
        self.criterion = RestorationV2Loss(self.cfg).to(self.device)
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=float(self.cfg.get("train", {}).get("learning_rate", 2e-4)),
            weight_decay=float(self.cfg.get("train", {}).get("weight_decay", 1e-5)),
        )
        self.scheduler = self.build_scheduler()
        self.epoch_rows: list[dict[str, Any]] = []
        self.voice_rows = load_voice_manifest_by_case(self.cfg)

    def _add_paths(self) -> None:
        root = self.paths["root"]
        self.paths["prediction_methods"] = root / "predictions" / "wav"
        self.paths["v2_vs_old_unet"] = root / "metrics" / ("stable_vs_old_unet.csv" if self.is_stable else "v2_vs_old_unet.csv")
        self.paths["stable_vs_v2_original"] = root / "metrics" / "stable_vs_v2_original.csv"
        self.paths["stable_vs_all_methods"] = root / "metrics" / "stable_vs_all_methods.csv"
        self.paths["loss_components_epoch"] = root / "logs" / "loss_components_epoch.csv"
        self.paths["residual_scale_log"] = root / "logs" / "residual_scale_log.csv"
        self.paths["asr_reference"] = root / "metrics" / "asr_reference_text_test.csv"
        self.paths["asr_wer_cer"] = root / "metrics" / "asr_wer_cer_test.csv"
        self.paths["asr_summary"] = root / "metrics" / "asr_summary.csv"
        self.paths["debug_shapes"] = root / "logs" / "debug_shapes.txt"
        self.paths["split_check"] = root / "logs" / "split_check.json"
        self.paths["asr_report"] = root / "reports" / "asr_eval_report_zh.md"
        self.paths["reference_report"] = root / "reports" / "mic_ref_asr_reference_texts_zh.md"

    def write_config_used(self) -> None:
        copy_config_used(self.cfg, self.paths["config_used"])
        with self.paths["config_used"].open("w", encoding="utf-8") as handle:
            yaml.safe_dump(self.cfg, handle, allow_unicode=True, sort_keys=False)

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

    def current_residual_scale(self) -> float:
        if hasattr(self.model, "get_residual_scale"):
            with torch.no_grad():
                scale = self.model.get_residual_scale()
            return float(scale.detach().cpu())
        return float("nan")

    def infer_old_checkpoint(self) -> Path:
        baseline_cfg = self.cfg.get("baseline", {})
        explicit = baseline_cfg.get("old_unet_checkpoint")
        if explicit:
            return Path(str(explicit))
        test_scene = str(self.split_payload.get("test_scene_id", ""))
        output_root = output_root_from_dataset(self.cfg)
        if test_scene == "20cm_block_43kHz_65dB_20cms":
            return output_root / "Experiments" / "H1_UNet_Baseline_loso_20cm" / "checkpoints" / "best.pt"
        if test_scene == "25cm_block_reverse_43kHz_65dB_25cms":
            return output_root / "Experiments" / "H1_UNet_Baseline_loso_25cm" / "checkpoints" / "best.pt"
        return output_root / "Experiments" / "H1_UNet_Baseline" / "checkpoints" / "best.pt"

    def infer_original_v2_checkpoint(self) -> Path:
        baseline_cfg = self.cfg.get("baseline", {})
        explicit = baseline_cfg.get("original_v2_checkpoint")
        if explicit:
            return Path(str(explicit))
        test_scene = str(self.split_payload.get("test_scene_id", ""))
        output_root = output_root_from_dataset(self.cfg)
        if test_scene == "20cm_block_43kHz_65dB_20cms":
            return output_root / "Experiments" / "H1_RestoreNet_v2_loso_20cm" / "checkpoints" / "best.pt"
        if test_scene == "25cm_block_reverse_43kHz_65dB_25cms":
            return output_root / "Experiments" / "H1_RestoreNet_v2_loso_25cm" / "checkpoints" / "best.pt"
        return output_root / "Experiments" / "H1_RestoreNet_v2_loso" / "checkpoints" / "best.pt"

    def build_old_unet(self) -> H1UNetBaseline:
        old = H1UNetBaseline(
            input_channels=int(self.cfg["dataset"].get("input_channels", 3)),
            base_channels=int(self.cfg.get("baseline", {}).get("old_unet_base_channels", 32)),
            bottleneck_channels=int(self.cfg.get("baseline", {}).get("old_unet_bottleneck_channels", 256)),
        )
        checkpoint = self.infer_old_checkpoint()
        if checkpoint.exists():
            load_checkpoint(checkpoint, old, None, self.device)
            old.eval()
        else:
            print(f"Old H1 U-Net checkpoint not found: {checkpoint}")
        return old

    def build_original_v2_model(self) -> H1RestoreNetV2:
        model_cfg = self.cfg.get("model", {})
        original = H1RestoreNetV2(
            input_channels=int(model_cfg.get("input_channels", self.cfg["dataset"].get("input_channels", 3))),
            output_channels=int(model_cfg.get("output_channels", self.cfg["dataset"].get("target_channels", 1))),
            base_channels=int(model_cfg.get("base_channels", 32)),
            encoder_channels=list(model_cfg.get("encoder_channels", [32, 64, 128])),
            bottleneck_channels=int(model_cfg.get("bottleneck_channels", 256)),
            tcn_dilations=list(model_cfg.get("tcn_dilations", [1, 2, 4, 8, 16, 32])),
            kernel_size=int(model_cfg.get("kernel_size", 7)),
            tcn_kernel_size=int(model_cfg.get("tcn_kernel_size", 5)),
            group_norm_groups=int(model_cfg.get("group_norm_groups", 8)),
            dropout=float(model_cfg.get("dropout", 0.05)),
            residual_scale=1.0,
            learnable_residual_scale=False,
            conservative_residual=False,
            residual_scale_mode="fixed",
            upsample_mode=str(model_cfg.get("upsample_mode", "linear")),
        )
        checkpoint = self.infer_original_v2_checkpoint()
        if checkpoint.exists():
            load_checkpoint(checkpoint, original, None, self.device)
            original.eval()
        else:
            print(f"Original H1_RestoreNet_v2 checkpoint not found: {checkpoint}")
        return original

    def make_loader(self, split_name: str, shuffle: bool) -> DataLoader:
        return DataLoader(
            H1SegmentDataset(self.manifest_rows, self.selection.sample_ids[split_name]),
            batch_size=int(self.cfg.get("data_loader", {}).get("batch_size", 4)),
            shuffle=shuffle,
            num_workers=int(self.cfg.get("data_loader", {}).get("num_workers", 0)),
            pin_memory=bool(self.cfg.get("data_loader", {}).get("pin_memory", True)) and self.device.type == "cuda",
        )

    def write_split_check(self) -> None:
        train_scenes = sorted({self.manifest_rows[sid].get("scene_id", "") for sid in self.selection.sample_ids["train"]})
        val_scenes = sorted({self.manifest_rows[sid].get("scene_id", "") for sid in self.selection.sample_ids["val"]})
        test_scenes = sorted({self.manifest_rows[sid].get("scene_id", "") for sid in self.selection.sample_ids["test"]})
        payload = {
            "split_file": self.cfg["dataset"]["split_file"],
            "test_scene_id": self.split_payload.get("test_scene_id"),
            "val_scene_id": self.split_payload.get("val_scene_id"),
            "train_scenes_actual": train_scenes,
            "val_scenes_actual": val_scenes,
            "test_scenes_actual": test_scenes,
            "train_sample_count": len(self.selection.sample_ids["train"]),
            "val_sample_count": len(self.selection.sample_ids["val"]),
            "test_sample_count": len(self.selection.sample_ids["test"]),
            "skipped_counts": self.selection.skipped_counts,
            "skipped_sample_ids": self.selection.skipped_sample_ids,
            "test_scene_in_train": bool(set(test_scenes) & set(train_scenes)),
            "case_leakage": self.case_leakage(),
            "ch2_used_as_input": False,
            "input_channels": "H1_I/H1_Q/H1_mag",
            "target": "CH2 mic_ref",
            "passed": not bool(set(test_scenes) & set(train_scenes)) and not any(self.case_leakage().values()),
        }
        self.paths["split_check"].write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def case_leakage(self) -> dict[str, list[str]]:
        cases = {
            split: {self.manifest_rows[sid].get("case_id", sid) for sid in sample_ids}
            for split, sample_ids in self.selection.sample_ids.items()
        }
        return {
            "train_val": sorted(cases["train"] & cases["val"]),
            "train_test": sorted(cases["train"] & cases["test"]),
            "val_test": sorted(cases["val"] & cases["test"]),
        }

    def write_debug_shapes(self) -> None:
        loader = self.make_loader("train", shuffle=False)
        batch = next(iter(loader))
        x = batch["input"].to(self.device)
        target = batch["target"].to(self.device)
        self.model.eval()
        with torch.no_grad():
            restored, debug = self.model(x, return_debug=True)
        lines = [
            f"audio_input shape = {tuple(x.shape)}",
            f"target shape = {tuple(target.shape)}",
            f"restored shape = {tuple(restored.shape)}",
            "sample_rate = 16000",
            "window_samples = 64000",
            "CH2 is target only; not used as input.",
        ]
        for key, value in debug.items():
            lines.append(f"{key}: {value}")
        lines.append(f"restored_length_matches_target = {restored.shape[-1] == target.shape[-1]}")
        self.paths["debug_shapes"].write_text("\n".join(lines) + "\n", encoding="utf-8")

    def run_loss_epoch(self, loader: DataLoader, training: bool) -> dict[str, float]:
        self.model.train(training)
        totals = {key: 0.0 for key in ("total", "l1", "mrstft", "mel", "spectral_convergence", "si_sdr")}
        count = 0
        grad_clip = float(self.cfg.get("train", {}).get("grad_clip_norm", 5.0))
        for batch_idx, batch in enumerate(loader, start=1):
            x = batch["input"].to(self.device, non_blocking=True)
            target = batch["target"].to(self.device, non_blocking=True)
            with torch.set_grad_enabled(training):
                restored = self.model(x)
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
            if self.max_batches is not None and batch_idx >= self.max_batches:
                break
        return {key: value / max(count, 1) for key, value in totals.items()}

    def append_train_log(self, row: dict[str, Any]) -> None:
        for path in (self.paths["train_log"], self.paths["metrics_epoch"]):
            exists = path.exists()
            with path.open("a", encoding="utf-8-sig", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=TRAIN_LOG_FIELDS, extrasaction="ignore")
                if not exists:
                    writer.writeheader()
                writer.writerow(row)
        loss_fields = [
            "epoch",
            "train_total",
            "val_total",
            "train_l1",
            "val_l1",
            "train_mrstft",
            "val_mrstft",
            "train_mel",
            "val_mel",
            "train_spectral_convergence",
            "val_spectral_convergence",
            "train_si_sdr_loss",
            "val_si_sdr_loss",
        ]
        exists = self.paths["loss_components_epoch"].exists()
        with self.paths["loss_components_epoch"].open("a", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=loss_fields, extrasaction="ignore")
            if not exists:
                writer.writeheader()
            writer.writerow(row)
        residual_fields = ["epoch", "residual_scale_alpha", "lr", "best_val"]
        exists = self.paths["residual_scale_log"].exists()
        with self.paths["residual_scale_log"].open("a", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=residual_fields, extrasaction="ignore")
            if not exists:
                writer.writeheader()
            writer.writerow(row)

    def train(self) -> None:
        self.write_split_check()
        self.write_debug_shapes()
        train_loader = self.make_loader("train", shuffle=True)
        val_loader = self.make_loader("val", shuffle=False)
        stopper = EarlyStopping(int(self.cfg.get("train", {}).get("early_stopping_patience", 25)))
        max_epochs = int(self.cfg.get("train", {}).get("max_epochs", 180))
        for epoch in range(1, max_epochs + 1):
            train_loss = self.run_loss_epoch(train_loader, training=True)
            with torch.no_grad():
                val_loss = self.run_loss_epoch(val_loader, training=False)
            improved = stopper.update(val_loss["total"], epoch)
            if self.scheduler is not None:
                self.scheduler.step(val_loss["total"])
            residual_scale_alpha = self.current_residual_scale()
            extra = {
                "config": self.cfg,
                "scheduler_state": self.scheduler.state_dict() if self.scheduler else None,
                "residual_scale_alpha": residual_scale_alpha,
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
                "train_spectral_convergence": train_loss["spectral_convergence"],
                "val_spectral_convergence": val_loss["spectral_convergence"],
                "train_si_sdr_loss": train_loss["si_sdr"],
                "val_si_sdr_loss": val_loss["si_sdr"],
                "residual_scale_alpha": residual_scale_alpha,
                "lr": self.current_lr(),
                "best_val": stopper.best,
            }
            self.epoch_rows.append(row)
            self.append_train_log(row)
            print(
                f"epoch={epoch} train_total={train_loss['total']:.6f} "
                f"val_total={val_loss['total']:.6f} alpha={residual_scale_alpha:.4f} "
                f"lr={self.current_lr():.8f} best={stopper.best:.6f}"
            )
            if stopper.should_stop:
                print(f"Early stopping at epoch {epoch}; best epoch {stopper.best_epoch}.")
                break

    def load_epoch_rows(self) -> None:
        if self.epoch_rows or not self.paths["train_log"].exists():
            return
        with self.paths["train_log"].open("r", encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                parsed: dict[str, Any] = {"epoch": int(row["epoch"])}
                for key in TRAIN_LOG_FIELDS:
                    if key == "epoch":
                        continue
                    parsed[key] = float(row[key]) if row.get(key) not in {None, ""} else float("nan")
                self.epoch_rows.append(parsed)

    def load_best_or_checkpoint(self) -> None:
        checkpoint = Path(self.checkpoint) if self.checkpoint else self.paths["best"]
        if not checkpoint.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
        load_checkpoint(checkpoint, self.model, None, self.device)

    @torch.no_grad()
    def predict_v2(self, x: np.ndarray) -> np.ndarray:
        self.model.eval()
        tensor = torch.from_numpy(x[None].astype(np.float32)).to(self.device)
        restored = self.model(tensor)
        return restored.squeeze().detach().cpu().numpy().astype(np.float32)

    @torch.no_grad()
    def predict_original_v2(self, x: np.ndarray) -> np.ndarray:
        if self.original_v2_model is None:
            return self.predict_v2(x)
        self.original_v2_model.eval()
        tensor = torch.from_numpy(x[None].astype(np.float32)).to(self.device)
        restored = self.original_v2_model(tensor)
        return restored.squeeze().detach().cpu().numpy().astype(np.float32)

    @torch.no_grad()
    def predict_old(self, x: np.ndarray) -> np.ndarray:
        self.old_model.eval()
        tensor = torch.from_numpy(x[None].astype(np.float32)).to(self.device)
        restored = restore_from_residual(tensor, self.old_model(tensor))
        return restored.squeeze().detach().cpu().numpy().astype(np.float32)

    def sample_arrays(self, row: dict[str, str]) -> dict[str, np.ndarray]:
        x = np.load(row["input_path"]).astype(np.float32)
        target = np.load(row["target_path"]).astype(np.float32)
        target_1d = target[0] if target.ndim == 2 else target
        h1_mag = x[2]
        hilbert = hilbert_for_sample(self.cfg, row, self.voice_rows, len(target_1d))
        old = self.predict_old(x)
        current = self.predict_v2(x)
        length = len(target_1d)
        arrays = {
            "target_mic_ref": slice_or_pad(target_1d, 0, length),
            "H1_mag": slice_or_pad(h1_mag, 0, length),
            "Hilbert": slice_or_pad(hilbert, 0, length),
            "Old_H1_UNet_Baseline": slice_or_pad(old, 0, length),
            self.current_method: slice_or_pad(current, 0, length),
        }
        if self.is_stable:
            arrays[ORIGINAL_V2_METHOD] = slice_or_pad(self.predict_original_v2(x), 0, length)
        return arrays

    def save_prediction_wavs(self, sample_id: str, arrays: dict[str, np.ndarray]) -> dict[str, str]:
        sample_rate = int(self.cfg["dataset"].get("sample_rate", 16000))
        out = {}
        for method, audio in arrays.items():
            path = self.paths["prediction_methods"] / method / f"{sample_id}_{method}.wav"
            save_wav(path, audio, sample_rate)
            out[method] = str(path)
        return out

    def collect_metrics_for_split(self, split: str, sample_ids: list[str]) -> list[dict[str, Any]]:
        sample_rate = int(self.cfg["dataset"].get("sample_rate", 16000))
        save_test_predictions = split == "test" and bool(self.cfg.get("eval", {}).get("save_predictions", True))
        if self.max_eval_samples is not None:
            sample_ids = sample_ids[: self.max_eval_samples]
        rows: list[dict[str, Any]] = []
        for sample_id in sample_ids:
            manifest_row = self.manifest_rows[sample_id]
            arrays = self.sample_arrays(manifest_row)
            wav_paths = self.save_prediction_wavs(sample_id, arrays) if save_test_predictions else {}
            for method in self.methods:
                metrics = metric_bundle(arrays[method], arrays["target_mic_ref"], sample_rate)
                metric_row = {
                    "sample_id": sample_id,
                    "case_id": manifest_row.get("case_id", ""),
                    "scene_id": manifest_row.get("scene_id", ""),
                    "speaker_id": manifest_row.get("speaker_id", ""),
                    "method": method,
                    "wav_path": wav_paths.get(method, ""),
                    **metrics,
                }
                rows.append(metric_row)
        return rows

    def evaluate_and_report(self) -> None:
        self.load_best_or_checkpoint()
        self.load_epoch_rows()
        self.write_split_check()
        self.write_debug_shapes()
        split_metric_rows = {
            split: self.collect_metrics_for_split(split, self.selection.sample_ids[split])
            for split in self.eval_splits
            if self.selection.sample_ids.get(split)
        }
        summaries = self.write_metric_outputs(split_metric_rows)
        test_rows = split_metric_rows.get("test", [])
        self.write_v2_vs_old(test_rows)
        self.write_stable_vs_original(test_rows)
        self.write_all_methods_sample_metrics(test_rows)
        if self.save_visuals and bool(self.cfg.get("visualization", {}).get("enabled", True)):
            self.make_visuals(split_metric_rows)
            self.make_example_outputs(test_rows)

        if self.run_asr_eval and self.selection.sample_ids.get("test"):
            test_sample_rows = [self.manifest_rows[sid] | {"sample_id": sid} for sid in self.selection.sample_ids["test"]]
            run_asr_consistency(self.paths["root"], test_sample_rows, self.cfg)
        self.write_report(split_metric_rows, summaries)

    def write_metric_outputs(self, split_metric_rows: dict[str, list[dict[str, Any]]]) -> dict[str, list[dict[str, Any]]]:
        metric_fields = ["sample_id", "case_id", "scene_id", "speaker_id", "method", "wav_path", *METRIC_FIELDS]
        all_rows = []
        for split, rows in split_metric_rows.items():
            path = self.paths.get(f"{split}_metrics")
            if path is not None:
                write_csv(path, rows, metric_fields)
            for row in rows:
                enriched = dict(row)
                enriched["split"] = split
                all_rows.append(enriched)

        by_split = aggregate_by_keys(all_rows, ["split", "method"])
        by_split_scene = aggregate_by_keys(all_rows, ["split", "scene_id", "method"])
        by_split_speaker = aggregate_by_keys(all_rows, ["split", "speaker_id", "method"])
        write_csv(self.paths["metrics_by_split"], by_split, ["split", "method", "count", *METRIC_FIELDS])
        write_csv(self.paths["metrics_by_split_scene"], by_split_scene, ["split", "scene_id", "method", "count", *METRIC_FIELDS])
        write_csv(self.paths["metrics_by_split_speaker"], by_split_speaker, ["split", "speaker_id", "method", "count", *METRIC_FIELDS])
        comparison = aggregate_by_keys(split_metric_rows.get("test", []), ["method"])
        write_csv(self.paths["baseline_comparison"], comparison, ["method", "count", *METRIC_FIELDS])
        return {"by_split": by_split, "by_split_scene": by_split_scene, "by_split_speaker": by_split_speaker, "comparison": comparison}

    def write_v2_vs_old(self, test_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        by_method: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
        for row in test_rows:
            by_method[row["method"]][row["sample_id"]] = row
        out = []
        current_rows = by_method.get(self.current_method, {})
        old_rows = by_method.get("Old_H1_UNet_Baseline", {})
        for sample_id in sorted(set(current_rows) & set(old_rows)):
            current = current_rows[sample_id]
            old = old_rows[sample_id]
            h1 = by_method.get("H1_mag", {}).get(sample_id, {})
            row = {
                "sample_id": sample_id,
                "case_id": current.get("case_id", ""),
                "scene_id": current.get("scene_id", ""),
                "speaker_id": current.get("speaker_id", ""),
            }
            for metric in METRIC_FIELDS:
                row[f"h1_{metric}"] = h1.get(metric, float("nan"))
                row[f"old_unet_{metric}"] = old.get(metric, float("nan"))
                row[f"{self.current_prefix}_{metric}"] = current.get(metric, float("nan"))
                row[f"{self.current_prefix}_minus_old_{metric}"] = float(current.get(metric, float("nan"))) - float(old.get(metric, float("nan")))
                row[f"v2_{metric}"] = current.get(metric, float("nan"))
                row[f"v2_minus_old_{metric}"] = float(current.get(metric, float("nan"))) - float(old.get(metric, float("nan")))
            out.append(row)
        fields = ["sample_id", "case_id", "scene_id", "speaker_id"]
        for metric in METRIC_FIELDS:
            fields.extend([f"h1_{metric}", f"old_unet_{metric}", f"{self.current_prefix}_{metric}", f"{self.current_prefix}_minus_old_{metric}"])
        write_csv(self.paths["v2_vs_old_unet"], out, fields)
        return out

    def write_stable_vs_original(self, test_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not self.is_stable:
            return []
        by_method: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
        for row in test_rows:
            by_method[row["method"]][row["sample_id"]] = row
        stable_rows = by_method.get(STABLE_METHOD, {})
        original_rows = by_method.get(ORIGINAL_V2_METHOD, {})
        out = []
        for sample_id in sorted(set(stable_rows) & set(original_rows)):
            stable = stable_rows[sample_id]
            original = original_rows[sample_id]
            row = {
                "sample_id": sample_id,
                "case_id": stable.get("case_id", ""),
                "scene_id": stable.get("scene_id", ""),
                "speaker_id": stable.get("speaker_id", ""),
            }
            for metric in METRIC_FIELDS:
                row[f"v2_original_{metric}"] = original.get(metric, float("nan"))
                row[f"v2_stable_{metric}"] = stable.get(metric, float("nan"))
                row[f"stable_minus_original_{metric}"] = float(stable.get(metric, float("nan"))) - float(original.get(metric, float("nan")))
            out.append(row)
        fields = ["sample_id", "case_id", "scene_id", "speaker_id"]
        for metric in METRIC_FIELDS:
            fields.extend([f"v2_original_{metric}", f"v2_stable_{metric}", f"stable_minus_original_{metric}"])
        write_csv(self.paths["stable_vs_v2_original"], out, fields)
        return out

    def write_all_methods_sample_metrics(self, test_rows: list[dict[str, Any]]) -> None:
        if not self.is_stable:
            return
        by_sample: dict[str, dict[str, Any]] = {}
        for row in test_rows:
            sample_id = row["sample_id"]
            record = by_sample.setdefault(
                sample_id,
                {
                    "sample_id": sample_id,
                    "case_id": row.get("case_id", ""),
                    "scene_id": row.get("scene_id", ""),
                    "speaker_id": row.get("speaker_id", ""),
                },
            )
            for metric in METRIC_FIELDS:
                record[f"{row['method']}_{metric}"] = row.get(metric, float("nan"))
        fields = ["sample_id", "case_id", "scene_id", "speaker_id"]
        for method in self.methods:
            for metric in METRIC_FIELDS:
                fields.append(f"{method}_{metric}")
        write_csv(self.paths["stable_vs_all_methods"], list(by_sample.values()), fields)

    def make_visuals(self, split_metric_rows: dict[str, list[dict[str, Any]]]) -> None:
        summary = self.paths["visual_summary"]
        summary.mkdir(parents=True, exist_ok=True)
        self.plot_loss_curve(summary / "loss_curve.png")
        self.plot_loss_curve(summary / "loss_curve_total.png")
        self.plot_loss_components_curve(summary / "loss_components_curve.png")
        self.plot_residual_scale_curve(summary / "residual_scale_alpha_curve.png")
        self.plot_metric_by_split(split_metric_rows, summary / "metric_by_split.png")
        self.plot_test_scene_metric(split_metric_rows.get("test", []), summary / "test_scene_metric_comparison.png")
        self.plot_v2_vs_old_metrics(split_metric_rows.get("test", []), summary / "v2_vs_old_unet_metrics.png")
        if self.is_stable:
            self.plot_v2_vs_old_metrics(split_metric_rows.get("test", []), summary / "stable_vs_old_unet_metrics.png")
            self.plot_stable_vs_original_metrics(split_metric_rows.get("test", []), summary / "stable_vs_v2_original_metrics.png")
        self.plot_v2_improvement_by_speaker(split_metric_rows.get("test", []), summary / "v2_improvement_by_speaker.png")
        if self.is_stable:
            self.plot_v2_improvement_by_speaker(split_metric_rows.get("test", []), summary / "stable_improvement_by_speaker.png")
        self.plot_v2_scatter(split_metric_rows.get("test", []), summary / "v2_minus_old_scatter.png")
        if self.is_stable:
            self.plot_v2_scatter(split_metric_rows.get("test", []), summary / "stable_minus_old_scatter.png")
        self.plot_generalization_gap(split_metric_rows, summary / "loso_generalization_gap.png")

    def plot_loss_curve(self, path: Path) -> None:
        if not self.epoch_rows:
            return
        fig, ax = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
        ax.plot([r["epoch"] for r in self.epoch_rows], [r["train_total"] for r in self.epoch_rows], label="train")
        ax.plot([r["epoch"] for r in self.epoch_rows], [r["val_total"] for r in self.epoch_rows], label="val")
        ax.set_title("H1_RestoreNet_v2 loss")
        ax.set_xlabel("epoch")
        ax.set_ylabel("loss")
        ax.legend()
        fig.savefig(path, dpi=150)
        plt.close(fig)

    def plot_loss_components_curve(self, path: Path) -> None:
        if not self.epoch_rows:
            return
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
        epochs = [r["epoch"] for r in self.epoch_rows]
        for key in ["l1", "mrstft", "mel", "spectral_convergence", "si_sdr_loss"]:
            train_key = f"train_{key}"
            val_key = f"val_{key}"
            if train_key in self.epoch_rows[0]:
                axes[0].plot(epochs, [r[train_key] for r in self.epoch_rows], label=train_key)
            if val_key in self.epoch_rows[0]:
                axes[1].plot(epochs, [r[val_key] for r in self.epoch_rows], label=val_key)
        axes[0].set_title("train loss components")
        axes[1].set_title("val loss components")
        for ax in axes:
            ax.set_xlabel("epoch")
            ax.legend(fontsize=8)
        fig.savefig(path, dpi=150)
        plt.close(fig)

    def plot_residual_scale_curve(self, path: Path) -> None:
        if not self.epoch_rows or "residual_scale_alpha" not in self.epoch_rows[0]:
            return
        fig, ax = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
        ax.plot([r["epoch"] for r in self.epoch_rows], [r["residual_scale_alpha"] for r in self.epoch_rows])
        ax.set_title("Residual scale alpha")
        ax.set_xlabel("epoch")
        ax.set_ylabel("alpha")
        fig.savefig(path, dpi=150)
        plt.close(fig)

    def plot_metric_by_split(self, split_metric_rows: dict[str, list[dict[str, Any]]], path: Path) -> None:
        splits = [split for split in ("train", "val", "test") if split in split_metric_rows]
        x = np.arange(len(splits))
        width = 0.2
        fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
        offset = (len(self.methods) - 1) / 2.0
        for idx, method in enumerate(self.methods):
            values = [finite_mean([r for r in split_metric_rows[split] if r["method"] == method], "mel_cosine") for split in splits]
            ax.bar(x + (idx - offset) * width, values, width, label=method)
        ax.set_xticks(x)
        ax.set_xticklabels(splits)
        ax.set_ylabel("mel_cosine")
        ax.set_title("Mel cosine by split")
        ax.legend(fontsize=8)
        fig.savefig(path, dpi=150)
        plt.close(fig)

    def plot_test_scene_metric(self, rows: list[dict[str, Any]], path: Path) -> None:
        metrics = ["mel_cosine", "corr_envelope", "lsd", "si_sdr"]
        fig, axes = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)
        for ax, metric in zip(axes.reshape(-1), metrics):
            values = [finite_mean([r for r in rows if r["method"] == method], metric) for method in self.methods]
            ax.bar(self.methods, values)
            ax.set_title(metric)
            ax.tick_params(axis="x", rotation=20)
        fig.savefig(path, dpi=150)
        plt.close(fig)

    def plot_v2_vs_old_metrics(self, rows: list[dict[str, Any]], path: Path) -> None:
        old = [r for r in rows if r["method"] == "Old_H1_UNet_Baseline"]
        v2 = [r for r in rows if r["method"] == self.current_method]
        metrics = ["mel_cosine", "corr_envelope", "lsd", "si_sdr", "waveform_l1"]
        fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
        x = np.arange(len(metrics))
        ax.bar(x - 0.18, [finite_mean(old, metric) for metric in metrics], 0.36, label="Old_H1_UNet_Baseline")
        ax.bar(x + 0.18, [finite_mean(v2, metric) for metric in metrics], 0.36, label=self.current_method)
        ax.set_xticks(x)
        ax.set_xticklabels(metrics, rotation=20)
        ax.set_title("V2 vs old U-Net test metrics")
        ax.legend()
        fig.savefig(path, dpi=150)
        plt.close(fig)

    def plot_stable_vs_original_metrics(self, rows: list[dict[str, Any]], path: Path) -> None:
        if not self.is_stable:
            return
        original = [r for r in rows if r["method"] == ORIGINAL_V2_METHOD]
        stable = [r for r in rows if r["method"] == STABLE_METHOD]
        metrics = ["mel_cosine", "corr_envelope", "lsd", "si_sdr", "waveform_l1"]
        fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
        x = np.arange(len(metrics))
        ax.bar(x - 0.18, [finite_mean(original, metric) for metric in metrics], 0.36, label=ORIGINAL_V2_METHOD)
        ax.bar(x + 0.18, [finite_mean(stable, metric) for metric in metrics], 0.36, label=STABLE_METHOD)
        ax.set_xticks(x)
        ax.set_xticklabels(metrics, rotation=20)
        ax.set_title("Stable vs original V2 test metrics")
        ax.legend()
        fig.savefig(path, dpi=150)
        plt.close(fig)

    def plot_v2_improvement_by_speaker(self, rows: list[dict[str, Any]], path: Path) -> None:
        paired = self.write_v2_vs_old(rows)
        speakers = sorted({row["speaker_id"] for row in paired})
        fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
        values = [finite_mean([row for row in paired if row["speaker_id"] == speaker], "v2_minus_old_mel_cosine") for speaker in speakers]
        ax.bar(speakers, values)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_title(f"{self.current_method} - old U-Net mel by speaker")
        fig.savefig(path, dpi=150)
        plt.close(fig)

    def plot_v2_scatter(self, rows: list[dict[str, Any]], path: Path) -> None:
        paired = self.write_v2_vs_old(rows)
        fig, ax = plt.subplots(figsize=(6, 6), constrained_layout=True)
        ax.scatter([row["old_unet_mel_cosine"] for row in paired], [row["v2_mel_cosine"] for row in paired], s=20)
        ax.set_xlabel("Old U-Net mel_cosine")
        ax.set_ylabel(f"{self.current_method} mel_cosine")
        ax.set_title("Sample mel scatter")
        ax.plot([0, 1], [0, 1], color="black", linewidth=0.8)
        fig.savefig(path, dpi=150)
        plt.close(fig)

    def plot_generalization_gap(self, split_metric_rows: dict[str, list[dict[str, Any]]], path: Path) -> None:
        splits = [split for split in ("train", "val", "test") if split in split_metric_rows]
        mel = [finite_mean([r for r in split_metric_rows[split] if r["method"] == self.current_method], "mel_cosine") for split in splits]
        lsd = [finite_mean([r for r in split_metric_rows[split] if r["method"] == self.current_method], "lsd") for split in splits]
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), constrained_layout=True)
        axes[0].bar(splits, mel)
        axes[0].set_title(f"{self.current_method} mel by split")
        axes[1].bar(splits, lsd)
        axes[1].set_title(f"{self.current_method} LSD by split")
        fig.savefig(path, dpi=150)
        plt.close(fig)

    def make_example_outputs(self, test_rows: list[dict[str, Any]]) -> None:
        paired = self.write_v2_vs_old(test_rows)
        selected_ids = []
        for rows in (
            sorted(paired, key=lambda r: float(r["v2_minus_old_mel_cosine"]))[:5],
            sorted(paired, key=lambda r: float(r["v2_minus_old_mel_cosine"]), reverse=True)[:5],
            sorted(paired, key=lambda r: float(r["v2_mel_cosine"]))[:5],
            sorted(paired, key=lambda r: float(r["v2_mel_cosine"]), reverse=True)[:5],
        ):
            selected_ids.extend([row["sample_id"] for row in rows])
        selected_ids = list(dict.fromkeys(selected_ids))
        sample_rate = int(self.cfg["dataset"].get("sample_rate", 16000))
        out_rows = []
        for sample_id in selected_ids:
            row = self.manifest_rows[sample_id]
            arrays = self.sample_arrays(row)
            wav_paths = self.save_prediction_wavs(sample_id, arrays)
            png = self.paths["visual_examples"] / f"{sample_id}_comparison.png"
            self.save_example_plot(png, arrays, sample_rate, sample_id)
            out_rows.append(
                {
                    "sample_id": sample_id,
                    "scene_id": row.get("scene_id", ""),
                    "speaker_id": row.get("speaker_id", ""),
                    "comparison_png_path": str(png),
                    **{f"{method}_wav_path": wav_paths.get(method, "") for method in arrays},
                }
            )
        fields = ["sample_id", "scene_id", "speaker_id", "comparison_png_path", *[f"{m}_wav_path" for m in ["target_mic_ref", *self.methods]]]
        write_csv(self.paths["visual_examples"] / "selected_examples.csv", out_rows, fields)

    def save_example_plot(self, path: Path, arrays: dict[str, np.ndarray], sample_rate: int, title: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        nrows = max(4, len(self.methods) + 1)
        fig, axes = plt.subplots(nrows, 2, figsize=(14, 3 * nrows), constrained_layout=True)
        add_waveform_panel(
            axes[0, 0],
            {"target": arrays["target_mic_ref"], **{method: arrays[method] for method in self.methods if method in arrays}},
            sample_rate,
        )
        add_waveform_panel(axes[1, 0], {f"{self.current_method}_error": arrays[self.current_method] - arrays["target_mic_ref"]}, sample_rate)
        add_waveform_panel(axes[2, 0], {"old_error": arrays["Old_H1_UNet_Baseline"] - arrays["target_mic_ref"]}, sample_rate)
        for idx in range(3, nrows):
            axes[idx, 0].axis("off")
        axes[3, 0].text(0.01, 0.8, title, va="top", fontsize=10)
        mel_items = [("target mic_ref", arrays["target_mic_ref"]), *[(method, arrays[method]) for method in self.methods if method in arrays]]
        for idx, (name, audio) in enumerate(mel_items[:nrows]):
            add_mel_panel(axes[idx, 1], audio, sample_rate, f"{name} mel")
        for idx in range(len(mel_items), nrows):
            axes[idx, 1].axis("off")
        fig.savefig(path, dpi=150)
        plt.close(fig)

    def metric_table(self, rows: list[dict[str, Any]], keys: list[str]) -> str:
        return markdown_table(
            [*keys, "count", *METRIC_FIELDS],
            [
                [
                    *[row.get(key, "") for key in keys],
                    row.get("count", ""),
                    *[fmt(row.get(metric), 6 if metric == "waveform_l1" else 4) for metric in METRIC_FIELDS],
                ]
                for row in rows
            ],
        )

    def write_report(self, split_metric_rows: dict[str, list[dict[str, Any]]], summaries: dict[str, list[dict[str, Any]]]) -> None:
        if self.is_stable:
            self.write_stable_report(split_metric_rows, summaries)
            return
        checkpoint = torch.load(self.paths["best"], map_location="cpu") if self.paths["best"].exists() else {}
        best_epoch = checkpoint.get("best_epoch", checkpoint.get("epoch", "NaN"))
        best_val = checkpoint.get("best_val", float("nan"))
        usage = split_usage_summary(self.manifest_rows, self.selection)
        test_scene = self.split_payload.get("test_scene_id", "unknown")
        test_rows = split_metric_rows.get("test", [])
        v2_vs_old = self.write_v2_vs_old(test_rows)
        asr_summary = self.read_optional_csv(self.paths["asr_summary"])
        asr_rows = self.read_optional_csv(self.paths["asr_wer_cer"])
        asr_by_method = {row["method"]: row for row in asr_summary}
        old_asr = asr_by_method.get("Old_H1_UNet_Baseline", {})
        v2_asr = asr_by_method.get("H1_RestoreNet_v2", {})
        by_method = {row["method"]: row for row in summaries.get("comparison", [])}
        old = by_method.get("Old_H1_UNet_Baseline", {})
        v2 = by_method.get("H1_RestoreNet_v2", {})
        h1 = by_method.get("H1_mag", {})

        improvement_table = self.improvement_table(old, v2, old_asr, v2_asr)
        speaker_table = self.speaker_test_table(test_rows, asr_rows)
        sample_tables = self.sample_analysis_tables(v2_vs_old, asr_rows)
        conclusion = self.conclusion_text(old, v2, h1, old_asr, v2_asr, v2_vs_old, asr_rows)
        report = f"""# H1_RestoreNet_v2 no-chirp LOSO 实验报告

## 1. 实验概况

| 项目 | 内容 |
| --- | --- |
| 报告时间 | {now_text()} |
| 实验名 | {self.cfg["experiment"]["name"]} |
| 模型名 | H1_RestoreNet_v2 |
| split 文件 | {self.cfg["dataset"]["split_file"]} |
| test scene | {test_scene} |
| train scenes | {", ".join(self.split_payload.get("train_scene_ids", []))} |
| val scene | {self.split_payload.get("val_scene_id", "")} |
| train/val/test 样本数 | {usage["train_samples"]} / {usage["val_samples"]} / {usage["test_samples"]} |
| 是否使用 chirp | false |
| 是否使用 FiLM | false |
| 是否从头训练 | true |
| best epoch | {best_epoch} |
| best val loss | {fmt(best_val, 6)} |
| best checkpoint | {self.paths["best"]} |
| 模型参数量 | {count_parameters(self.model)} |
| 旧 H1 U-Net checkpoint | {self.infer_old_checkpoint()} |

## 2. 模型结构说明

输入为 H1_I/Q/mag；主干为 Residual 1D U-Net；bottleneck 处加入多层 Dilated TCN；使用 GroupNorm 和 SiLU；输出为 residual，最终 `restored = H1_mag + residual`。当前版本不使用 chirp，但预留 `tcn_bottleneck / dec3 / dec2` 三个 Late-FiLM 注入位置。

## 3. Train / Val / Test 总体指标

{self.metric_table(summaries.get("by_split", []), ["split", "method"])}

## 4. Test Scene 核心结果

{self.test_core_table(summaries.get("comparison", []), asr_summary)}

## 5. V2 相对旧 U-Net 的提升

{improvement_table}

## 6. 按 Speaker 的 Test Scene 结果

{speaker_table}

## 7. 样本级分析

{sample_tables}

## 8. ASR / WER / CER 说明

本实验未使用人工真实文本标注，而是先对 target_mic_ref 麦克风参考语音进行 ASR，得到 reference_text，再计算各方法 ASR 文本与 reference_text 的 WER/CER。因此该指标反映 restored speech 与麦克风参考语音在识别文本层面的接近程度，属于 Mic-ref ASR consistency WER/CER，不等价于严格真实转写 WER/CER。

ASR 详细报告：`{self.paths["asr_report"]}`

麦克风参考 ASR 文本清单：`{self.paths["reference_report"]}`

## 9. 结论判断

{conclusion}
"""
        write_text(self.paths["report"], report)

    def write_stable_report(self, split_metric_rows: dict[str, list[dict[str, Any]]], summaries: dict[str, list[dict[str, Any]]]) -> None:
        checkpoint = torch.load(self.paths["best"], map_location="cpu") if self.paths["best"].exists() else {}
        best_epoch = checkpoint.get("best_epoch", checkpoint.get("epoch", "NaN"))
        best_val = checkpoint.get("best_val", float("nan"))
        best_alpha = checkpoint.get("residual_scale_alpha", float("nan"))
        final_alpha = self.epoch_rows[-1].get("residual_scale_alpha", float("nan")) if self.epoch_rows else self.current_residual_scale()
        usage = split_usage_summary(self.manifest_rows, self.selection)
        test_scene = self.split_payload.get("test_scene_id", "unknown")
        test_rows = split_metric_rows.get("test", [])
        stable_vs_old = self.write_v2_vs_old(test_rows)
        stable_vs_original = self.write_stable_vs_original(test_rows)
        by_method = {row["method"]: row for row in summaries.get("comparison", [])}
        h1 = by_method.get("H1_mag", {})
        old = by_method.get("Old_H1_UNet_Baseline", {})
        original = by_method.get(ORIGINAL_V2_METHOD, {})
        stable = by_method.get(STABLE_METHOD, {})
        best_loss_row = self.best_loss_row(best_epoch)

        report = f"""# H1_RestoreNet_v2_stable no-chirp LOSO 实验报告

## 1. 实验概况

| 项目 | 内容 |
| --- | --- |
| 报告时间 | {now_text()} |
| 实验名 | {self.cfg["experiment"]["name"]} |
| 模型名 | H1_RestoreNet_v2_stable |
| split 文件 | {self.cfg["dataset"]["split_file"]} |
| test scene | {test_scene} |
| train scenes | {", ".join(self.split_payload.get("train_scene_ids", []))} |
| val scene | {self.split_payload.get("val_scene_id", "")} |
| train / val / test 数量 | {usage["train_samples"]} / {usage["val_samples"]} / {usage["test_samples"]} |
| 使用 chirp | false |
| 使用 FiLM | false |
| 从头训练 | true |
| best epoch | {best_epoch} |
| best val loss | {fmt(best_val, 6)} |
| best checkpoint | {self.paths["best"]} |
| 模型参数量 | {count_parameters(self.model)} |
| best alpha | {fmt(best_alpha, 6)} |
| final alpha | {fmt(final_alpha, 6)} |
| old U-Net checkpoint | {self.infer_old_checkpoint()} |
| original V2 checkpoint | {self.infer_original_v2_checkpoint()} |

## 2. Stable 修改说明

本实验保持 H1_RestoreNet_v2 主体结构不变，只修改 loss 和 residual 输出方式。loss 将 mel 权重从 0.5 降到 0.3，提高 MR-STFT 和 spectral convergence 约束，并加入小权重 SI-SDR loss。输出端使用 learnable conservative residual scale：

```text
restored = H1_mag + alpha * residual
```

其中 alpha 使用 sigmoid 约束，初始值为 `{self.cfg.get("model", {}).get("residual_scale_init", 0.3)}`，训练过程中写入 `logs/residual_scale_log.csv`。

## 3. Train / Val / Test 指标

{self.metric_table(summaries.get("by_split", []), ["split", "method"])}

## 4. Test Scene 核心结果

{self.test_core_table(summaries.get("comparison", []), [])}

## 5. Stable 相对旧 U-Net

{self.metric_delta_table(old, stable, "Old_H1_UNet_Baseline", STABLE_METHOD)}

## 6. Stable 相对原始 V2

{self.metric_delta_table(original, stable, ORIGINAL_V2_METHOD, STABLE_METHOD)}

## 7. Loss 分项与 Alpha

{self.loss_component_table(best_loss_row, best_alpha)}

## 8. 样本级分析

{self.stable_sample_analysis_tables(stable_vs_old, stable_vs_original)}

## 9. 结论判断

{self.stable_conclusion_text(h1, old, original, stable, best_alpha, final_alpha)}
"""
        write_text(self.paths["report"], report)

    def best_loss_row(self, best_epoch: Any) -> dict[str, Any]:
        try:
            best_epoch_int = int(best_epoch)
        except Exception:
            return {}
        for row in self.epoch_rows:
            if int(row.get("epoch", -1)) == best_epoch_int:
                return row
        return {}

    def metric_delta_table(self, left: dict[str, Any], right: dict[str, Any], left_label: str, right_label: str) -> str:
        rows = []
        for metric, higher_better in [
            ("mel_cosine", True),
            ("corr_envelope", True),
            ("lsd", False),
            ("si_sdr", True),
            ("waveform_l1", False),
        ]:
            delta = float(right.get(metric, float("nan"))) - float(left.get(metric, float("nan")))
            improved = delta > 0 if higher_better else delta < 0
            rows.append([metric, fmt(left.get(metric)), fmt(right.get(metric)), fmt(delta), "improved" if improved else "not_improved"])
        return markdown_table(["metric", left_label, right_label, "delta", "conclusion"], rows)

    def loss_component_table(self, row: dict[str, Any], best_alpha: Any) -> str:
        return markdown_table(
            [
                "best_epoch",
                "best_val_total_loss",
                "waveform_l1_loss",
                "mrstft_loss",
                "mel_loss",
                "spectral_convergence_loss",
                "sisdr_loss",
                "alpha",
            ],
            [
                [
                    row.get("epoch", "NaN"),
                    fmt(row.get("val_total"), 6),
                    fmt(row.get("val_l1"), 6),
                    fmt(row.get("val_mrstft"), 6),
                    fmt(row.get("val_mel"), 6),
                    fmt(row.get("val_spectral_convergence"), 6),
                    fmt(row.get("val_si_sdr_loss"), 6),
                    fmt(best_alpha, 6),
                ]
            ],
        )

    def stable_sample_analysis_tables(
        self,
        stable_vs_old: list[dict[str, Any]],
        stable_vs_original: list[dict[str, Any]],
    ) -> str:
        original_lookup = {row["sample_id"]: row for row in stable_vs_original}
        stable_vs_old_enriched = [{**original_lookup.get(row["sample_id"], {}), **row} for row in stable_vs_old]
        sections = [
            ("stable best improvement over original V2 top 10", sorted(stable_vs_original, key=lambda r: float(r["stable_minus_original_mel_cosine"]), reverse=True)[:10]),
            ("stable worst degradation over original V2 top 10", sorted(stable_vs_original, key=lambda r: float(r["stable_minus_original_mel_cosine"]))[:10]),
            ("stable best improvement over old U-Net top 10", sorted(stable_vs_old_enriched, key=lambda r: float(r["stable_minus_old_mel_cosine"]), reverse=True)[:10]),
            ("stable worst degradation over old U-Net top 10", sorted(stable_vs_old_enriched, key=lambda r: float(r["stable_minus_old_mel_cosine"]))[:10]),
        ]
        return "\n\n".join(f"### {title}\n\n{self.stable_sample_table(rows)}" for title, rows in sections)

    def stable_sample_table(self, rows: list[dict[str, Any]]) -> str:
        return markdown_table(
            [
                "sample_id",
                "scene_id",
                "speaker_id",
                "old_unet_mel",
                "v2_original_mel",
                "v2_stable_mel",
                "stable_minus_original_mel",
                "old_unet_lsd",
                "v2_original_lsd",
                "v2_stable_lsd",
                "stable_minus_original_lsd",
                "old_unet_si_sdr",
                "v2_original_si_sdr",
                "v2_stable_si_sdr",
                "stable_minus_original_si_sdr",
            ],
            [
                [
                    row.get("sample_id", ""),
                    row.get("scene_id", ""),
                    row.get("speaker_id", ""),
                    fmt(row.get("old_unet_mel_cosine")),
                    fmt(row.get("v2_original_mel_cosine")),
                    fmt(row.get("v2_stable_mel_cosine", row.get("stable_mel_cosine"))),
                    fmt(row.get("stable_minus_original_mel_cosine")),
                    fmt(row.get("old_unet_lsd")),
                    fmt(row.get("v2_original_lsd")),
                    fmt(row.get("v2_stable_lsd", row.get("stable_lsd"))),
                    fmt(row.get("stable_minus_original_lsd")),
                    fmt(row.get("old_unet_si_sdr")),
                    fmt(row.get("v2_original_si_sdr")),
                    fmt(row.get("v2_stable_si_sdr", row.get("stable_si_sdr"))),
                    fmt(row.get("stable_minus_original_si_sdr")),
                ]
                for row in rows
            ],
        )

    def stable_conclusion_text(
        self,
        h1: dict[str, Any],
        old: dict[str, Any],
        original: dict[str, Any],
        stable: dict[str, Any],
        best_alpha: Any,
        final_alpha: Any,
    ) -> str:
        stable_beats_h1 = self.metric_better(stable, h1) >= 3
        stable_beats_old = self.metric_better(stable, old) >= 3
        stable_beats_original = self.metric_better(stable, original) >= 3
        lsd_improved = float(stable.get("lsd", float("nan"))) < float(original.get("lsd", float("nan")))
        sisdr_improved = float(stable.get("si_sdr", float("nan"))) > float(original.get("si_sdr", float("nan")))
        final_alpha_float = self.safe_float(final_alpha)
        alpha_safe = final_alpha_float < 0.95 if math.isfinite(final_alpha_float) else False
        return "\n".join(
            [
                f"1. H1_RestoreNet_v2_stable 是否优于 H1_mag：{'是' if stable_beats_h1 else '否'}。",
                f"2. H1_RestoreNet_v2_stable 是否优于旧 H1 U-Net：{'是' if stable_beats_old else '否'}。",
                f"3. H1_RestoreNet_v2_stable 是否优于原始 H1_RestoreNet_v2：{'是' if stable_beats_original else '否'}。",
                f"4. 25cm reverse 场景是否被稳定下来：需要看本 fold 是否在 LSD / SI-SDR / waveform_l1 上不再退化；当前按核心指标判断为 {'较稳定' if stable_beats_old else '仍需观察'}。",
                f"5. loss 调整是否改善 LSD / SI-SDR：LSD {'改善' if lsd_improved else '未改善'}，SI-SDR {'改善' if sisdr_improved else '未改善'}。",
                f"6. conservative residual 是否降低过度修正：final alpha = {fmt(final_alpha, 6)}，{'没有贴近 1.0，表现正常' if alpha_safe else 'alpha 偏高，需要关注'}。",
                f"7. 是否建议继续完整 8 折 LOSO：{'建议' if stable_beats_old and alpha_safe else '暂不建议，先检查本 fold worst cases'}。",
                f"8. 是否建议在 stable 主干上加入 Chirp Late-FiLM：{'建议作为下一步' if stable_beats_old and alpha_safe else '建议先稳定 no-chirp 主干'}。",
                f"9. best alpha = {fmt(best_alpha, 6)}，final alpha = {fmt(final_alpha, 6)}。",
            ]
        )

    def metric_better(self, right: dict[str, Any], left: dict[str, Any]) -> int:
        count = 0
        for metric, higher_better in [
            ("mel_cosine", True),
            ("corr_envelope", True),
            ("lsd", False),
            ("si_sdr", True),
            ("waveform_l1", False),
        ]:
            delta = float(right.get(metric, float("nan"))) - float(left.get(metric, float("nan")))
            if math.isfinite(delta) and ((delta > 0) if higher_better else (delta < 0)):
                count += 1
        return count

    @staticmethod
    def safe_float(value: Any) -> float:
        try:
            number = float(value)
        except Exception:
            return float("nan")
        return number if math.isfinite(number) else float("nan")

    def read_optional_csv(self, path: Path) -> list[dict[str, str]]:
        if not path.exists():
            return []
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            return list(csv.DictReader(handle))

    def test_core_table(self, rows: list[dict[str, Any]], asr_summary: list[dict[str, Any]]) -> str:
        asr = {row["method"]: row for row in asr_summary}
        return markdown_table(
            ["method", "mel_cosine", "corr_envelope", "lsd", "si_sdr", "waveform_l1", "mic_ref_asr_wer", "mic_ref_asr_cer"],
            [
                [
                    row["method"],
                    fmt(row.get("mel_cosine")),
                    fmt(row.get("corr_envelope")),
                    fmt(row.get("lsd")),
                    fmt(row.get("si_sdr")),
                    fmt(row.get("waveform_l1"), 6),
                    fmt(asr.get(row["method"], {}).get("mean_wer")),
                    fmt(asr.get(row["method"], {}).get("mean_cer")),
                ]
                for row in rows
            ],
        )

    def improvement_table(self, old: dict[str, Any], v2: dict[str, Any], old_asr: dict[str, Any], v2_asr: dict[str, Any]) -> str:
        rows = []
        for metric, higher_better in [
            ("mel_cosine", True),
            ("corr_envelope", True),
            ("lsd", False),
            ("si_sdr", True),
            ("waveform_l1", False),
        ]:
            delta = float(v2.get(metric, float("nan"))) - float(old.get(metric, float("nan")))
            good = delta > 0 if higher_better else delta < 0
            rows.append([metric, fmt(old.get(metric)), fmt(v2.get(metric)), fmt(delta), "improved" if good else "not_improved"])
        for metric_key, old_key, v2_key in [
            ("mic_ref_asr_wer", "mean_wer", "mean_wer"),
            ("mic_ref_asr_cer", "mean_cer", "mean_cer"),
        ]:
            delta = float(v2_asr.get(v2_key, float("nan"))) - float(old_asr.get(old_key, float("nan")))
            rows.append([metric_key, fmt(old_asr.get(old_key)), fmt(v2_asr.get(v2_key)), fmt(delta), "improved" if delta < 0 else "not_improved"])
        return markdown_table(["metric", "Old_H1_UNet_Baseline", "H1_RestoreNet_v2", "delta", "conclusion"], rows)

    def speaker_test_table(self, test_rows: list[dict[str, Any]], asr_rows: list[dict[str, Any]]) -> str:
        speakers = sorted({row["speaker_id"] for row in test_rows})
        asr_by_sample_method = defaultdict(dict)
        for row in asr_rows:
            asr_by_sample_method[row["sample_id"]][row["method"]] = row
        out = []
        for speaker in speakers:
            old = [r for r in test_rows if r["speaker_id"] == speaker and r["method"] == "Old_H1_UNet_Baseline"]
            v2 = [r for r in test_rows if r["speaker_id"] == speaker and r["method"] == "H1_RestoreNet_v2"]
            sample_ids = {r["sample_id"] for r in v2}
            old_wer = [float(asr_by_sample_method[sid].get("Old_H1_UNet_Baseline", {}).get("wer", float("nan"))) for sid in sample_ids]
            v2_wer = [float(asr_by_sample_method[sid].get("H1_RestoreNet_v2", {}).get("wer", float("nan"))) for sid in sample_ids]
            old_cer = [float(asr_by_sample_method[sid].get("Old_H1_UNet_Baseline", {}).get("cer", float("nan"))) for sid in sample_ids]
            v2_cer = [float(asr_by_sample_method[sid].get("H1_RestoreNet_v2", {}).get("cer", float("nan"))) for sid in sample_ids]
            out.append(
                [
                    speaker,
                    len(v2),
                    fmt(finite_mean(old, "mel_cosine")),
                    fmt(finite_mean(v2, "mel_cosine")),
                    fmt(finite_mean(v2, "mel_cosine") - finite_mean(old, "mel_cosine")),
                    fmt(finite_mean(old, "corr_envelope")),
                    fmt(finite_mean(v2, "corr_envelope")),
                    fmt(finite_mean(v2, "corr_envelope") - finite_mean(old, "corr_envelope")),
                    fmt(finite_mean(old, "lsd")),
                    fmt(finite_mean(v2, "lsd")),
                    fmt(finite_mean(v2, "lsd") - finite_mean(old, "lsd")),
                    fmt(np.nanmean(old_wer) if old_wer else float("nan")),
                    fmt(np.nanmean(v2_wer) if v2_wer else float("nan")),
                    fmt((np.nanmean(v2_wer) - np.nanmean(old_wer)) if old_wer and v2_wer else float("nan")),
                    fmt(np.nanmean(old_cer) if old_cer else float("nan")),
                    fmt(np.nanmean(v2_cer) if v2_cer else float("nan")),
                    fmt((np.nanmean(v2_cer) - np.nanmean(old_cer)) if old_cer and v2_cer else float("nan")),
                ]
            )
        return markdown_table(
            [
                "speaker_id",
                "count",
                "old_unet_mel",
                "v2_mel",
                "delta_mel",
                "old_unet_corr",
                "v2_corr",
                "delta_corr",
                "old_unet_lsd",
                "v2_lsd",
                "delta_lsd",
                "old_unet_mic_ref_asr_wer",
                "v2_mic_ref_asr_wer",
                "v2_minus_old_mic_ref_asr_wer",
                "old_unet_mic_ref_asr_cer",
                "v2_mic_ref_asr_cer",
                "v2_minus_old_mic_ref_asr_cer",
            ],
            out,
        )

    def sample_analysis_tables(self, v2_vs_old: list[dict[str, Any]], asr_rows: list[dict[str, Any]]) -> str:
        asr_pairs = self.asr_pair_lookup(asr_rows)
        enriched = []
        for row in v2_vs_old:
            extra = asr_pairs.get(row["sample_id"], {})
            enriched.append({**row, **extra})
        sections = [
            ("best v2 improvement over old U-Net top 10", sorted(enriched, key=lambda r: float(r["v2_minus_old_mel_cosine"]), reverse=True)[:10]),
            ("worst v2 degradation over old U-Net top 10", sorted(enriched, key=lambda r: float(r["v2_minus_old_mel_cosine"]))[:10]),
            ("best v2 model top 10", sorted(enriched, key=lambda r: float(r["v2_mel_cosine"]), reverse=True)[:10]),
            ("worst v2 model top 10", sorted(enriched, key=lambda r: float(r["v2_mel_cosine"]))[:10]),
            ("Mic-ref ASR CER improvement top 10", sorted(enriched, key=lambda r: float(r.get("v2_minus_old_mic_ref_asr_cer", float("inf"))))[:10]),
            ("Mic-ref ASR CER degradation top 10", sorted(enriched, key=lambda r: float(r.get("v2_minus_old_mic_ref_asr_cer", float("-inf"))), reverse=True)[:10]),
            ("Mic-ref ASR WER improvement top 10", sorted(enriched, key=lambda r: float(r.get("v2_minus_old_mic_ref_asr_wer", float("inf"))))[:10]),
            ("Mic-ref ASR WER degradation top 10", sorted(enriched, key=lambda r: float(r.get("v2_minus_old_mic_ref_asr_wer", float("-inf"))), reverse=True)[:10]),
        ]
        return "\n\n".join(f"### {title}\n\n{self.sample_table(rows)}" for title, rows in sections)

    def asr_pair_lookup(self, asr_rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
        grouped = defaultdict(dict)
        for row in asr_rows:
            grouped[row["sample_id"]][row["method"]] = row
        out = {}
        for sample_id, methods in grouped.items():
            old = methods.get("Old_H1_UNet_Baseline", {})
            v2 = methods.get("H1_RestoreNet_v2", {})
            out[sample_id] = {
                "old_unet_mic_ref_asr_wer": old.get("wer", "NaN"),
                "v2_mic_ref_asr_wer": v2.get("wer", "NaN"),
                "v2_minus_old_mic_ref_asr_wer": float(v2.get("wer", float("nan"))) - float(old.get("wer", float("nan"))),
                "old_unet_mic_ref_asr_cer": old.get("cer", "NaN"),
                "v2_mic_ref_asr_cer": v2.get("cer", "NaN"),
                "v2_minus_old_mic_ref_asr_cer": float(v2.get("cer", float("nan"))) - float(old.get("cer", float("nan"))),
                "reference_text": v2.get("reference_text", ""),
                "old_unet_asr_text": old.get("asr_text", ""),
                "v2_asr_text": v2.get("asr_text", ""),
            }
        return out

    def sample_table(self, rows: list[dict[str, Any]]) -> str:
        return markdown_table(
            [
                "sample_id",
                "scene_id",
                "speaker_id",
                "h1_mel",
                "old_unet_mel",
                "v2_mel",
                "v2_minus_old_mel",
                "old_unet_lsd",
                "v2_lsd",
                "v2_minus_old_lsd",
                "old_unet_mic_ref_asr_wer",
                "v2_mic_ref_asr_wer",
                "v2_minus_old_mic_ref_asr_wer",
                "old_unet_mic_ref_asr_cer",
                "v2_mic_ref_asr_cer",
                "v2_minus_old_mic_ref_asr_cer",
                "reference_text",
                "old_unet_asr_text",
                "v2_asr_text",
            ],
            [
                [
                    row.get("sample_id", ""),
                    row.get("scene_id", ""),
                    row.get("speaker_id", ""),
                    fmt(row.get("h1_mel_cosine")),
                    fmt(row.get("old_unet_mel_cosine")),
                    fmt(row.get("v2_mel_cosine")),
                    fmt(row.get("v2_minus_old_mel_cosine")),
                    fmt(row.get("old_unet_lsd")),
                    fmt(row.get("v2_lsd")),
                    fmt(row.get("v2_minus_old_lsd")),
                    fmt(row.get("old_unet_mic_ref_asr_wer")),
                    fmt(row.get("v2_mic_ref_asr_wer")),
                    fmt(row.get("v2_minus_old_mic_ref_asr_wer")),
                    fmt(row.get("old_unet_mic_ref_asr_cer")),
                    fmt(row.get("v2_mic_ref_asr_cer")),
                    fmt(row.get("v2_minus_old_mic_ref_asr_cer")),
                    row.get("reference_text", ""),
                    row.get("old_unet_asr_text", ""),
                    row.get("v2_asr_text", ""),
                ]
                for row in rows
            ],
        )

    def conclusion_text(
        self,
        old: dict[str, Any],
        v2: dict[str, Any],
        h1: dict[str, Any],
        old_asr: dict[str, Any],
        v2_asr: dict[str, Any],
        v2_vs_old: list[dict[str, Any]],
        asr_rows: list[dict[str, Any]],
    ) -> str:
        v2_beats_h1 = float(v2.get("mel_cosine", float("nan"))) > float(h1.get("mel_cosine", float("nan")))
        v2_beats_old_mel = float(v2.get("mel_cosine", float("nan"))) > float(old.get("mel_cosine", float("nan")))
        sisdr_improved = float(v2.get("si_sdr", float("nan"))) > float(old.get("si_sdr", float("nan")))
        wer_down = float(v2_asr.get("mean_wer", float("nan"))) < float(old_asr.get("mean_wer", float("nan")))
        cer_down = float(v2_asr.get("mean_cer", float("nan"))) < float(old_asr.get("mean_cer", float("nan")))
        mismatch_count = 0
        asr_pairs = self.asr_pair_lookup(asr_rows)
        for row in v2_vs_old:
            mel_good = float(row.get("v2_minus_old_mel_cosine", float("nan"))) > 0
            cer_bad = float(asr_pairs.get(row["sample_id"], {}).get("v2_minus_old_mic_ref_asr_cer", float("nan"))) > 0
            if mel_good and cer_bad:
                mismatch_count += 1
        return "\n".join(
            [
                f"1. H1_RestoreNet_v2 是否优于 H1_mag：{'是' if v2_beats_h1 else '否'}。",
                f"2. H1_RestoreNet_v2 是否优于旧 H1 U-Net baseline：{'是' if v2_beats_old_mel else '否'}。",
                f"3. 指标提升最明显项：请优先看 mel/corr/SI-SDR 与 waveform_l1 的 delta 表。",
                f"4. SI-SDR 是否改善：{'是' if sisdr_improved else '否'}。",
                f"5. mic_ref_asr_wer / mic_ref_asr_cer 是否下降：WER {'是' if wer_down else '否'}，CER {'是' if cer_down else '否'}。",
                f"6. 是否存在频谱指标提升但 ASR 一致性变差的样本：{'是' if mismatch_count else '否'}，数量 {mismatch_count}。",
                "7. 听感样本是否更清楚：已在 predictions/wav 与 visuals/examples 输出，需人工试听确认。",
                "8. 是否建议继续完整 8 折 LOSO：若 20cm 与 25cm 均稳定优于旧 U-Net，建议继续。",
                "9. 是否建议在 v2 上加入 Chirp Late-FiLM：若 v2 no-chirp 已稳定，建议以该主干进入 Chirp Late-FiLM。",
            ]
        )

    def run(self) -> None:
        if not self.eval_only:
            self.train()
        self.evaluate_and_report()
