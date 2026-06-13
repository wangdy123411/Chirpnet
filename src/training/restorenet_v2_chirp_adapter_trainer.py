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
from scipy.io import wavfile
from torch.utils.data import DataLoader
import yaml

from src.data.h1_chirp_adapter_dataset import H1ChirpAdapterDataset, read_chirp_feature_map
from src.data.h1_dataset import read_dataset_manifest, select_split_samples, split_usage_summary
from src.data.split_loader import load_split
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
    safe_id,
)
from src.utils.report_writer import markdown_table, now_text, write_text
from src.utils.seed import set_global_seed
from src.visualization.plot_spectrogram import add_mel_panel
from src.visualization.plot_waveform import add_waveform_panel


METHODS = [
    "H1_mag",
    "Hilbert",
    "Old_H1_UNet_Baseline",
    "H1_RestoreNet_v2_original",
    "H1_RestoreNet_v2_stable",
    "H1_RestoreNet_v2_ChirpAdapter",
]

TRAIN_LOG_FIELDS = [
    "epoch",
    "stage",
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
    "lr_adapter",
    "lr_backbone",
    "best_val",
]

ADAPTER_STAT_FIELDS = [
    "epoch",
    "stage",
    "split",
    "layer_name",
    "gamma_mean",
    "gamma_std",
    "gamma_abs_mean",
    "gamma_max_abs",
    "beta_mean",
    "beta_std",
    "beta_abs_mean",
    "beta_max_abs",
    "gamma_raw_abs_mean",
    "beta_raw_abs_mean",
]


def fmt(value: Any, digits: int = 4) -> str:
    try:
        number = float(value)
    except Exception:
        return "NaN"
    if not math.isfinite(number):
        return "NaN"
    return f"{number:.{digits}f}"


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def read_wav_float(path: Path) -> tuple[int, np.ndarray]:
    sample_rate, audio = wavfile.read(path)
    arr = np.asarray(audio)
    if arr.ndim > 1:
        arr = arr.mean(axis=1)
    if np.issubdtype(arr.dtype, np.integer):
        arr = arr.astype(np.float32) / max(float(np.iinfo(arr.dtype).max), 1.0)
    else:
        arr = arr.astype(np.float32)
    return int(sample_rate), arr.astype(np.float32, copy=False)


def metric_higher_is_better(metric: str) -> bool:
    return metric not in {"lsd", "waveform_l1"}


class H1RestoreNetV2ChirpAdapterTrainer:
    def __init__(
        self,
        cfg: dict[str, Any],
        *,
        split_override: str | None = None,
        batch_size_override: int | None = None,
        epochs_override: int | None = None,
        stage1_epochs_override: int | None = None,
        stage2_epochs_override: int | None = None,
        device_override: str | None = None,
        seed_override: int | None = None,
        save_visuals: bool = True,
        overwrite_output: bool | None = None,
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
        if stage1_epochs_override is not None:
            self.cfg.setdefault("train", {})["stage1_epochs"] = stage1_epochs_override
        if stage2_epochs_override is not None:
            self.cfg.setdefault("train", {})["stage2_epochs"] = stage2_epochs_override
        if device_override:
            self.cfg.setdefault("train", {})["device"] = device_override
        if seed_override is not None:
            self.cfg.setdefault("train", {})["seed"] = seed_override
        self.save_visuals = save_visuals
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
        self.paths["visual_chirp"].mkdir(parents=True, exist_ok=True)
        self.write_config_used()

        self.device = choose_device(str(self.cfg.get("train", {}).get("device", "cuda")))
        self.manifest_rows = read_dataset_manifest(self.cfg["dataset"]["manifest_path"])
        self.split_payload = load_split(self.cfg["dataset"]["split_file"])
        self.selection = select_split_samples(
            self.manifest_rows,
            self.split_payload,
            bool(self.cfg.get("dataset", {}).get("auto_exclude_special_cases", True)),
        )
        self.expected_chirp_shape = tuple(int(v) for v in self.cfg["chirp"].get("feature_shape", [2, 256]))
        self.chirp_feature_map = read_chirp_feature_map(
            self.cfg["chirp"]["feature_manifest"],
            expected_shape=self.expected_chirp_shape,
        )
        self.validate_chirp_features()

        self.model = build_model(self.cfg).to(self.device)
        self.original_model = self.build_original_v2().to(self.device)
        self.old_model = self.build_old_unet().to(self.device)
        self.load_original_backbone()
        self.criterion = RestorationV2Loss(self.cfg).to(self.device)
        self.optimizer: torch.optim.Optimizer | None = None
        self.scheduler: torch.optim.lr_scheduler.ReduceLROnPlateau | None = None
        self.current_stage = ""
        self.epoch_rows: list[dict[str, Any]] = []
        self.voice_rows = load_voice_manifest_by_case(self.cfg)

    def _add_paths(self) -> None:
        root = self.paths["root"]
        self.paths["prediction_methods"] = root / "predictions" / "wav"
        self.paths["debug_shapes"] = root / "logs" / "debug_shapes.txt"
        self.paths["freeze_check"] = root / "logs" / "freeze_check.json"
        self.paths["adapter_init_check"] = root / "logs" / "adapter_init_check.json"
        self.paths["chirp_feature_check"] = root / "logs" / "chirp_feature_check.csv"
        self.paths["adapter_stats_epoch"] = root / "logs" / "adapter_stats_epoch.csv"
        self.paths["chirp_embedding_stats"] = root / "logs" / "chirp_embedding_stats.csv"
        self.paths["loss_components_epoch"] = root / "logs" / "loss_components_epoch.csv"
        self.paths["split_check"] = root / "logs" / "split_check.json"
        self.paths["chirp_adapter_vs_old_unet"] = root / "metrics" / "chirp_adapter_vs_old_unet.csv"
        self.paths["chirp_adapter_vs_original_v2"] = root / "metrics" / "chirp_adapter_vs_original_v2.csv"
        self.paths["chirp_adapter_vs_stable_v2"] = root / "metrics" / "chirp_adapter_vs_stable_v2.csv"
        self.paths["chirp_adapter_vs_all_methods"] = root / "metrics" / "chirp_adapter_vs_all_methods.csv"
        self.paths["visual_chirp"] = root / "visuals" / "chirp_adapter"
        self.paths["report"] = root / "reports" / self.cfg.get("report", {}).get(
            "filename", "chirp_adapter_loso_report_zh.md"
        )

    def write_config_used(self) -> None:
        copy_config_used(self.cfg, self.paths["config_used"])
        with self.paths["config_used"].open("w", encoding="utf-8") as handle:
            yaml.safe_dump(self.cfg, handle, allow_unicode=True, sort_keys=False)

    def build_original_v2(self) -> H1RestoreNetV2:
        model_cfg = self.cfg.get("model", {})
        return H1RestoreNetV2(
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
            residual_scale=float(model_cfg.get("residual_scale", 1.0)),
            learnable_residual_scale=bool(model_cfg.get("learnable_residual_scale", False)),
            upsample_mode=str(model_cfg.get("upsample_mode", "linear")),
        )

    def split_scene_list(self, split_name: str) -> list[str]:
        return sorted(
            {
                self.manifest_rows[sample_id].get("scene_id", "unknown")
                for sample_id in self.selection.sample_ids.get(split_name, [])
                if sample_id in self.manifest_rows
            }
        )

    def infer_original_v2_checkpoint(self) -> Path:
        explicit = self.cfg.get("backbone", {}).get("original_v2_checkpoint")
        if explicit:
            return Path(str(explicit))
        scene = str(self.split_payload.get("test_scene_id", ""))
        experiments = output_root_from_dataset(self.cfg) / "Experiments"
        if scene == "20cm_block_43kHz_65dB_20cms":
            return experiments / "H1_RestoreNet_v2_loso_20cm" / "checkpoints" / "best.pt"
        if scene == "25cm_block_reverse_43kHz_65dB_25cms":
            return experiments / "H1_RestoreNet_v2_loso_25cm" / "checkpoints" / "best.pt"
        return experiments / "H1_RestoreNet_v2_loso" / "checkpoints" / "best.pt"

    def infer_old_checkpoint(self) -> Path:
        explicit = self.cfg.get("baseline", {}).get("old_unet_checkpoint")
        if explicit:
            return Path(str(explicit))
        scene = str(self.split_payload.get("test_scene_id", ""))
        experiments = output_root_from_dataset(self.cfg) / "Experiments"
        if scene == "20cm_block_43kHz_65dB_20cms":
            return experiments / "H1_UNet_Baseline_loso_20cm" / "checkpoints" / "best.pt"
        if scene == "25cm_block_reverse_43kHz_65dB_25cms":
            return experiments / "H1_UNet_Baseline_loso_25cm" / "checkpoints" / "best.pt"
        return experiments / "H1_UNet_Baseline" / "checkpoints" / "best.pt"

    def stable_experiment_root(self) -> Path | None:
        explicit = self.cfg.get("baseline", {}).get("stable_v2_experiment_dir")
        if explicit:
            return Path(str(explicit))
        scene = str(self.split_payload.get("test_scene_id", ""))
        experiments = output_root_from_dataset(self.cfg) / "Experiments"
        if scene == "20cm_block_43kHz_65dB_20cms":
            return experiments / "H1_RestoreNet_v2_stable_loso_20cm"
        if scene == "25cm_block_reverse_43kHz_65dB_25cms":
            return experiments / "H1_RestoreNet_v2_stable_loso_25cm"
        return None

    def build_old_unet(self) -> H1UNetBaseline:
        old = H1UNetBaseline(
            input_channels=int(self.cfg["dataset"].get("input_channels", 3)),
            base_channels=int(self.cfg.get("baseline", {}).get("old_unet_base_channels", 32)),
            bottleneck_channels=int(self.cfg.get("baseline", {}).get("old_unet_bottleneck_channels", 256)),
        )
        checkpoint = self.infer_old_checkpoint()
        if checkpoint.exists():
            load_checkpoint(checkpoint, old, None, self.device)
        else:
            print(f"Old H1 U-Net checkpoint not found: {checkpoint}")
        old.eval()
        return old

    def load_original_backbone(self) -> None:
        checkpoint = self.infer_original_v2_checkpoint()
        if not checkpoint.exists():
            raise FileNotFoundError(f"Original V2 checkpoint not found: {checkpoint}")
        payload = torch.load(checkpoint, map_location=self.device)
        state = payload.get("model_state", payload)
        self.original_model.load_state_dict(state)
        missing, unexpected = self.model.load_state_dict(state, strict=False)
        non_adapter_missing = [
            key for key in missing if not key.startswith(("chirp_encoder.", "adapter_generator."))
        ]
        if unexpected or non_adapter_missing:
            raise RuntimeError(
                "Could not load original V2 backbone cleanly: "
                f"missing={non_adapter_missing}, unexpected={unexpected}"
            )
        self.original_model.eval()

    def validate_chirp_features(self) -> None:
        rows = []
        missing = []
        for split in ("train", "val", "test"):
            for scene_id in self.split_scene_list(split):
                path = self.chirp_feature_map.get(scene_id)
                if not path:
                    missing.append(scene_id)
                    rows.append({"split": split, "scene_id": scene_id, "status": "missing"})
                    continue
                arr = np.load(path)
                rows.append(
                    {
                        "split": split,
                        "scene_id": scene_id,
                        "chirp_feature_path": path,
                        "feature_shape": list(arr.shape),
                        "feature_mean": float(np.mean(arr)),
                        "feature_std": float(np.std(arr)),
                        "feature_min": float(np.min(arr)),
                        "feature_max": float(np.max(arr)),
                        "use_approx_channel": bool(self.cfg["chirp"].get("use_approx_channel", False)),
                        "status": "ok" if tuple(arr.shape) == self.expected_chirp_shape else "bad_shape",
                    }
                )
        if missing:
            raise KeyError(f"Missing chirp fingerprint for scenes: {sorted(set(missing))}")
        write_csv(
            self.paths["chirp_feature_check"],
            rows,
            [
                "split",
                "scene_id",
                "chirp_feature_path",
                "feature_shape",
                "feature_mean",
                "feature_std",
                "feature_min",
                "feature_max",
                "use_approx_channel",
                "status",
            ],
        )

    def make_loader(self, split_name: str, shuffle: bool) -> DataLoader:
        return DataLoader(
            H1ChirpAdapterDataset(
                self.manifest_rows,
                self.selection.sample_ids[split_name],
                self.chirp_feature_map,
                expected_shape=self.expected_chirp_shape,
                split=split_name,
            ),
            batch_size=int(self.cfg.get("data_loader", {}).get("batch_size", 4)),
            shuffle=shuffle,
            num_workers=int(self.cfg.get("data_loader", {}).get("num_workers", 0)),
            pin_memory=bool(self.cfg.get("data_loader", {}).get("pin_memory", True)) and self.device.type == "cuda",
        )

    def set_train_stage(self, stage: str) -> None:
        if stage == self.current_stage and self.optimizer is not None:
            return
        for param in self.model.parameters():
            param.requires_grad = False
        adapter_prefixes = ("chirp_encoder.", "adapter_generator.")
        late_prefixes = ("bottleneck.", "tcn.", "dec3.", "dec2.")
        for name, param in self.model.named_parameters():
            if name.startswith(adapter_prefixes):
                param.requires_grad = True
            elif stage == "stage2" and name.startswith(late_prefixes):
                param.requires_grad = True
        self.optimizer = self.build_optimizer(stage)
        self.scheduler = self.build_scheduler()
        self.current_stage = stage
        self.write_freeze_check()

    def build_optimizer(self, stage: str) -> torch.optim.Optimizer:
        train_cfg = self.cfg.get("train", {})
        weight_decay = float(train_cfg.get("weight_decay", 1e-5))
        adapter_params = [
            p
            for name, p in self.model.named_parameters()
            if p.requires_grad and name.startswith(("chirp_encoder.", "adapter_generator."))
        ]
        groups: list[dict[str, Any]] = [
            {"params": adapter_params, "lr": float(train_cfg.get("adapter_lr", 5e-4)), "name": "adapter"}
        ]
        if stage == "stage2":
            backbone_params = [
                p
                for name, p in self.model.named_parameters()
                if p.requires_grad and name.startswith(("bottleneck.", "tcn.", "dec3.", "dec2."))
            ]
            if backbone_params:
                groups.append(
                    {"params": backbone_params, "lr": float(train_cfg.get("backbone_lr", 2e-5)), "name": "backbone_late"}
                )
        return torch.optim.AdamW(groups, weight_decay=weight_decay)

    def build_scheduler(self):
        if self.optimizer is None:
            return None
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

    def current_lrs(self) -> tuple[float, float]:
        if self.optimizer is None:
            return float("nan"), float("nan")
        adapter = float("nan")
        backbone = float("nan")
        for group in self.optimizer.param_groups:
            if group.get("name") == "adapter":
                adapter = float(group["lr"])
            if group.get("name") == "backbone_late":
                backbone = float(group["lr"])
        return adapter, backbone

    def write_freeze_check(self) -> None:
        payload: dict[str, Any] = {"current_stage": self.current_stage, "stages": {}}
        for stage in ("stage1", "stage2"):
            adapter_prefixes = ("chirp_encoder.", "adapter_generator.")
            late_prefixes = ("bottleneck.", "tcn.", "dec3.", "dec2.")
            trainable = []
            frozen = []
            for name, param in self.model.named_parameters():
                should_train = name.startswith(adapter_prefixes) or (stage == "stage2" and name.startswith(late_prefixes))
                (trainable if should_train else frozen).append(name)
            payload["stages"][stage] = {
                "trainable_param_names": trainable,
                "frozen_param_count": sum(
                    self.model.state_dict()[name].numel()
                    for name in self.model.state_dict()
                    if name not in trainable and self.model.state_dict()[name].is_floating_point()
                ),
                "trainable_param_count": sum(param.numel() for name, param in self.model.named_parameters() if name in trainable),
                "trainable_prefix_policy": (
                    "chirp_encoder + adapter_generator only"
                    if stage == "stage1"
                    else "chirp_encoder + adapter_generator + bottleneck + tcn + dec3 + dec2"
                ),
            }
        self.paths["freeze_check"].write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def write_split_check(self) -> None:
        cases = {
            split: {self.manifest_rows[sid].get("case_id", sid) for sid in sample_ids}
            for split, sample_ids in self.selection.sample_ids.items()
        }
        payload = {
            "split_file": self.cfg["dataset"]["split_file"],
            "test_scene_id": self.split_payload.get("test_scene_id"),
            "val_scene_id": self.split_payload.get("val_scene_id"),
            "train_scenes_actual": self.split_scene_list("train"),
            "val_scenes_actual": self.split_scene_list("val"),
            "test_scenes_actual": self.split_scene_list("test"),
            "train_sample_count": len(self.selection.sample_ids["train"]),
            "val_sample_count": len(self.selection.sample_ids["val"]),
            "test_sample_count": len(self.selection.sample_ids["test"]),
            "skipped_counts": self.selection.skipped_counts,
            "skipped_sample_ids": self.selection.skipped_sample_ids,
            "test_scene_in_train": bool(set(self.split_scene_list("test")) & set(self.split_scene_list("train"))),
            "case_leakage": {
                "train_val": sorted(cases["train"] & cases["val"]),
                "train_test": sorted(cases["train"] & cases["test"]),
                "val_test": sorted(cases["val"] & cases["test"]),
            },
            "chirp_condition": "scene_level_fingerprint_only",
            "use_approx_channel": bool(self.cfg["chirp"].get("use_approx_channel", False)),
        }
        self.paths["split_check"].write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def write_debug_shapes(self) -> None:
        loader = self.make_loader("train", shuffle=False)
        batch = next(iter(loader))
        x = batch["audio_input"].to(self.device)
        chirp = batch["chirp_feature"].to(self.device)
        target = batch["target"].to(self.device)
        self.model.eval()
        with torch.no_grad():
            restored, debug = self.model(x, chirp, return_debug=True)
            losses = self.criterion(restored, target)
        lines = [
            "H1_RestoreNet_v2_ChirpAdapter debug shapes",
            f"audio_input shape = {tuple(x.shape)}",
            f"chirp_feature shape = {tuple(chirp.shape)}",
            f"target shape = {tuple(target.shape)}",
            f"restored shape = {tuple(restored.shape)}",
            f"loss_total = {float(losses['total'].detach().cpu()):.8f}",
            f"adapter_locations = {self.cfg.get('model', {}).get('adapter', {}).get('locations')}",
            f"original_v2_checkpoint = {self.infer_original_v2_checkpoint()}",
            "CH2 is target only; not used as model input.",
            "",
        ]
        for key, value in debug.items():
            lines.append(f"{key}: {value}")
        self.paths["debug_shapes"].write_text("\n".join(lines) + "\n", encoding="utf-8")

    def write_adapter_init_check(self) -> None:
        loader = self.make_loader("train", shuffle=False)
        batch = next(iter(loader))
        x = batch["audio_input"].to(self.device)
        chirp = batch["chirp_feature"].to(self.device)
        self.model.eval()
        self.original_model.eval()
        with torch.no_grad():
            adapter_out = self.model(x, chirp)
            original_out = self.original_model(x)
            diff = adapter_out - original_out
        payload = {
            "status": "ok" if float(diff.abs().max().detach().cpu()) < 1e-6 else "needs_review",
            "max_abs_diff": float(diff.abs().max().detach().cpu()),
            "mean_abs_diff": float(diff.abs().mean().detach().cpu()),
            "adapter_zero_init": bool(self.cfg.get("model", {}).get("adapter", {}).get("zero_init", True)),
            "gamma_scale": float(self.cfg.get("model", {}).get("adapter", {}).get("gamma_scale", 0.1)),
            "beta_scale": float(self.cfg.get("model", {}).get("adapter", {}).get("beta_scale", 0.1)),
            "original_v2_checkpoint": str(self.infer_original_v2_checkpoint()),
        }
        self.paths["adapter_init_check"].write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def aggregate_adapter_debug(self, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            grouped[str(row.get("layer_name", ""))].append(row)
        out = []
        for layer, layer_rows in sorted(grouped.items()):
            record = {"layer_name": layer}
            for key in ADAPTER_STAT_FIELDS:
                if key in {"epoch", "stage", "split", "layer_name"}:
                    continue
                values = []
                for row in layer_rows:
                    try:
                        value = float(row.get(key, float("nan")))
                    except Exception:
                        value = float("nan")
                    if math.isfinite(value):
                        values.append(value)
                record[key] = float(np.mean(values)) if values else float("nan")
            out.append(record)
        return out

    def run_loss_epoch(self, loader: DataLoader, training: bool) -> tuple[dict[str, float], list[dict[str, Any]]]:
        self.model.train(training)
        totals = {key: 0.0 for key in ("total", "l1", "mrstft", "mel", "spectral_convergence", "si_sdr")}
        count = 0
        stats: list[dict[str, Any]] = []
        grad_clip = float(self.cfg.get("train", {}).get("grad_clip_norm", 5.0))
        for batch_idx, batch in enumerate(loader, start=1):
            x = batch["audio_input"].to(self.device, non_blocking=True)
            chirp = batch["chirp_feature"].to(self.device, non_blocking=True)
            target = batch["target"].to(self.device, non_blocking=True)
            with torch.set_grad_enabled(training):
                restored = self.model(x, chirp)
                losses = self.criterion(restored, target)
                if training:
                    assert self.optimizer is not None
                    self.optimizer.zero_grad(set_to_none=True)
                    losses["total"].backward()
                    if grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(
                            [p for p in self.model.parameters() if p.requires_grad],
                            grad_clip,
                        )
                    self.optimizer.step()
            stats.extend([dict(row) for row in getattr(self.model, "latest_adapter_debug", [])])
            for key in totals:
                totals[key] += float(losses[key].detach().cpu())
            count += 1
            if self.max_batches is not None and batch_idx >= self.max_batches:
                break
        return ({key: value / max(count, 1) for key, value in totals.items()}, self.aggregate_adapter_debug(stats))

    def append_train_log(self, row: dict[str, Any]) -> None:
        for path in (self.paths["train_log"], self.paths["metrics_epoch"], self.paths["loss_components_epoch"]):
            exists = path.exists()
            with path.open("a", encoding="utf-8-sig", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=TRAIN_LOG_FIELDS, extrasaction="ignore")
                if not exists:
                    writer.writeheader()
                writer.writerow(row)

    def append_adapter_stats(self, epoch: int, stage: str, split: str, rows: list[dict[str, Any]]) -> None:
        exists = self.paths["adapter_stats_epoch"].exists()
        with self.paths["adapter_stats_epoch"].open("a", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=ADAPTER_STAT_FIELDS, extrasaction="ignore")
            if not exists:
                writer.writeheader()
            for row in rows:
                writer.writerow({"epoch": epoch, "stage": stage, "split": split, **row})

    def train(self) -> None:
        self.write_split_check()
        self.set_train_stage("stage1")
        self.write_debug_shapes()
        self.write_adapter_init_check()
        train_loader = self.make_loader("train", shuffle=True)
        val_loader = self.make_loader("val", shuffle=False)
        max_epochs = int(self.cfg.get("train", {}).get("max_epochs", 100))
        stage1_epochs = int(self.cfg.get("train", {}).get("stage1_epochs", 40))
        stage2_epochs = int(self.cfg.get("train", {}).get("stage2_epochs", max(0, max_epochs - stage1_epochs)))
        if stage1_epochs + stage2_epochs > 0:
            max_epochs = min(max_epochs, stage1_epochs + stage2_epochs)
        stopper = EarlyStopping(int(self.cfg.get("train", {}).get("early_stopping_patience", 25)))
        last_stage = ""
        for epoch in range(1, max_epochs + 1):
            stage = "stage1" if epoch <= stage1_epochs else "stage2"
            if stage != last_stage and stage == "stage2":
                stopper = EarlyStopping(int(self.cfg.get("train", {}).get("early_stopping_patience", 25)))
            last_stage = stage
            self.set_train_stage(stage)
            train_loss, train_stats = self.run_loss_epoch(train_loader, training=True)
            with torch.no_grad():
                val_loss, val_stats = self.run_loss_epoch(val_loader, training=False)
            improved = stopper.update(val_loss["total"], epoch)
            if self.scheduler is not None:
                self.scheduler.step(val_loss["total"])
            extra = {
                "config": self.cfg,
                "scheduler_state": self.scheduler.state_dict() if self.scheduler else None,
                "stage": stage,
                "original_v2_checkpoint": str(self.infer_original_v2_checkpoint()),
            }
            assert self.optimizer is not None
            if improved:
                save_checkpoint(self.paths["best"], self.model, self.optimizer, epoch, stopper.best_epoch, stopper.best, extra)
            save_checkpoint(self.paths["last"], self.model, self.optimizer, epoch, stopper.best_epoch, stopper.best, extra)
            lr_adapter, lr_backbone = self.current_lrs()
            row = {
                "epoch": epoch,
                "stage": stage,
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
                "lr_adapter": lr_adapter,
                "lr_backbone": lr_backbone,
                "best_val": stopper.best,
            }
            self.epoch_rows.append(row)
            self.append_train_log(row)
            self.append_adapter_stats(epoch, stage, "train", train_stats)
            self.append_adapter_stats(epoch, stage, "val", val_stats)
            print(
                f"epoch={epoch} stage={stage} train_total={train_loss['total']:.6f} "
                f"val_total={val_loss['total']:.6f} lr_adapter={lr_adapter:.8f} "
                f"lr_backbone={lr_backbone:.8f} best={stopper.best:.6f}"
            )
            if stopper.should_stop and (stage == "stage2" or stage2_epochs == 0):
                print(f"Early stopping at epoch {epoch}; best epoch {stopper.best_epoch}.")
                break

    def load_epoch_rows(self) -> None:
        if self.epoch_rows or not self.paths["train_log"].exists():
            return
        with self.paths["train_log"].open("r", encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                parsed: dict[str, Any] = {"epoch": int(row["epoch"]), "stage": row.get("stage", "")}
                for key in TRAIN_LOG_FIELDS:
                    if key in {"epoch", "stage"}:
                        continue
                    parsed[key] = float(row[key]) if row.get(key) not in {None, ""} else float("nan")
                self.epoch_rows.append(parsed)

    def load_best_or_checkpoint(self) -> None:
        checkpoint = Path(self.checkpoint) if self.checkpoint else self.paths["best"]
        if not checkpoint.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
        load_checkpoint(checkpoint, self.model, None, self.device)

    @torch.no_grad()
    def predict_adapter(self, x: np.ndarray, scene_id: str) -> np.ndarray:
        self.model.eval()
        chirp = np.load(self.chirp_feature_map[scene_id]).astype(np.float32)
        x_t = torch.from_numpy(x[None].astype(np.float32)).to(self.device)
        chirp_t = torch.from_numpy(chirp[None]).to(self.device)
        restored = self.model(x_t, chirp_t)
        return restored.squeeze().detach().cpu().numpy().astype(np.float32)

    @torch.no_grad()
    def predict_original(self, x: np.ndarray) -> np.ndarray:
        self.original_model.eval()
        x_t = torch.from_numpy(x[None].astype(np.float32)).to(self.device)
        restored = self.original_model(x_t)
        return restored.squeeze().detach().cpu().numpy().astype(np.float32)

    @torch.no_grad()
    def predict_old(self, x: np.ndarray) -> np.ndarray:
        self.old_model.eval()
        tensor = torch.from_numpy(x[None].astype(np.float32)).to(self.device)
        restored = restore_from_residual(tensor, self.old_model(tensor))
        return restored.squeeze().detach().cpu().numpy().astype(np.float32)

    def stable_prediction(self, sample_id: str, length: int) -> np.ndarray | None:
        root = self.stable_experiment_root()
        if root is None:
            return None
        candidates = [
            root / "predictions" / "wav" / "H1_RestoreNet_v2_stable" / f"{sample_id}_H1_RestoreNet_v2_stable.wav",
            root / "predictions" / "wav" / "H1_RestoreNet_v2" / f"{sample_id}_H1_RestoreNet_v2.wav",
        ]
        for path in candidates:
            if path.exists():
                _, audio = read_wav_float(path)
                return slice_or_pad(audio, 0, length)
        return None

    def sample_arrays(self, row: dict[str, str], include_stable: bool = True) -> dict[str, np.ndarray]:
        x = np.load(row["input_path"]).astype(np.float32)
        target = np.load(row["target_path"]).astype(np.float32)
        target_1d = target[0] if target.ndim == 2 else target
        length = len(target_1d)
        arrays = {
            "target_mic_ref": slice_or_pad(target_1d, 0, length),
            "H1_mag": slice_or_pad(x[2], 0, length),
            "Hilbert": slice_or_pad(hilbert_for_sample(self.cfg, row, self.voice_rows, length), 0, length),
            "Old_H1_UNet_Baseline": slice_or_pad(self.predict_old(x), 0, length),
            "H1_RestoreNet_v2_original": slice_or_pad(self.predict_original(x), 0, length),
            "H1_RestoreNet_v2_ChirpAdapter": slice_or_pad(self.predict_adapter(x, row["scene_id"]), 0, length),
        }
        stable = self.stable_prediction(row.get("sample_id", ""), length) if include_stable else None
        if stable is not None:
            arrays["H1_RestoreNet_v2_stable"] = stable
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
        save_predictions = split == "test" and bool(self.cfg.get("eval", {}).get("save_predictions", True))
        if self.max_eval_samples is not None:
            sample_ids = sample_ids[: self.max_eval_samples]
        rows: list[dict[str, Any]] = []
        for sample_id in sample_ids:
            manifest_row = dict(self.manifest_rows[sample_id])
            manifest_row["sample_id"] = sample_id
            arrays = self.sample_arrays(manifest_row, include_stable=(split == "test"))
            wav_paths = self.save_prediction_wavs(sample_id, arrays) if save_predictions else {}
            methods = [method for method in METHODS if method in arrays]
            for method in methods:
                metrics = metric_bundle(arrays[method], arrays["target_mic_ref"], sample_rate)
                rows.append(
                    {
                        "sample_id": sample_id,
                        "case_id": manifest_row.get("case_id", ""),
                        "scene_id": manifest_row.get("scene_id", ""),
                        "speaker_id": manifest_row.get("speaker_id", ""),
                        "method": method,
                        "wav_path": wav_paths.get(method, ""),
                        **metrics,
                    }
                )
        return rows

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
        test_rows = split_metric_rows.get("test", [])
        comparison = aggregate_by_keys(test_rows, ["method"])
        write_csv(self.paths["metrics_by_split"], by_split, ["split", "method", "count", *METRIC_FIELDS])
        write_csv(self.paths["metrics_by_split_scene"], by_split_scene, ["split", "scene_id", "method", "count", *METRIC_FIELDS])
        write_csv(self.paths["metrics_by_split_speaker"], by_split_speaker, ["split", "speaker_id", "method", "count", *METRIC_FIELDS])
        write_csv(self.paths["baseline_comparison"], comparison, ["method", "count", *METRIC_FIELDS])
        write_csv(self.paths["chirp_adapter_vs_all_methods"], comparison, ["method", "count", *METRIC_FIELDS])
        return {"by_split": by_split, "by_split_scene": by_split_scene, "by_split_speaker": by_split_speaker, "comparison": comparison}

    def write_pair_comparison(self, test_rows: list[dict[str, Any]], reference_method: str, path: Path) -> list[dict[str, Any]]:
        by_method: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
        for row in test_rows:
            by_method[row["method"]][row["sample_id"]] = row
        adapter = by_method.get("H1_RestoreNet_v2_ChirpAdapter", {})
        reference = by_method.get(reference_method, {})
        rows = []
        for sample_id in sorted(set(adapter) & set(reference)):
            a = adapter[sample_id]
            r = reference[sample_id]
            out = {
                "sample_id": sample_id,
                "case_id": a.get("case_id", ""),
                "scene_id": a.get("scene_id", ""),
                "speaker_id": a.get("speaker_id", ""),
                "reference_method": reference_method,
            }
            for metric in METRIC_FIELDS:
                ref_value = float(r.get(metric, float("nan")))
                adapter_value = float(a.get(metric, float("nan")))
                delta = adapter_value - ref_value
                improved = delta > 0 if metric_higher_is_better(metric) else delta < 0
                out[f"reference_{metric}"] = ref_value
                out[f"adapter_{metric}"] = adapter_value
                out[f"adapter_minus_reference_{metric}"] = delta
                out[f"{metric}_improved"] = str(bool(improved)).lower()
            rows.append(out)
        fields = ["sample_id", "case_id", "scene_id", "speaker_id", "reference_method"]
        for metric in METRIC_FIELDS:
            fields.extend(
                [
                    f"reference_{metric}",
                    f"adapter_{metric}",
                    f"adapter_minus_reference_{metric}",
                    f"{metric}_improved",
                ]
            )
        write_csv(path, rows, fields)
        return rows

    def write_comparison_outputs(self, test_rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
        return {
            "old": self.write_pair_comparison(test_rows, "Old_H1_UNet_Baseline", self.paths["chirp_adapter_vs_old_unet"]),
            "original": self.write_pair_comparison(test_rows, "H1_RestoreNet_v2_original", self.paths["chirp_adapter_vs_original_v2"]),
            "stable": self.write_pair_comparison(test_rows, "H1_RestoreNet_v2_stable", self.paths["chirp_adapter_vs_stable_v2"]),
        }

    def write_chirp_embedding_stats(self) -> None:
        rows = []
        self.model.eval()
        with torch.no_grad():
            for split in ("train", "val", "test"):
                for scene_id in self.split_scene_list(split):
                    arr = np.load(self.chirp_feature_map[scene_id]).astype(np.float32)
                    tensor = torch.from_numpy(arr[None]).to(self.device)
                    z = self.model.chirp_encoder(tensor).detach().cpu().numpy().reshape(-1)
                    rows.append(
                        {
                            "split": split,
                            "scene_id": scene_id,
                            "embedding_dim": len(z),
                            "embedding_mean": float(np.mean(z)),
                            "embedding_std": float(np.std(z)),
                            "embedding_min": float(np.min(z)),
                            "embedding_max": float(np.max(z)),
                            "embedding_l2": float(np.linalg.norm(z)),
                        }
                    )
        write_csv(
            self.paths["chirp_embedding_stats"],
            rows,
            ["split", "scene_id", "embedding_dim", "embedding_mean", "embedding_std", "embedding_min", "embedding_max", "embedding_l2"],
        )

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
        pair_rows = self.write_comparison_outputs(split_metric_rows.get("test", []))
        self.write_chirp_embedding_stats()
        if self.save_visuals and bool(self.cfg.get("visualization", {}).get("enabled", True)):
            self.make_visuals(split_metric_rows.get("test", []))
            self.make_example_outputs(split_metric_rows.get("test", []))
        self.write_report(split_metric_rows, summaries, pair_rows)

    def make_visuals(self, test_rows: list[dict[str, Any]]) -> None:
        self.paths["visual_summary"].mkdir(parents=True, exist_ok=True)
        self.plot_loss_curve(self.paths["visual_summary"] / "loss_curve.png")
        self.plot_method_metric_bars(
            test_rows,
            self.paths["visual_summary"] / "adapter_vs_original_v2_metrics.png",
            ["H1_RestoreNet_v2_original", "H1_RestoreNet_v2_ChirpAdapter"],
            "ChirpAdapter vs original V2",
        )
        self.plot_method_metric_bars(
            test_rows,
            self.paths["visual_summary"] / "adapter_vs_old_unet_metrics.png",
            ["Old_H1_UNet_Baseline", "H1_RestoreNet_v2_ChirpAdapter"],
            "ChirpAdapter vs old U-Net",
        )
        self.plot_method_metric_bars(
            test_rows,
            self.paths["visual_summary"] / "all_method_metrics.png",
            [method for method in METHODS if any(row["method"] == method for row in test_rows)],
            "All methods on test scene",
        )
        self.plot_chirp_features()

    def plot_loss_curve(self, path: Path) -> None:
        if not self.epoch_rows:
            return
        fig, ax = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
        ax.plot([r["epoch"] for r in self.epoch_rows], [r["train_total"] for r in self.epoch_rows], label="train")
        ax.plot([r["epoch"] for r in self.epoch_rows], [r["val_total"] for r in self.epoch_rows], label="val")
        ax.axvline(float(self.cfg.get("train", {}).get("stage1_epochs", 40)) + 0.5, color="black", linewidth=0.8, linestyle="--")
        ax.set_xlabel("epoch")
        ax.set_ylabel("loss")
        ax.set_title("ChirpAdapter loss")
        ax.legend()
        fig.savefig(path, dpi=150)
        plt.close(fig)

    def plot_method_metric_bars(self, rows: list[dict[str, Any]], path: Path, methods: list[str], title: str) -> None:
        metrics = ["mel_cosine", "corr_envelope", "lsd", "si_sdr", "waveform_l1"]
        x = np.arange(len(metrics))
        width = 0.8 / max(len(methods), 1)
        fig, ax = plt.subplots(figsize=(10, 5), constrained_layout=True)
        for idx, method in enumerate(methods):
            values = [finite_mean([r for r in rows if r["method"] == method], metric) for metric in metrics]
            ax.bar(x + (idx - (len(methods) - 1) / 2) * width, values, width, label=method)
        ax.set_xticks(x)
        ax.set_xticklabels(metrics, rotation=20)
        ax.set_title(title)
        ax.legend(fontsize=8)
        fig.savefig(path, dpi=150)
        plt.close(fig)

    def plot_chirp_features(self) -> None:
        path = self.paths["visual_chirp"] / "chirp_features_by_split.png"
        fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True, constrained_layout=True)
        colors = {"train": "#5f7fb3", "val": "#7b9b5f", "test": "#b86155"}
        for split in ("train", "val", "test"):
            for scene_id in self.split_scene_list(split):
                arr = np.load(self.chirp_feature_map[scene_id])
                axes[0].plot(arr[0], alpha=0.65, color=colors[split], label=f"{split}: {scene_id}")
                axes[1].plot(arr[1], alpha=0.65, color=colors[split])
        axes[0].set_ylabel("norm log mag")
        axes[1].set_ylabel("group delay")
        axes[1].set_xlabel("bin")
        axes[0].set_title("Scene chirp fingerprints used by ChirpAdapter")
        axes[0].legend(fontsize=7, loc="best")
        fig.savefig(path, dpi=150)
        plt.close(fig)

    def make_example_outputs(self, test_rows: list[dict[str, Any]]) -> None:
        by_method = defaultdict(dict)
        for row in test_rows:
            by_method[row["method"]][row["sample_id"]] = row
        adapter = by_method.get("H1_RestoreNet_v2_ChirpAdapter", {})
        original = by_method.get("H1_RestoreNet_v2_original", {})
        if not adapter:
            return
        candidates = []
        for sample_id in sorted(adapter):
            delta = float(adapter[sample_id]["mel_cosine"]) - float(original.get(sample_id, {}).get("mel_cosine", "nan"))
            candidates.append((delta, sample_id))
        selected = [sid for _, sid in sorted(candidates, reverse=True)[:5]]
        selected += [sid for _, sid in sorted(candidates)[:5]]
        selected = list(dict.fromkeys(selected))
        sample_rate = int(self.cfg["dataset"].get("sample_rate", 16000))
        out_rows = []
        for sample_id in selected:
            row = dict(self.manifest_rows[sample_id])
            row["sample_id"] = sample_id
            arrays = self.sample_arrays(row, include_stable=True)
            self.save_prediction_wavs(sample_id, arrays)
            png = self.paths["visual_examples"] / f"{safe_id(sample_id)}_chirp_adapter_comparison.png"
            self.save_example_plot(png, arrays, sample_rate, sample_id)
            out_rows.append(
                {
                    "sample_id": sample_id,
                    "scene_id": row.get("scene_id", ""),
                    "speaker_id": row.get("speaker_id", ""),
                    "comparison_png_path": str(png),
                }
            )
        write_csv(self.paths["visual_examples"] / "selected_examples.csv", out_rows, ["sample_id", "scene_id", "speaker_id", "comparison_png_path"])

    def save_example_plot(self, path: Path, arrays: dict[str, np.ndarray], sample_rate: int, title: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        fig, axes = plt.subplots(4, 2, figsize=(14, 12), constrained_layout=True)
        wave = {
            "target": arrays["target_mic_ref"],
            "Original V2": arrays["H1_RestoreNet_v2_original"],
            "ChirpAdapter": arrays["H1_RestoreNet_v2_ChirpAdapter"],
        }
        if "H1_RestoreNet_v2_stable" in arrays:
            wave["Stable V2"] = arrays["H1_RestoreNet_v2_stable"]
        add_waveform_panel(axes[0, 0], wave, sample_rate)
        add_waveform_panel(axes[1, 0], {"adapter_error": arrays["H1_RestoreNet_v2_ChirpAdapter"] - arrays["target_mic_ref"]}, sample_rate)
        add_waveform_panel(axes[2, 0], {"original_error": arrays["H1_RestoreNet_v2_original"] - arrays["target_mic_ref"]}, sample_rate)
        axes[3, 0].axis("off")
        axes[3, 0].text(0.01, 0.9, title, va="top", fontsize=10)
        add_mel_panel(axes[0, 1], arrays["target_mic_ref"], sample_rate, "target mic_ref")
        add_mel_panel(axes[1, 1], arrays["H1_mag"], sample_rate, "H1_mag")
        add_mel_panel(axes[2, 1], arrays["H1_RestoreNet_v2_original"], sample_rate, "Original V2")
        add_mel_panel(axes[3, 1], arrays["H1_RestoreNet_v2_ChirpAdapter"], sample_rate, "ChirpAdapter")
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

    def comparison_conclusion(self, comparison: list[dict[str, Any]]) -> str:
        by_method = {row["method"]: row for row in comparison}
        adapter = by_method.get("H1_RestoreNet_v2_ChirpAdapter", {})
        old = by_method.get("Old_H1_UNet_Baseline", {})
        original = by_method.get("H1_RestoreNet_v2_original", {})
        stable = by_method.get("H1_RestoreNet_v2_stable", {})
        old_improved = []
        original_not_worse = []
        for metric in METRIC_FIELDS:
            a = float(adapter.get(metric, float("nan")))
            o = float(old.get(metric, float("nan")))
            v = float(original.get(metric, float("nan")))
            if metric_higher_is_better(metric):
                old_improved.append(a > o)
                original_not_worse.append(a >= v - 1e-6)
            else:
                old_improved.append(a < o)
                original_not_worse.append(a <= v + 1e-6)
        mel = float(adapter.get("mel_cosine", float("nan")))
        corr = float(adapter.get("corr_envelope", float("nan")))
        lsd = float(adapter.get("lsd", float("nan")))
        sisdr = float(adapter.get("si_sdr", float("nan")))
        l1 = float(adapter.get("waveform_l1", float("nan")))
        threshold_hit = (
            math.isfinite(mel)
            and mel >= 0.83
            and corr >= 0.79
            and lsd <= 11.5
            and sisdr >= -5
            and l1 <= 0.038
        )
        stable_note = "stable V2 指标存在，可作为参考。" if stable else "本轮未找到 stable V2 test wav，stable 对比为空。"
        return "\n".join(
            [
                f"- 相对旧 H1 U-Net：ChirpAdapter 在 {sum(old_improved)} / {len(old_improved)} 个核心指标上更好。",
                f"- 相对 original V2：ChirpAdapter 在 {sum(original_not_worse)} / {len(original_not_worse)} 个核心指标上没有变差。",
                f"- 25cm 目标阈值检查：{'达到建议阈值' if threshold_hit else '未完全达到建议阈值'}。",
                f"- {stable_note}",
                "- filtered ASR/WER/CER 建议在本报告生成后运行，作为辅助文本一致性检查，不参与训练 loss。",
            ]
        )

    def write_report(
        self,
        split_metric_rows: dict[str, list[dict[str, Any]]],
        summaries: dict[str, list[dict[str, Any]]],
        pair_rows: dict[str, list[dict[str, Any]]],
    ) -> None:
        checkpoint = torch.load(self.paths["best"], map_location="cpu") if self.paths["best"].exists() else {}
        best_epoch = checkpoint.get("best_epoch", checkpoint.get("epoch", "NaN"))
        best_val = checkpoint.get("best_val", float("nan"))
        usage = split_usage_summary(self.manifest_rows, self.selection)
        comparison = summaries.get("comparison", [])
        report = f"""# H1_RestoreNet_v2_ChirpAdapter LOSO 实验报告

## 1. 实验概况

| 项目 | 内容 |
| --- | --- |
| 报告时间 | {now_text()} |
| 实验名称 | `{self.cfg['experiment']['name']}` |
| test scene | `{self.split_payload.get('test_scene_id', '')}` |
| train scenes | {", ".join(self.split_scene_list("train"))} |
| val scene | {", ".join(self.split_scene_list("val"))} |
| train/val/test 样本数 | {usage["train_samples"]} / {usage["val_samples"]} / {usage["test_samples"]} |
| original V2 checkpoint | `{self.infer_original_v2_checkpoint()}` |
| stable V2 用途 | 仅对比，不作为 backbone |
| chirp feature manifest | `{self.cfg['chirp']['feature_manifest']}` |
| chirp feature shape | {list(self.expected_chirp_shape)} |
| use approx_channel | {bool(self.cfg['chirp'].get('use_approx_channel', False))} |
| best epoch | {best_epoch} |
| best val loss | {fmt(best_val, 6)} |
| 参数量 trainable 当前状态 | {count_parameters(self.model)} |

## 2. 结构说明

本实验不重建数据集，不重新预处理 voice/chirp CSV。模型使用 original `H1_RestoreNet_v2` checkpoint 初始化 backbone，只训练 scene-level chirp fingerprint 驱动的轻量 adapter。

Adapter 注入位置固定为 `tcn_bottleneck`、`dec3`、`dec2`。调制公式为：

`F_out = F * (1 + gamma_scale * tanh(gamma_raw)) + beta_scale * tanh(beta_raw)`

最后一层零初始化，因此训练开始前 ChirpAdapter 与 original V2 输出应当接近完全一致。检查文件：`{self.paths['adapter_init_check']}`。

## 3. Train / Val / Test 总体指标

{self.metric_table(summaries.get("by_split", []), ["split", "method"])}

## 4. Test Scene 方法对比

{self.metric_table(comparison, ["method"])}

## 5. Adapter 相对参考模型的样本级对比

| 对比文件 | 样本数 |
| --- | --- |
| `{self.paths['chirp_adapter_vs_old_unet']}` | {len(pair_rows.get("old", []))} |
| `{self.paths['chirp_adapter_vs_original_v2']}` | {len(pair_rows.get("original", []))} |
| `{self.paths['chirp_adapter_vs_stable_v2']}` | {len(pair_rows.get("stable", []))} |
| `{self.paths['chirp_adapter_vs_all_methods']}` | {len(comparison)} |

## 6. 训练与适配器日志

- debug shapes: `{self.paths['debug_shapes']}`
- freeze check: `{self.paths['freeze_check']}`
- adapter init check: `{self.paths['adapter_init_check']}`
- chirp feature check: `{self.paths['chirp_feature_check']}`
- adapter stats per epoch: `{self.paths['adapter_stats_epoch']}`
- chirp embedding stats: `{self.paths['chirp_embedding_stats']}`
- loss components: `{self.paths['loss_components_epoch']}`

## 7. 训练可用性初步判断

{self.comparison_conclusion(comparison)}

## 8. 输出说明

当前实验目录已经保存 test split 的 `target_mic_ref`、`H1_mag`、`Hilbert`、`Old_H1_UNet_Baseline`、`H1_RestoreNet_v2_original`、`H1_RestoreNet_v2_stable` 和 `H1_RestoreNet_v2_ChirpAdapter` wav，便于统一试听和 filtered ASR 评估。
"""
        write_text(self.paths["report"], report)

    def run(self) -> None:
        if not self.eval_only:
            self.train()
        self.evaluate_and_report()
