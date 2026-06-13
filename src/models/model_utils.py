from __future__ import annotations

import torch
import torch.nn as nn

from .h1_unet import H1UNetBaseline
from .h1_unet_chirp_concat import H1UNetChirpConcat
from .h1_unet_chirp_film import H1UNetChirpFiLM
from .h1_unet_oracle_scene_film import H1UNetOracleSceneFiLM
from .h1_restorenet_v2 import H1RestoreNetV2
from .h1_restorenet_v2_chirp_adapter import H1RestoreNetV2ChirpAdapter


def build_model(cfg: dict) -> nn.Module:
    model_cfg = cfg.get("model", {})
    name = model_cfg.get("name", "H1UNetBaseline")
    if name == "H1UNetBaseline":
        return H1UNetBaseline(
            input_channels=int(cfg["dataset"].get("input_channels", 3)),
            base_channels=int(model_cfg.get("base_channels", 32)),
            bottleneck_channels=int(model_cfg.get("bottleneck_channels", 256)),
        )
    if name == "H1UNetChirpConcat":
        return H1UNetChirpConcat(
            audio_input_channels=int(model_cfg.get("audio_input_channels", cfg["dataset"].get("input_channels", 3))),
            chirp_input_channels=int(model_cfg.get("chirp_input_channels", 2)),
            chirp_embedding_dim=int(model_cfg.get("chirp_embedding_dim", 64)),
            base_channels=int(model_cfg.get("base_channels", 32)),
            bottleneck_channels=int(model_cfg.get("bottleneck_channels", 256)),
        )
    if name == "H1UNetChirpFiLM":
        return H1UNetChirpFiLM(
            audio_input_channels=int(model_cfg.get("audio_input_channels", cfg["dataset"].get("input_channels", 3))),
            chirp_input_channels=int(model_cfg.get("chirp_input_channels", 2)),
            chirp_embedding_dim=int(model_cfg.get("chirp_embedding_dim", 128)),
            base_channels=int(model_cfg.get("base_channels", 32)),
            bottleneck_channels=int(model_cfg.get("bottleneck_channels", 256)),
            film=dict(model_cfg.get("film", {})),
        )
    if name == "H1UNetOracleSceneFiLM":
        condition_cfg = cfg.get("condition", {})
        return H1UNetOracleSceneFiLM(
            audio_input_channels=int(model_cfg.get("audio_input_channels", cfg["dataset"].get("input_channels", 3))),
            num_scenes=int(condition_cfg.get("num_scenes", 8)),
            scene_embedding_dim=int(condition_cfg.get("scene_embedding_dim", 128)),
            base_channels=int(model_cfg.get("base_channels", 32)),
            bottleneck_channels=int(model_cfg.get("bottleneck_channels", 256)),
            film=dict(model_cfg.get("film", {})),
        )
    if name == "H1RestoreNetV2":
        return H1RestoreNetV2(
            input_channels=int(model_cfg.get("input_channels", cfg["dataset"].get("input_channels", 3))),
            output_channels=int(model_cfg.get("output_channels", cfg["dataset"].get("target_channels", 1))),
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
    if name == "H1RestoreNetV2ChirpAdapter":
        adapter_cfg = model_cfg.get("adapter", {})
        return H1RestoreNetV2ChirpAdapter(
            input_channels=int(model_cfg.get("input_channels", cfg["dataset"].get("input_channels", 3))),
            output_channels=int(model_cfg.get("output_channels", cfg["dataset"].get("target_channels", 1))),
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
            chirp_input_channels=int(adapter_cfg.get("chirp_input_channels", 2)),
            chirp_embedding_dim=int(adapter_cfg.get("chirp_embedding_dim", 128)),
            adapter_hidden_dim=int(adapter_cfg.get("adapter_hidden_dim", 128)),
            adapter_locations=list(adapter_cfg.get("locations", ["tcn_bottleneck", "dec3", "dec2"])),
            gamma_scale=float(adapter_cfg.get("gamma_scale", 0.1)),
            beta_scale=float(adapter_cfg.get("beta_scale", 0.1)),
            zero_init=bool(adapter_cfg.get("zero_init", True)),
        )
    raise ValueError(f"Unsupported model: {name}")


def count_parameters(model: nn.Module) -> int:
    return sum(param.numel() for param in model.parameters() if param.requires_grad)


def choose_device(requested: str) -> torch.device:
    if requested == "cuda" and not torch.cuda.is_available():
        print("CUDA requested but unavailable; using CPU. If GPU memory is tight, try batch_size=2.")
        return torch.device("cpu")
    return torch.device(requested)
