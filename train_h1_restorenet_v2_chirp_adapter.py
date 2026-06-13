from __future__ import annotations

import argparse
from pathlib import Path

from src.training.restorenet_v2_chirp_adapter_trainer import H1RestoreNetV2ChirpAdapterTrainer
from src.utils.path_utils import load_yaml_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train H1_RestoreNet_v2_ChirpAdapter LOSO restoration model.")
    parser.add_argument("--config", default="config/h1_restorenet_v2_chirp_adapter_loso.yaml")
    parser.add_argument("--split", required=True)
    parser.add_argument("--experiment-name", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--stage1-epochs", type=int, default=None)
    parser.add_argument("--stage2-epochs", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--save-visuals", action="store_true")
    parser.add_argument("--overwrite-output", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--eval-splits", default=None)
    parser.add_argument("--max-eval-samples", type=int, default=None)
    return parser.parse_args()


def parse_eval_splits(value: str | None) -> list[str] | None:
    if not value:
        return None
    return [part.strip() for part in value.split(",") if part.strip()]


def main() -> None:
    args = parse_args()
    cfg = load_yaml_config(Path(args.config))
    cfg.setdefault("experiment", {})["name"] = args.experiment_name
    cfg.setdefault("experiment", {})["output_dir"] = args.output_dir
    cfg.setdefault("dataset", {})["split_file"] = args.split
    if args.seed is not None:
        cfg.setdefault("train", {})["seed"] = args.seed
    save_visuals = args.save_visuals or bool(cfg.get("visualization", {}).get("enabled", True))
    trainer = H1RestoreNetV2ChirpAdapterTrainer(
        cfg,
        split_override=args.split,
        batch_size_override=args.batch_size,
        epochs_override=args.epochs,
        stage1_epochs_override=args.stage1_epochs,
        stage2_epochs_override=args.stage2_epochs,
        device_override=args.device,
        seed_override=args.seed,
        save_visuals=save_visuals,
        overwrite_output=True if args.overwrite_output else None,
        eval_only=args.eval_only,
        checkpoint=args.checkpoint,
        max_batches=args.max_batches,
        eval_splits=parse_eval_splits(args.eval_splits),
        max_eval_samples=args.max_eval_samples,
    )
    trainer.run()
    print(f"best checkpoint: {trainer.paths['best']}")
    print(f"report: {trainer.paths['report']}")


if __name__ == "__main__":
    main()
