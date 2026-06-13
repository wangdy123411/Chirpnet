from __future__ import annotations

import argparse
from pathlib import Path

from src.training.chirp_concat_trainer import H1ChirpConcatTrainer
from src.utils.path_utils import load_yaml_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train H1 U-Net with scene-level chirp fingerprint concat.")
    parser.add_argument("--config", default="config/h1_chirp_concat_loso.yaml", help="Training config YAML.")
    parser.add_argument("--split", required=True, help="LOSO split JSON path.")
    parser.add_argument("--experiment-name", required=True, help="Experiment name.")
    parser.add_argument("--output-dir", required=True, help="Experiment output directory.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size.")
    parser.add_argument("--epochs", type=int, default=None, help="Override max epochs.")
    parser.add_argument("--lr", type=float, default=None, help="Override learning rate.")
    parser.add_argument("--device", default=None, help="Override device.")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed.")
    parser.add_argument("--eval-only", action="store_true", help="Only evaluate checkpoint.")
    parser.add_argument("--checkpoint", default=None, help="Checkpoint for eval-only.")
    parser.add_argument("--eval-splits", default=None, help="Comma-separated splits to evaluate.")
    parser.add_argument("--save-visuals", action="store_true", help="Save visualizations.")
    parser.add_argument("--overwrite-output", action="store_true", help="Overwrite experiment directory.")
    parser.add_argument("--max-batches", type=int, default=None, help="Debug: limit train/val batches per epoch.")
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
    trainer = H1ChirpConcatTrainer(
        cfg,
        split_override=args.split,
        batch_size_override=args.batch_size,
        epochs_override=args.epochs,
        lr_override=args.lr,
        device_override=args.device,
        save_visuals=save_visuals,
        overwrite_output=True if args.overwrite_output else None,
        eval_splits=parse_eval_splits(args.eval_splits),
        eval_only=args.eval_only,
        checkpoint=args.checkpoint,
        max_batches=args.max_batches,
    )
    trainer.run()
    print(f"best checkpoint: {trainer.paths['best']}")
    print(f"report: {trainer.paths['report']}")


if __name__ == "__main__":
    main()
