from __future__ import annotations

import argparse
from pathlib import Path

from src.training.oracle_scene_film_trainer import H1OracleSceneFiLMTrainer
from src.utils.path_utils import load_yaml_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train closed-set Oracle Scene Embedding FiLM for H1 U-Net.")
    parser.add_argument("--config", default="config/h1_oracle_scene_film_closed_set.yaml", help="Training config YAML.")
    parser.add_argument("--split", default=None, help="Override split JSON path.")
    parser.add_argument("--experiment-name", default=None, help="Experiment name.")
    parser.add_argument("--output-dir", default=None, help="Experiment output directory.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size.")
    parser.add_argument("--epochs", type=int, default=None, help="Override max epochs.")
    parser.add_argument("--lr", type=float, default=None, help="Override learning rate.")
    parser.add_argument("--device", default=None, help="Override device.")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed.")
    parser.add_argument("--mode", choices=["from_scratch", "finetune"], default="from_scratch", help="Training mode.")
    parser.add_argument("--baseline-checkpoint", default=None, help="No-chirp baseline checkpoint for finetune or fallback metrics.")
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
    if args.experiment_name:
        cfg.setdefault("experiment", {})["name"] = args.experiment_name
    if args.output_dir:
        cfg.setdefault("experiment", {})["output_dir"] = args.output_dir
    if args.split:
        cfg.setdefault("dataset", {})["split_file"] = args.split
    if args.seed is not None:
        cfg.setdefault("train", {})["seed"] = args.seed
    save_visuals = args.save_visuals or bool(cfg.get("visualization", {}).get("enabled", True))
    trainer = H1OracleSceneFiLMTrainer(
        cfg,
        split_override=args.split,
        batch_size_override=args.batch_size,
        epochs_override=args.epochs,
        lr_override=args.lr,
        device_override=args.device,
        seed_override=args.seed,
        mode=args.mode,
        baseline_checkpoint=args.baseline_checkpoint,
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
