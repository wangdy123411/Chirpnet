from __future__ import annotations

import argparse
from pathlib import Path

from src.training.trainer import H1BaselineTrainer
from src.utils.path_utils import load_yaml_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train or evaluate the no-chirp H1 U-Net baseline.")
    parser.add_argument("--config", default="config/h1_baseline_debug.yaml", help="Training config YAML.")
    parser.add_argument("--split", default=None, help="Override split JSON path.")
    parser.add_argument("--experiment-name", default=None, help="Override experiment name.")
    parser.add_argument("--output-dir", default=None, help="Override experiment output directory.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size.")
    parser.add_argument("--epochs", type=int, default=None, help="Override max epochs.")
    parser.add_argument("--lr", type=float, default=None, help="Override learning rate.")
    parser.add_argument("--device", default=None, help="Override device, e.g. cuda or cpu.")
    parser.add_argument("--resume", default=None, help="Resume training from checkpoint.")
    parser.add_argument("--eval-only", action="store_true", help="Only evaluate a checkpoint.")
    parser.add_argument("--checkpoint", default=None, help="Checkpoint for eval-only or report regeneration.")
    parser.add_argument("--eval-splits", default=None, help="Comma-separated splits to evaluate, e.g. train,val,test.")
    parser.add_argument("--save-visuals", action="store_true", help="Force saving visualizations.")
    parser.add_argument("--overwrite-output", action="store_true", help="Force overwriting experiment output.")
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
    save_visuals = args.save_visuals or bool(cfg.get("visualization", {}).get("enabled", True))
    overwrite_output = True if args.overwrite_output else None
    trainer = H1BaselineTrainer(
        cfg,
        split_override=args.split,
        batch_size_override=args.batch_size,
        epochs_override=args.epochs,
        lr_override=args.lr,
        device_override=args.device,
        resume=args.resume,
        eval_only=args.eval_only,
        checkpoint=args.checkpoint,
        save_visuals=save_visuals,
        overwrite_output=overwrite_output,
        eval_splits=parse_eval_splits(args.eval_splits),
    )
    trainer.run()
    print(f"best checkpoint: {trainer.paths['best']}")
    print(f"report: {trainer.paths['report']}")


if __name__ == "__main__":
    main()
