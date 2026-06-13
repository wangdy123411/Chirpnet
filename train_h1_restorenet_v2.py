from __future__ import annotations

import argparse
from pathlib import Path

from src.training.restorenet_v2_trainer import H1RestoreNetV2Trainer
from src.utils.path_utils import load_yaml_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train H1_RestoreNet_v2 no-chirp LOSO restoration model.")
    parser.add_argument("--config", default="config/h1_restorenet_v2_loso.yaml", help="Training config YAML.")
    parser.add_argument("--split", required=True, help="LOSO split JSON path.")
    parser.add_argument("--experiment-name", required=True, help="Experiment name.")
    parser.add_argument("--output-dir", required=True, help="Experiment output directory.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size.")
    parser.add_argument("--epochs", type=int, default=None, help="Override max epochs.")
    parser.add_argument("--lr", type=float, default=None, help="Override learning rate.")
    parser.add_argument("--device", default=None, help="Override device, e.g. cuda or cpu.")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed.")
    parser.add_argument("--save-visuals", action="store_true", help="Force saving visualizations.")
    parser.add_argument("--run-asr-eval", action="store_true", help="Run mic-ref ASR consistency WER/CER after evaluation.")
    parser.add_argument("--overwrite-output", action="store_true", help="Overwrite the requested experiment directory.")
    parser.add_argument("--eval-only", action="store_true", help="Only evaluate a checkpoint.")
    parser.add_argument("--checkpoint", default=None, help="Checkpoint for eval-only or report regeneration.")
    parser.add_argument("--max-batches", type=int, default=None, help="Debug: limit train/val batches per epoch.")
    parser.add_argument("--eval-splits", default=None, help="Comma-separated splits to evaluate, e.g. train,val,test.")
    parser.add_argument("--max-eval-samples", type=int, default=None, help="Debug: limit samples per evaluated split.")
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
    if args.run_asr_eval:
        cfg.setdefault("asr_eval", {})["enabled"] = True
    save_visuals = args.save_visuals or bool(cfg.get("visualization", {}).get("enabled", True))
    trainer = H1RestoreNetV2Trainer(
        cfg,
        split_override=args.split,
        batch_size_override=args.batch_size,
        epochs_override=args.epochs,
        lr_override=args.lr,
        device_override=args.device,
        seed_override=args.seed,
        save_visuals=save_visuals,
        overwrite_output=True if args.overwrite_output else None,
        run_asr_eval=args.run_asr_eval or bool(cfg.get("asr_eval", {}).get("enabled", False)),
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
