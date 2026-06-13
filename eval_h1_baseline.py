from __future__ import annotations

import argparse
from pathlib import Path

from src.training.trainer import H1BaselineTrainer
from src.utils.path_utils import load_yaml_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate an H1 baseline checkpoint.")
    parser.add_argument("--config", default="config/h1_baseline_debug.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default=None)
    parser.add_argument("--experiment-name", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--eval-splits", default=None, help="Comma-separated splits to evaluate, e.g. train,val,test.")
    parser.add_argument("--device", default=None)
    parser.add_argument("--save-visuals", action="store_true")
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
    trainer = H1BaselineTrainer(
        cfg,
        split_override=args.split,
        device_override=args.device,
        eval_only=True,
        checkpoint=args.checkpoint,
        save_visuals=args.save_visuals,
        overwrite_output=False,
        eval_splits=parse_eval_splits(args.eval_splits),
    )
    trainer.run()
    print(f"report: {trainer.paths['report']}")


if __name__ == "__main__":
    main()
