from __future__ import annotations

import argparse
from pathlib import Path

from src.training.trainer import H1BaselineTrainer
from src.utils.path_utils import load_yaml_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Regenerate sampled H1 baseline visualizations.")
    parser.add_argument("--config", default="config/h1_baseline_debug.yaml")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--split", default=None)
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml_config(Path(args.config))
    checkpoint = args.checkpoint or str(Path(cfg["experiment"]["output_dir"]) / "checkpoints" / "best.pt")
    trainer = H1BaselineTrainer(
        cfg,
        split_override=args.split,
        device_override=args.device,
        eval_only=True,
        checkpoint=checkpoint,
        save_visuals=True,
        overwrite_output=False,
    )
    trainer.run()
    print(f"selected examples: {trainer.paths['visual_examples'] / 'selected_examples.csv'}")


if __name__ == "__main__":
    main()
