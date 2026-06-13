from __future__ import annotations

import argparse
from pathlib import Path

from src.h1_baseline_dataset import (
    build_h1_baseline_dataset,
    create_h1_baseline_splits,
    mark_special_carrier_exclusions,
    prepare_h1_baseline,
)
from src.preprocess_voice import preprocess_voice_dataset
from src.report_dataset import generate_report
from src.scan_manifest import scan_dataset
from src.utils import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Scan CSV manifests and generate a Chinese dataset overview report."
    )
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--scan", action="store_true", help="Scan CSV files and write manifests/logs.")
    actions.add_argument("--report", action="store_true", help="Generate report from an existing manifest.")
    actions.add_argument("--preprocess-voice", action="store_true", help="Run Step 3 voice preprocessing.")
    actions.add_argument(
        "--mark-special-carrier-exclusions",
        action="store_true",
        help="Mark special carrier cases as excluded from H1 baseline training.",
    )
    actions.add_argument(
        "--build-h1-baseline-dataset",
        action="store_true",
        help="Build H1_Baseline_v1 dataset samples from preprocessed voice features.",
    )
    actions.add_argument(
        "--create-h1-baseline-splits",
        action="store_true",
        help="Create debug, speaker, and leave-one-scene-out splits for H1_Baseline_v1.",
    )
    actions.add_argument(
        "--prepare-h1-baseline",
        action="store_true",
        help="Mark exclusions, build H1_Baseline_v1, create splits, and write report.",
    )
    actions.add_argument("--all", action="store_true", help="Run scan, report, then Step 3 voice preprocessing.")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing manifests, report, and logs.",
    )
    parser.add_argument(
        "--config",
        default=str(Path(__file__).with_name("config.yaml")),
        help="Path to config.yaml.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit voice preprocessing to the first N voice rows for debugging.",
    )
    parser.add_argument(
        "--case-id",
        default=None,
        help="Only preprocess one voice case_id.",
    )
    parser.add_argument(
        "--scene-id",
        default=None,
        help="Only preprocess one voice scene_id.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)

    if args.scan:
        summary = scan_dataset(config, overwrite=args.overwrite)
        print(summary.to_console_text())
    elif args.report:
        report_path = generate_report(config, overwrite=args.overwrite)
        print(f"Report written: {report_path}")
    elif args.preprocess_voice:
        summary = preprocess_voice_dataset(
            config,
            overwrite=args.overwrite,
            limit=args.limit,
            case_id=args.case_id,
            scene_id=args.scene_id,
        )
        print(summary.to_console_text())
    elif args.mark_special_carrier_exclusions:
        summary = mark_special_carrier_exclusions(config, overwrite=args.overwrite)
        print(summary.to_console_text())
    elif args.build_h1_baseline_dataset:
        summary = build_h1_baseline_dataset(config, overwrite=args.overwrite)
        print(summary.to_console_text())
    elif args.create_h1_baseline_splits:
        summary = create_h1_baseline_splits(config)
        print(summary.to_console_text())
    elif args.prepare_h1_baseline:
        summary = prepare_h1_baseline(config, overwrite=args.overwrite)
        print(summary.to_console_text())
    elif args.all:
        summary = scan_dataset(config, overwrite=args.overwrite)
        print(summary.to_console_text())
        report_path = generate_report(config, overwrite=args.overwrite)
        print(f"Report written: {report_path}")
        voice_summary = preprocess_voice_dataset(
            config,
            overwrite=args.overwrite,
            limit=args.limit,
            case_id=args.case_id,
            scene_id=args.scene_id,
        )
        print(voice_summary.to_console_text())
        h1_summary = prepare_h1_baseline(config, overwrite=args.overwrite)
        print(h1_summary.to_console_text())


if __name__ == "__main__":
    main()
