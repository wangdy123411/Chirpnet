from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from src.data.h1_dataset import read_dataset_manifest, select_split_samples
from src.data.split_loader import load_split
from src.evaluation.asr_consistency import run_asr_consistency
from src.utils.path_utils import load_yaml_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate mic-ref ASR consistency WER/CER for a finished experiment.")
    parser.add_argument("--experiment-dir", required=True, help="Experiment directory with predictions/wav outputs.")
    parser.add_argument("--config", default=None, help="Optional config YAML. Defaults to experiment config_used.yaml.")
    parser.add_argument("--split-file", default=None, help="Optional split JSON override.")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"], help="Split to evaluate.")
    parser.add_argument("--language", default="zh", help="ASR language hint.")
    parser.add_argument("--asr-model", default=None, help="Whisper model name; default from config.")
    parser.add_argument("--asr-device", default=None, help="ASR device override, e.g. cuda or cpu.")
    parser.add_argument(
        "--methods",
        default=None,
        help="Comma-separated methods. Default: H1_mag,Hilbert,Old_H1_UNet_Baseline,H1_RestoreNet_v2.",
    )
    parser.add_argument("--reference-from-target-mic", action="store_true", help="Use ASR(target_mic_ref) as reference text.")
    parser.add_argument("--force-retranscribe-reference", action="store_true", help="Ignore cached reference CSV.")
    return parser.parse_args()


def read_config(args: argparse.Namespace) -> dict:
    experiment_dir = Path(args.experiment_dir)
    config_path = Path(args.config) if args.config else experiment_dir / "config_used.yaml"
    cfg = load_yaml_config(config_path)
    cfg.setdefault("experiment", {})["output_dir"] = str(experiment_dir)
    if args.split_file:
        cfg.setdefault("dataset", {})["split_file"] = args.split_file
    asr_cfg = cfg.setdefault("asr_eval", {})
    asr_cfg["enabled"] = True
    asr_cfg["language"] = args.language
    if args.asr_model:
        asr_cfg["asr_model"] = args.asr_model
    if args.asr_device:
        asr_cfg["device"] = args.asr_device
    if args.methods:
        asr_cfg["methods"] = [part.strip() for part in args.methods.split(",") if part.strip()]
    if args.reference_from_target_mic:
        asr_cfg["reference_from_target_mic"] = True
    if args.force_retranscribe_reference:
        asr_cfg["force_retranscribe_reference"] = True
    return cfg


def main() -> None:
    args = parse_args()
    cfg = read_config(args)
    manifest_rows = read_dataset_manifest(cfg["dataset"]["manifest_path"])
    split_payload = load_split(cfg["dataset"]["split_file"])
    selection = select_split_samples(
        manifest_rows,
        split_payload,
        bool(cfg.get("dataset", {}).get("auto_exclude_special_cases", True)),
    )
    sample_rows = [manifest_rows[sid] | {"sample_id": sid} for sid in selection.sample_ids.get(args.split, [])]
    result = run_asr_consistency(Path(args.experiment_dir), sample_rows, cfg)
    config_out = Path(args.experiment_dir) / "config_used.asr_eval_last.yaml"
    with config_out.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(cfg, handle, allow_unicode=True, sort_keys=False)
    print(f"asr rows: {len(result['sample_rows'])}")
    print(f"asr report: {result['asr_report']}")
    print(f"reference report: {result['reference_report']}")


if __name__ == "__main__":
    main()
