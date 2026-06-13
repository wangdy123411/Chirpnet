# ChirpNet / H1 RestoreNet Experiments

This repository contains the code for scanning the `6-05 新声音数据集`, H01 demodulation, H1 voice restoration, chirp fingerprint conditioning, LOSO scene generalization experiments, and mic-ref ASR consistency evaluation.

Large local artifacts are intentionally not tracked by Git: raw CSV files, generated WAV/NPY files, visualizations, checkpoints, and experiment predictions live under the local `WAVS/` directory.

## Data Flow

```text
Raw two-channel CSV
  CH1 = PZT receiver signal
  CH2 = microphone reference
        |
        v
Manifest scan and dataset report
        |
        v
Voice preprocessing
  CH1 -> H01 Hilbert envelope
  CH1 -> adaptive I/Q -> H1_I, H1_Q, H1_mag
  CH2 -> mic_ref at 16 kHz
        |
        v
H1_Baseline_v1 dataset
  input  = [H1_I, H1_Q, H1_mag]
  target = mic_ref
        |
        v
Restoration experiments
  H1 U-Net baseline
  H1 + Chirp Concat / FiLM
  Oracle Scene FiLM
  H1_RestoreNet_v2 no-chirp
  H1_RestoreNet_v2_ChirpAdapter
```

## Main Models

- `H1UNetBaseline`: residual U-Net baseline using only `[H1_I, H1_Q, H1_mag]`.
- `H1UNetChirpConcat`: concatenates scene-level chirp fingerprint with audio features.
- `H1UNetChirpFiLM`: uses chirp fingerprint to generate FiLM parameters.
- `H1UNetOracleSceneFiLM`: closed-set scene-id embedding upper-bound experiment.
- `H1RestoreNetV2`: no-chirp residual U-Net plus dilated TCN bottleneck.
- `H1RestoreNetV2ChirpAdapter`: loads the original V2 checkpoint as backbone and injects lightweight chirp adapters at `tcn_bottleneck`, `dec3`, and `dec2`.

The ChirpAdapter modulation is identity-initialized:

```text
F_out = F * (1 + gamma_scale * tanh(gamma_raw)) + beta_scale * tanh(beta_raw)
```

Stage 1 freezes the full V2 backbone and trains only `ChirpEncoder + AdapterGenerator`. Stage 2 optionally unfreezes `bottleneck + tcn + dec3 + dec2` with a small backbone learning rate.

## Important Paths

```text
D:/Data/RealWorld/6-05 新声音数据集
D:/Data/RealWorld/6-05 新声音数据集/WAVS
```

Typical generated structure:

```text
WAVS/
  Manifests/
  Reports/
  Logs/
  Audio/
  Features/
  Chirp/
  Datasets/H1_Baseline_v1/
  Experiments/
```

## Key Commands

Scan and report:

```bash
python main.py --scan --overwrite
python main.py --report --overwrite
```

Voice preprocessing:

```bash
python main.py --preprocess-voice --overwrite
```

Build H1 dataset:

```bash
python main.py --prepare-h1-baseline --overwrite
```

Train original V2:

```bash
python train_h1_restorenet_v2.py ^
  --config config/h1_restorenet_v2_loso.yaml ^
  --split "D:/Data/RealWorld/6-05 新声音数据集/WAVS/Datasets/H1_Baseline_v1/splits/leave_one_scene_out/test_25cm_block_reverse_43kHz_65dB_25cms.json" ^
  --experiment-name H1_RestoreNet_v2_loso_25cm ^
  --output-dir "D:/Data/RealWorld/6-05 新声音数据集/WAVS/Experiments/H1_RestoreNet_v2_loso_25cm" ^
  --epochs 180 ^
  --device cuda ^
  --overwrite-output
```

Train ChirpAdapter:

```bash
python train_h1_restorenet_v2_chirp_adapter.py ^
  --config config/h1_restorenet_v2_chirp_adapter_loso.yaml ^
  --split "D:/Data/RealWorld/6-05 新声音数据集/WAVS/Datasets/H1_Baseline_v1/splits/leave_one_scene_out/test_25cm_block_reverse_43kHz_65dB_25cms.json" ^
  --experiment-name H1_RestoreNet_v2_ChirpAdapter_loso_25cm ^
  --output-dir "D:/Data/RealWorld/6-05 新声音数据集/WAVS/Experiments/H1_RestoreNet_v2_ChirpAdapter_loso_25cm" ^
  --epochs 100 ^
  --stage1-epochs 40 ^
  --stage2-epochs 60 ^
  --device cuda ^
  --overwrite-output
```

Filtered English mic-ref ASR consistency:

```bash
python eval_asr_consistency_filtered.py ^
  --experiment-dir "D:/Data/RealWorld/6-05 新声音数据集/WAVS/Experiments/H1_RestoreNet_v2_ChirpAdapter_loso_25cm" ^
  --old-unet-experiment-dir "D:/Data/RealWorld/6-05 新声音数据集/WAVS/Experiments/H1_UNet_Baseline_loso_25cm" ^
  --split test ^
  --language en ^
  --text-mode english ^
  --reference-from-target-mic ^
  --valid-reference-filter ^
  --force-retranscribe-reference ^
  --force-retranscribe-methods ^
  --save-review-report
```

Summarize 20cm/25cm ChirpAdapter LOSO:

```bash
python summarize_chirp_adapter_loso.py
```

## ChirpAdapter Outputs

Each ChirpAdapter LOSO experiment writes:

```text
checkpoints/best.pt
logs/debug_shapes.txt
logs/freeze_check.json
logs/adapter_init_check.json
logs/chirp_feature_check.csv
logs/adapter_stats_epoch.csv
logs/chirp_embedding_stats.csv
logs/loss_components_epoch.csv
metrics/chirp_adapter_vs_old_unet.csv
metrics/chirp_adapter_vs_original_v2.csv
metrics/chirp_adapter_vs_stable_v2.csv
metrics/chirp_adapter_vs_all_methods.csv
predictions/wav/<method>/*.wav
reports/chirp_adapter_loso_report_zh.md
```

## Notes

- The dataset speech content is English, so filtered ASR evaluation should use `--language en --text-mode english`.
- `target_mic_ref` ASR text is an automatic reference, not a human transcript. Use WER/CER as an auxiliary consistency signal.
- The previous stable V2 branch can be used as a comparison artifact, but ChirpAdapter must use the original V2 checkpoint as its backbone.
- Do not commit raw data, generated audio, checkpoints, or experiment outputs.
