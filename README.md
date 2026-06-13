# ChirpNet / H1 RestoreNet 实验代码

这个仓库保存 `6-05 新声音数据集` 的扫描、H01 解调、H1 语音恢复和场景泛化实验代码。原始 CSV、生成的 WAV/NPY、训练 checkpoint、预测音频和图像结果不放入 Git；它们默认位于本地数据目录的 `WAVS/` 下。

## 1. 项目目标

本项目处理双通道 CSV：

- `CH1`：接收端 PZT 信号，用于 H01 Hilbert / I/Q 解调和 H1 恢复输入。
- `CH2`：麦克风参考信号，用作训练目标和 ASR consistency 的参考音频。

核心实验目标是从 PZT 接收信号中恢复可懂语音，并比较：

- 传统 H01 解调特征：`H1_I`、`H1_Q`、`H1_mag`、Hilbert envelope。
- 无 chirp 的 H1 U-Net / H1_RestoreNet_v2。
- Chirp 条件模型：Concat、FiLM、Oracle scene embedding FiLM。
- Leave-One-Scene-Out 场景泛化能力。

## 2. 数据与输出路径

默认数据根目录：

```text
D:/Data/RealWorld/6-05 新声音数据集
```

默认输出目录：

```text
D:/Data/RealWorld/6-05 新声音数据集/WAVS
```

主要生成物：

```text
WAVS/
├── Manifests/                  # manifest_all / voice / chirp / silence
├── Reports/                    # 中文统计报告和预处理报告
├── Logs/                       # 扫描和预处理日志
├── Audio/                      # mic_ref、hilbert、iq_mag、h1_i、h1_q
├── Features/                   # npy 特征
├── Visuals/                    # 波形、频谱、声谱图、对比图
├── Datasets/H1_Baseline_v1/    # 训练样本与 split
└── Experiments/                # 训练结果、checkpoint、预测、指标、报告
```

## 3. 总体数据流

```text
Raw CSV
  ├─ CH1: PZT receiver signal
  └─ CH2: microphone reference
        |
        v
Manifest scan and dataset report
        |
        v
Voice preprocessing
  ├─ CH1 -> H01 Hilbert envelope
  ├─ CH1 -> adaptive I/Q -> H1_I, H1_Q, H1_mag
  └─ CH2 -> mic_ref 16 kHz
        |
        v
H1_Baseline_v1 dataset
  ├─ input: [H1_I, H1_Q, H1_mag]
  └─ target: mic_ref
        |
        v
Experiments
  ├─ H1 U-Net baseline
  ├─ H1 + Chirp Concat
  ├─ H1 + Chirp FiLM
  ├─ Oracle Scene Embedding FiLM
  └─ H1_RestoreNet_v2 no-chirp backbone
        |
        v
Metrics / visualizations / ASR consistency reports
```

## 4. 代码结构

```text
demod_diagnosis_0605/
├── main.py                         # 数据扫描、voice 预处理、H1 数据集构建入口
├── preprocess_chirp.py             # chirp CSV 预处理与 scene fingerprint 构建
├── train_h1_baseline.py            # H1 U-Net baseline 训练
├── train_h1_chirp_concat.py        # H1 + chirp concat 训练
├── train_h1_chirp_film.py          # H1 + chirp FiLM 训练
├── train_h1_oracle_scene_film.py   # closed-set oracle scene FiLM 上界实验
├── train_h1_restorenet_v2.py       # H1_RestoreNet_v2 no-chirp 训练
├── eval_h1_baseline.py             # baseline 评估
├── eval_asr_consistency.py         # ASR consistency 基础评估
├── eval_asr_consistency_filtered.py# 英文 reference 过滤版 ASR consistency
├── summarize_*.py                  # 各类实验汇总脚本
├── config.yaml                     # 数据扫描与预处理配置
├── config/                         # 训练配置
└── src/
    ├── data/                       # Dataset 和 split loader
    ├── evaluation/                 # 评估与 baseline 对比
    ├── losses/                     # waveform / STFT / mel / combined losses
    ├── metrics/                    # audio metrics
    ├── models/                     # H1 U-Net / Chirp / Oracle / RestoreNet 模型
    ├── training/                   # trainer、checkpoint、early stopping
    ├── utils/                      # YAML、路径、音频 IO、报告工具
    └── visualization/              # 波形、频谱、指标图
```

## 5. 模型家族

### H1 U-Net Baseline

输入 `[H1_I, H1_Q, H1_mag]`，目标为 `mic_ref`。用于 random split、speaker split 和 LOSO 场景泛化的基础对照。

### H1 + Chirp Concat

把 chirp 场景 fingerprint 与 H1 输入拼接，用于测试显式场景条件是否帮助恢复。

### H1 + Chirp FiLM

用 chirp encoder 产生 FiLM 参数，调制 U-Net 中间层。目标是让 chirp 描述传播场景，再指导 voice 恢复。

### Oracle Scene Embedding FiLM

closed-set 上界实验。直接使用 scene id embedding 作为条件，不依赖 chirp 提取质量，用来判断“如果场景条件完美可得”时的上限。

### H1_RestoreNet_v2

无 chirp 主干网络。输入仍为 `[H1_I, H1_Q, H1_mag]`，输出为恢复后的语音。结构包含 U-Net 编解码器和 dilated TCN bottleneck，并采用 residual 输出：

```text
restored = H1_mag + residual
```

模型保留 `tcn_bottleneck`、`dec3`、`dec2` 等 FiLM-ready 注入点，方便后续升级成 Late-FiLM 或 chirp 条件版本。

### H1_RestoreNet_v2_stable

Stable 版本保持 V2 主体结构不变，只调整 loss 和 residual 输出：降低 mel loss 权重，提高 MR-STFT / spectral convergence 约束，加入小权重 SI-SDR loss，并使用 `restored = H1_mag + alpha * residual` 的 learnable conservative residual scale。对应配置为 `config/h1_restorenet_v2_stable_loso.yaml`。

## 6. 环境安装

```bash
pip install -r requirements.txt
```

如需运行 ASR consistency：

```bash
pip install openai-whisper
```

Whisper 还需要本机可用的 `ffmpeg`。

## 7. 常用命令

### 7.1 扫描 CSV 并生成 manifest

```bash
python main.py --scan --overwrite
python main.py --report --overwrite
```

或：

```bash
python main.py --all --overwrite
```

### 7.2 预处理 voice

```bash
python main.py --preprocess-voice --overwrite
```

调试前 10 条：

```bash
python main.py --preprocess-voice --limit 10 --overwrite
```

### 7.3 构建 H1_Baseline_v1 数据集

```bash
python main.py --prepare-h1-baseline --overwrite
```

### 7.4 训练 H1 U-Net baseline

```bash
python train_h1_baseline.py ^
  --config config/h1_baseline_loso.yaml ^
  --split "D:/Data/RealWorld/6-05 新声音数据集/WAVS/Datasets/H1_Baseline_v1/splits/loso_20cm.json" ^
  --experiment-name H1_Baseline_v1_loso_20cm ^
  --output-dir "D:/Data/RealWorld/6-05 新声音数据集/WAVS/Experiments/H1_Baseline_v1_loso_20cm" ^
  --epochs 180 ^
  --device cuda
```

### 7.5 训练 H1_RestoreNet_v2

```bash
python train_h1_restorenet_v2.py ^
  --config config/h1_restorenet_v2_loso.yaml ^
  --split "D:/Data/RealWorld/6-05 新声音数据集/WAVS/Datasets/H1_Baseline_v1/splits/loso_20cm.json" ^
  --experiment-name H1_RestoreNet_v2_loso_20cm ^
  --output-dir "D:/Data/RealWorld/6-05 新声音数据集/WAVS/Experiments/H1_RestoreNet_v2_loso_20cm" ^
  --epochs 180 ^
  --device cuda ^
  --overwrite-output
```

### 7.6 英文 ASR consistency 评估

本数据集语音内容按英文处理。`target_mic_ref` 的 Whisper 输出只是 ASR reference，不是人工 transcript。

```bash
python eval_asr_consistency_filtered.py ^
  --experiment-dir "D:/Data/RealWorld/6-05 新声音数据集/WAVS/Experiments/H1_RestoreNet_v2_loso_20cm" ^
  --old-unet-experiment-dir "D:/Data/RealWorld/6-05 新声音数据集/WAVS/Experiments/H1_Baseline_v1_loso_20cm" ^
  --split test ^
  --language en ^
  --reference-from-target-mic ^
  --valid-reference-filter ^
  --force-retranscribe-reference ^
  --force-retranscribe-methods ^
  --save-review-report
```

关键输出：

```text
metrics/asr_reference_text_test_filtered.csv
metrics/asr_wer_cer_test_filtered.csv
metrics/asr_summary_filtered.csv
reports/asr_eval_report_filtered_zh.md
```

## 8. 结果查看

每个实验目录一般包含：

```text
checkpoints/       # best / last checkpoint
metrics/           # train/val/test 指标、ASR 指标、baseline 对比
predictions/       # 预测 wav
reports/           # 中文实验报告
visuals/           # loss 曲线、指标图、样例图
```

当前仓库只跟踪代码和配置；上述大文件由 `.gitignore` 排除。

## 9. 注意事项

- 不要把原始 CSV、`WAVS/`、checkpoint、预测音频和图片提交到 GitHub。
- CSV 没有 time column；第 1 个数值列是 CH1，第 2 个数值列是 CH2。
- `manifest_voice.csv` 是 voice 预处理的入口。
- ASR WER/CER 当前依赖 `target_mic_ref` 的 ASR 结果作为 reference，只能作为辅助分析；论文主表建议优先使用声学指标和人工听辨，或后续补人工 transcript。
