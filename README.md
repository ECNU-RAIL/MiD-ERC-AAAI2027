# MiD-ERC-AAAI2027
# MiD-ERC

**Mind the Divergence: Divergence-Guided Reliability-Aware Fusion and Adaptive LLM Prompting for Conversational Emotion Recognition**

Accepted to **AAAI 2027** · [Paper (arXiv:2611.08860)](https://arxiv.org/abs/2611.08860)

This repository provides training and inference code for multimodal conversational emotion recognition on IEMOCAP and MELD. MiD-ERC uses dialogue context, modality-specific emotion predictions, predictive divergence, and modality reliability to adapt cross-modal fusion and LLM prompting.

## Installation

The environment used for this code has Python 3.10, PyTorch 2.4.0 with CUDA 12.1, Transformers 4.49.0, and PEFT 0.18.1. Install the pinned CUDA 12.1 PyTorch stack and project dependencies with:

```bash
cd MiD-ERC
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Check that the NVIDIA driver supports CUDA 12.1. The tested environment used PyTorch `2.4.0+cu121`; other GPU/CUDA combinations may require installing a matching PyTorch wheel and adjusting the PyTorch pins in `requirements.txt`.

Download [Qwen2.5-7B-Instruct from Hugging Face](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) separately, then set its local path:

```bash
export MID_LLM_PATH=/path/to/Qwen2.5-7B-Instruct
```

## Data preparation

MiD-ERC uses InstructERC-format dataset split JSON files and precomputed multimodal feature bundles.

For each dataset, data_root should point to a directory containing the following files:

train.json: Training split.

test.json: Test split.

valid.json: Validation split, used for validation inference.

Please update the local data paths in the corresponding YAML configuration file according to your environment.

Dataset Download

Download data_meld_iemocap.zip from Baidu Netdisk and extract it into the repository's data/ directory. The archive contains two folders: meld/ and iemocap/.

Baidu Netdisk: https://pan.baidu.com/s/1_uZzLijyxnI17Po1wvRpDw

Extraction Code: mhav

YAML Configuration Example

datasets:
  instructerc_features:
    data_root: data/iemocap/window_8
    feature_root: data/iemocap/features
Where:

data_root: Path to the directory containing the dataset split JSON files.

feature_root: Path to the directory containing the precomputed multimodal feature bundles.

For details about the input format, required annotation fields, label order, feature dimensions, and dialogue-context construction, please refer to docs/DATA_FORMAT.md.

## Training

Run from the repository root after configuring `MID_LLM_PATH`, `data_root`, and `feature_root`:

```bash
torchrun --standalone --nproc_per_node=1 train.py \
  --cfg-path train_configs/MiD_iemocap.yaml

torchrun --standalone --nproc_per_node=1 train.py \
  --cfg-path train_configs/MiD_meld.yaml
```

Training logs, resolved configurations, and checkpoints are written under `output/`. Override config values with `--options`:

```bash
torchrun --standalone --nproc_per_node=1 train.py \
  --cfg-path train_configs/MiD_iemocap.yaml \
  --options run.batch_size_train=2 run.max_epoch=10
```

The released YAMLs use Qwen2.5-7B-Instruct, BF16, LoRA rank 16, and 10 epochs. IEMOCAP and MELD use per-process batch sizes 2 and 3, respectively. Full settings are in [`train_configs/MiD_iemocap.yaml`](train_configs/MiD_iemocap.yaml) and [`train_configs/MiD_meld.yaml`](train_configs/MiD_meld.yaml).

## Inference

The released configs already point to the local data under `data/`. Set the
Qwen base-model path and the trained checkpoint path, then run inference on
the included full test split. No external annotation file is needed for this
full-split evaluation:

```bash
export MID_LLM_PATH=/path/to/Qwen2.5-7B-Instruct

python inference.py \
  --cfg-path train_configs/MiD_iemocap.yaml \
  --checkpoint /path/to/iemocap_checkpoint.pth \
  --output-dir output/iemocap_test \
  --dataset-split test --batch-size 1 \
  --inference-dtype bfloat16 --max-new-tokens 8
# Reads data/iemocap/window_8/test.json and data/iemocap/features/*.npz.

python inference.py \
  --cfg-path train_configs/MiD_meld.yaml \
  --checkpoint /path/to/meld_checkpoint.pth \
  --output-dir output/meld_test \
  --dataset-split test --batch-size 1 \
  --inference-dtype bfloat16 --max-new-tokens 8
# Reads data/meld/window_6/test.json and data/meld/features/*.npz.
```

Each run writes `predictions.json` and `predictions.csv` with sample IDs, gold labels, generated answers, first-token label probabilities, accuracy, and weighted F1. The included test split contains 1,623 IEMOCAP examples and 2,610 MELD examples. If generation does not contain a recognized label, the prediction falls back to the label with the highest first-token probability. Those probabilities use the full vocabulary softmax and are not renormalized over the emotion labels.

For a selected set of rows, pass `--annotation-json`. If that file does not include all turns required to reconstruct dialogue context, pass the canonical split annotation with `--context-annotation-json`. Use `--resume` only when the checkpoint, config, sample list, and output directory are unchanged. Keep batch size fixed when reproducing results because it can affect numerical outputs.

## Model overview

Each modality has its own dialogue context encoder and emotion classifier. Normalized Jensen-Shannon divergence among the unimodal emotion distributions measures predictive disagreement. MiD-ERC uses divergence and sample-specific modality reliability to:

1. Gate cross-modal feature exchange.
2. Weight modality evidence during fusion.
3. Select a consistency or comparison policy for the LLM prompt.

Training uses standard emotion labels and auxiliary unimodal, reliability, and entropy losses. It does not require conflict-specific annotations or an external retrieval system. See the [paper](https://arxiv.org/abs/2611.08860) for method details and experimental analysis.

## Repository layout

```text
MiD-ERC/
├── train.py                         # Training entry point
├── inference.py                     # Direct-label inference
├── train_configs/                   # IEMOCAP and MELD configurations
├── data/                             # Local split annotations and feature bundles (git-ignored)
├── myMiD/models/mid.py              # Main model and training losses
├── myMiD/models/mid_context.py      # Dialogue context, graph, and fusion modules
├── myMiD/datasets/                  # Feature loading and prompt construction
├── myMiD/runners/                   # Training loop, optimizer, and checkpoints
├── docs/DATA_FORMAT.md              # Annotation and feature schema
├── docs/validation.json             # Extraction and inference checks
└── THIRD_PARTY.md                   # Third-party attribution and license notes
```

## Citation

```bibtex
@article{wang2026mind,
  title         = {Mind the Divergence: Divergence-Guided Reliability-Aware Fusion and Adaptive LLM Prompting for Conversational Emotion Recognition},
  author        = {Wang, Jingwen and Li, Jiao and Qian, Yuhang and Wang, Yuyin and Zhang, Min},
  journal       = {arXiv preprint arXiv:2611.08860},
  year          = {2026},
  eprint        = {2611.08860},
  archivePrefix = {arXiv}
}
```
