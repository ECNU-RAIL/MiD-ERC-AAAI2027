# MiD-ERC-AAAI2027
**Mind the Divergence: Divergence-Guided Reliability-Aware Fusion and Adaptive LLM Prompting for Conversational Emotion Recognition**

<p align="center">
  <b>🎉 Accepted to AAAI 2027</b>
  <br>
  📄 <a href="https://arxiv.org/abs/2611.08860">Paper (arXiv:2611.08860)</a>
</p>

---

## 📌 Overview

This repository provides training and inference code for multimodal conversational emotion recognition on **IEMOCAP** and **MELD**.

MiD-ERC leverages dialogue context, modality-specific emotion predictions, predictive divergence, and modality reliability to adapt cross-modal fusion and LLM prompting. By explicitly modeling predictive disagreement and modality reliability, MiD-ERC dynamically adjusts multimodal information exchange and LLM reasoning strategies.

## 🛠️ Installation

### 💻 Environment Setup

The environment used for this code has the following dependencies:

| Component | Version |
|:---|:---|
| Python | 3.10 |
| PyTorch | 2.4.0 |
| CUDA | 12.1 |
| Transformers | 4.49.0 |
| PEFT | 0.18.1 |

Install the pinned CUDA 12.1 PyTorch stack and project dependencies:

```bash
cd MiD-ERC
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

> **Note:** Check that the NVIDIA driver supports CUDA 12.1. The tested environment used PyTorch `2.4.0+cu121`. Other GPU/CUDA combinations may require installing a matching PyTorch wheel and adjusting the PyTorch pins in `requirements.txt`.

### 🤖 LLM Backbone

Download [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) from Hugging Face separately, then configure its local path:

```bash
export MID_LLM_PATH=/path/to/Qwen2.5-7B-Instruct
```

## 📂 Data Preparation

MiD-ERC uses InstructERC-format dataset split JSON files and precomputed multimodal feature bundles.

### 📥 Dataset Download

Download `data_meld_iemocap.zip` from Baidu Netdisk and extract it into the repository's `data/` directory. The archive contains two folders:

- `meld/`
- `iemocap/`

| Download Information | Details |
|:---|:---|
| 🔗 Baidu Netdisk | [Download Dataset](https://pan.baidu.com/s/1_uZzLijyxnI17Po1wvRpDw) |
| 🔑 Extraction Code | `mhav` |
| 📦 Archive | `data_meld_iemocap.zip` |

### 📑 Dataset Structure

For each dataset, `data_root` should point to a directory containing the following files:

| File | Description |
|:---|:---|
| `train.json` | Training split |
| `test.json` | Test split |
| `valid.json` | Validation split, used for validation inference |

Please update the local data paths in the corresponding YAML configuration file according to your environment.

### ⚙️ YAML Configuration

The released configurations use the following directory structure:

```yaml
datasets:
  instructerc_features:
    data_root: data/iemocap/window_8
    feature_root: data/iemocap/features
```

| Parameter | Description |
|:---|:---|
| `data_root` | Directory containing the dataset split JSON files |
| `feature_root` | Directory containing the precomputed multimodal feature bundles |

For details about the input format, required annotation fields, label order, feature dimensions, and dialogue-context construction, please refer to [`docs/DATA_FORMAT.md`](docs/DATA_FORMAT.md).

### 📝 Additional Notes

The split annotations and precomputed feature bundles for the IEMOCAP and MELD datasets are provided in the `data/` directory. These files are excluded from Git version control through `.gitignore` and are not part of the source code repository.

When setting up the project in a new environment or a fresh checkout, please obtain the datasets separately in accordance with their respective licenses.

> **Note:** Raw media files and pretrained model weights are not included in the repository and must be obtained separately if required.

## 🚀 Training

Run the following commands from the repository root after configuring `MID_LLM_PATH`, `data_root`, and `feature_root`.

### ▶️ Train on IEMOCAP

```bash
torchrun --standalone --nproc_per_node=1 train.py \
    --cfg-path train_configs/MiD_iemocap.yaml
```

### ▶️ Train on MELD

```bash
torchrun --standalone --nproc_per_node=1 train.py \
    --cfg-path train_configs/MiD_meld.yaml
```

Training logs, resolved configurations, and checkpoints are written under `output/`.

### 🔧 Customize Training Settings

Override configuration values using `--options`:

```bash
torchrun --standalone --nproc_per_node=1 train.py \
    --cfg-path train_configs/MiD_iemocap.yaml \
    --options run.batch_size_train=2 run.max_epoch=10
```

### 📊 Default Configuration

The released YAML configurations use the following settings:

| Setting | Value |
|:---|:---|
| LLM Backbone | Qwen2.5-7B-Instruct |
| Precision | BF16 |
| LoRA Rank | 16 |
| Training Epochs | 10 |
| IEMOCAP Batch Size | 2 |
| MELD Batch Size | 3 |

Full configuration details are available in [`train_configs/MiD_iemocap.yaml`](train_configs/MiD_iemocap.yaml) and [`train_configs/MiD_meld.yaml`](train_configs/MiD_meld.yaml).

## 🔍 Inference

The released configurations already point to the local data under `data/`. Set the Qwen base-model path and the trained checkpoint path, then run inference on the included full test split.

No external annotation file is needed for this full-split evaluation.

### 🎯 IEMOCAP Evaluation

```bash
export MID_LLM_PATH=/path/to/Qwen2.5-7B-Instruct

python inference.py \
    --cfg-path train_configs/MiD_iemocap.yaml \
    --checkpoint /path/to/iemocap_checkpoint.pth \
    --output-dir output/iemocap_test \
    --dataset-split test --batch-size 1 \
    --inference-dtype bfloat16 --max-new-tokens 8

# Reads data/iemocap/window_8/test.json
# and data/iemocap/features/*.npz.
```

### 🎯 MELD Evaluation

```bash
python inference.py \
    --cfg-path train_configs/MiD_meld.yaml \
    --checkpoint /path/to/meld_checkpoint.pth \
    --output-dir output/meld_test \
    --dataset-split test --batch-size 1 \
    --inference-dtype bfloat16 --max-new-tokens 8

# Reads data/meld/window_6/test.json
# and data/meld/features/*.npz.
```

### 📈 Evaluation Outputs

Each inference run generates two prediction files:

| Output File | Description |
|:---|:---|
| `predictions.json` | Detailed prediction results in JSON format |
| `predictions.csv` | Prediction results in CSV format |

The prediction files contain the following information:

| Metric / Field | Description |
|:---|:---|
| Sample IDs | Identifiers of test samples |
| Ground-truth Labels | Reference emotion labels |
| Generated Answers | LLM-generated responses |
| First-token Label Probabilities | Probability scores for emotion labels |
| Accuracy | Overall classification accuracy |
| Weighted F1-score | Weighted F1 evaluation metric |

The included test splits contain:

| Dataset | Test Examples |
|:---|---:|
| IEMOCAP | 1,623 |
| MELD | 2,610 |
| **Total** | **4,233** |

**Prediction Details:**

- If the generated answer does not contain a recognized emotion label, the prediction falls back to the label with the highest first-token probability.
- First-token probabilities are computed using the full vocabulary softmax and are not renormalized over the emotion labels.

### ⚙️ Advanced Inference Options

For a selected set of rows, pass `--annotation-json`.

If that file does not include all turns required to reconstruct dialogue context, pass the canonical split annotation using `--context-annotation-json`.

| Argument | Purpose |
|:---|:---|
| `--annotation-json` | Specifies the annotation file for selected samples |
| `--context-annotation-json` | Specifies the canonical split annotation for dialogue-context reconstruction |
| `--resume` | Resumes inference from existing outputs |

Use `--resume` only when the checkpoint, configuration, sample list, and output directory remain unchanged.

> **Reproducibility Note:** Keep the batch size fixed when reproducing results, as it can affect numerical outputs.

## 🧩 Model Overview

MiD-ERC consists of modality-specific dialogue context encoders and emotion classifiers. Normalized Jensen-Shannon divergence among unimodal emotion distributions is used to measure predictive disagreement.

By jointly considering predictive divergence and sample-specific modality reliability, MiD-ERC dynamically adapts three key components:

### 1. 🔄 Divergence-Guided Feature Exchange

Predictive divergence guides the gating mechanism for cross-modal feature exchange, allowing the model to adaptively control information interaction between modalities.

### 2. ⚖️ Reliability-Aware Multimodal Fusion

Modality reliability is used to weight modality-specific evidence during fusion, helping the model account for differences in the quality and consistency of multimodal predictions.

### 3. 💬 Adaptive LLM Prompting

The model selects between consistency-oriented and comparison-oriented prompting policies according to predictive divergence and modality reliability.

### 🏋️ Training Objectives

Training uses standard emotion labels together with auxiliary unimodal, reliability, and entropy losses.

Importantly, MiD-ERC does not require conflict-specific annotations or an external retrieval system.

For further methodological details and experimental analysis, please refer to the [paper](https://arxiv.org/abs/2611.08860).

## 🗃️ Repository Structure

```text
MiD-ERC/
│
├── train.py                         # Training entry point
├── inference.py                     # Direct-label inference
│
├── train_configs/                   # IEMOCAP and MELD configurations
│
├── data/                             # Local annotations and feature bundles
│                                     # (git-ignored)
│
├── myMiD/
│   ├── models/
│   │   ├── mid.py                   # Main model and training losses
│   │   └── mid_context.py           # Dialogue context, graph, and fusion
│   │
│   ├── datasets/                    # Feature loading and prompt construction
│   │
│   └── runners/                     # Training loop, optimizer, checkpoints
│
├── docs/
│   ├── DATA_FORMAT.md               # Annotation and feature schema
│   └── validation.json              # Extraction and inference checks
│
└── THIRD_PARTY.md                   # Third-party attribution and licenses
```

## 📚 Citation

If you find this work useful in your research, please consider citing our paper:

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

---

⭐ **If you find this repository useful, please consider giving it a star!**
