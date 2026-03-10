# Phase 1: Japanese VLM Pre-training

> [Japanese README / 日本語版 README はこちら](./README_ja.md)

Complete pre-training codebase for Japanese Vision-Language Model (VLM) using a LLaVA-OneVision-style architecture.

## Architecture

```mermaid
graph TD
    A["Input Image"]
    B["Input Text"]
    A --> C["SigLIP-v2 Vision Encoder"]
    C --> D["MLP Projector"]
    D --> E["LLM-JP-4-8B-Instruct Large Language Model"]
    B --> E
    E --> F["Output Text"]
```

| Component | Model | Parameters |
|-----------|-------|------------|
| Vision Encoder | `google/siglip2-so400m-patch14-384` | Frozen in Stage 1-1, Trainable in Stage 1-2 (lr=2e-6) |
| MLP Projector | Linear(1152→4096) → GELU → Linear(4096→4096) | ~8M, Trainable in both stages |
| LLM | LLM-JP-4-8B-Instruction-model | Frozen by default (trainable with `--use_lora`) |

## Training Stages

### Stage 1-1: Image Caption Pretraining

**Goal**: Align vision tokens with LLM embedding space

- **Dataset**: STAIR Captions (license_id=4 only, with multi-caption random sampling), OCR data from [Yana/ft-llm-2026-ocr-dataset](https://huggingface.co/datasets/Yana/ft-llm-2026-ocr-dataset)
- **Trainable**: MLP Projector only
- **Frozen**: Vision Encoder + LLM
- **Learning Rate**: 1e-3 (per LLaVA-OneVision paper)
- **Epochs**: 2 (default) or 10+1 (two-phase: STAIR + OCR)
- **Post-training evaluation**: Automatically generates raw outputs on License ID 5 STAIR samples and OCR samples

### Stage 1-2: Visual Instruction Tuning

**Goal**: Enable VQA and instruction following

- **Dataset**: [Yana/ft-llm-2026-qa-dataset](https://huggingface.co/datasets/Yana/ft-llm-2026-qa-dataset) (auto-download), [ja-vg-vqa-conversation](https://huggingface.co/datasets/llm-jp/ja-vg-vqa-conversation), local QA data
- **Trainable**: MLP Projector (default), or MLP Projector + LLM (with `--use_lora`)
- **Frozen**: Vision Encoder (always), LLM (default, unless LoRA enabled)
- **Learning Rate**: 2e-5
- **Epochs**: 1

## Hyperparameters

| Parameter | Stage 1-1 | Stage 1-2 | Notes |
|-----------|-----------|-----------|-------|
| `learning_rate` | 1e-3 (standard) / 1e-3 (two-phase) | 2e-5 | Per LLaVA-OneVision paper |
| `llm_learning_rate` | N/A (frozen) / 1e-5 (two-phase with LoRA) | N/A | Only in two-phase variant with LoRA |
| `batch_size` | 2 | 2 | Per-device |
| `gradient_accumulation_steps` | 64 | 64 | Effective batch = 128 (1 GPU: 2x64) |
| `epochs` | 2 | 1 | See rationale below |
| `warmup_ratio` | 0.03 (standard) / 0.1 (two-phase) | 0.03 | Higher warmup in two-phase for stability |
| `weight_decay` | 0.0 | 0.0 | Per LLaVA-OneVision paper |
| `max_seq_length` | 2048 | 2048 | Token limit per sample |
| `mixed_precision` | bf16 | bf16 | Recommended for modern GPUs |
| `seed` | 42 | 42 | Fixed for reproducibility |

### Stage 1-1 Hyperparameter Rationale

The `gradient_accumulation_steps` and `epochs` were adjusted from the original LLaVA defaults to compensate for the smaller dataset size:

| | Previous | Current | Rationale |
|---|---------|---------|-----------|
| `gradient_accumulation_steps` | 128 | **64** | Halved to double the optimization steps per epoch |
| `effective_batch_size` | 256 | **128** | Smaller batch → more frequent gradient updates |
| `epochs` | 1 | **2** | Additional epoch to compensate for fewer samples |
| Estimated optimization steps | ~703 | **~2,812** | Closer to LLaVA-1.5's ~2,180 steps |

**Background**: LLaVA-1.5 ([arXiv:2310.03744](https://arxiv.org/abs/2310.03744)) trains on 558K samples with effective batch 256 for 1 epoch, yielding ~2,180 optimization steps. Our dataset (~180K samples) with the same settings would produce only ~703 steps, which is insufficient for a randomly initialized MLP projector to converge.

**References**:
- LLaVA-1.5 ([arXiv:2310.03744](https://arxiv.org/abs/2310.03744)): lr=1e-3, batch=256, warmup=0.03, 1 epoch on 558K
- LLaVA-OneVision ([arXiv:2408.03326](https://arxiv.org/abs/2408.03326)): Same settings
- TinyLLaVA ([arXiv:2402.14289](https://arxiv.org/abs/2402.14289)): lr=1e-3, batch=256
- Small Batch Training ([arXiv:2507.07101](https://arxiv.org/abs/2507.07101)): Smaller batch size provides regularization and robustness to hyperparameters

## Dataset Support

### Stage 1-1 Datasets (Image Captioning + OCR)

| Dataset | HuggingFace | Samples | Images Required | OCR Mode |
|---------|-------------|---------|-----------------|----------|
| STAIR Captions | [shunk031/STAIR-Captions](https://huggingface.co/datasets/shunk031/STAIR-Captions) | ~330k (license_id=4 only) | MS-COCO train2014 | N/A |
| OCR Data (HuggingFace) | [Yana/ft-llm-2026-ocr-dataset](https://huggingface.co/datasets/Yana/ft-llm-2026-ocr-dataset) | Variable | Embedded in dataset | `--ocr_mode huggingface` (default) |
| OCR Data (Local) | Generated from scraped government PDFs | Variable | Rendered PDF pages | `--ocr_mode precomputed` or `paddle` |

**STAIR Captions multi-caption support**: Each COCO image in STAIR Captions has 5 Japanese captions. Instead of using only the first caption, the training pipeline randomly selects one caption per image at each access. This effectively provides **5x data diversity** without increasing the dataset size.

**STAIR Captions license filtering**:
- **License ID 4** (CC BY 2.0): Used for training (default)
- **License ID 5** (CC BY-ND 2.0): Excluded from training, but used for **post-training evaluation** to generate raw model outputs

Due to licensing constraints (CC BY-ND 2.0 restrictions on License ID 5), only License ID 4 (CC BY 2.0) data was used for training. This ensures compliance with redistribution and modification rights required for model training.

**OCR source selection**: Use `--ocr_mode` to choose OCR data source:
- `huggingface` (default): Auto-download from HuggingFace Hub
- `precomputed`: Use locally pre-generated OCR markdown files
- `paddle`: Run PaddleOCR on PDFs at training time
- `both`: Combine precomputed + PaddleOCR

> **Warning:** PaddleOCR (`paddle` mode) is NOT recommended due to instability and dependency issues. Use `huggingface` mode instead.

### Stage 1-2 Datasets (Instruction Tuning)

Stage 1-2 combines multiple data sources automatically when `--use_huggingface` is enabled (default):

| Dataset | HuggingFace | Samples | Images Required | Auto-download |
|---------|-------------|---------|-----------------|---------------|
| ft-llm-2026-qa-dataset | [Yana/ft-llm-2026-qa-dataset](https://huggingface.co/datasets/Yana/ft-llm-2026-qa-dataset) | Variable | Embedded in dataset | Yes |
| ja-vg-vqa-conversation | [llm-jp/ja-vg-vqa-conversation](https://huggingface.co/datasets/llm-jp/ja-vg-vqa-conversation) | ~90k | Visual Genome | Yes (needs `--image_dir`) |
| JA-VG-VQA-500 | [SakanaAI/JA-VG-VQA-500](https://huggingface.co/datasets/SakanaAI/JA-VG-VQA-500) | ~1.5k | Embedded in dataset | Yes |
| Local QA Data | From data-prepare pipeline | Variable | PDF page images | No |

### Required Image Downloads

| Image Source | Download URL | Size | Images | Used By |
|--------------|--------------|------|--------|---------|
| MS-COCO train2014 | http://images.cocodataset.org/zips/train2014.zip | ~13GB | 82,783 | STAIR Captions |
| Visual Genome | https://cs.stanford.edu/people/rak248/VG_100K_2/images.zip + images2.zip | ~20GB | 108,077 | ja-vg-vqa (Stage 1-2) |

**Total Storage Required**: ~33GB (datasets + images)

> **Note**: HuggingFace OCR and QA datasets have embedded images and do not require separate image downloads.

## Chat Template & Input Prompts

### LLM-JP v4 Instruct Format

The training pipeline uses the LLM-JP v4 instruct chat template:

**System Message:**
```
以下は、タスクを説明する指示です。要求を適切に満たす応答を書きなさい。
```
(English: "The following is an instruction that describes a task. Write a response that appropriately fulfills the request.")

**Conversation Format:**
```
以下は、タスクを説明する指示です。要求を適切に満たす応答を書きなさい。

### 指示:
{user_message}

### 応答:
{assistant_message}<|eos|>
```
(English: "### Instruction:" / "### Response:")

**Stage 1-1 Caption Prompt:**
```
この画像を端的に説明してください。
```
(English: "Please briefly describe this image.")

**Stage 1-2 Instruction Prompt:**
```
この画像を見て、質問に答えてください。
```
(English: "Look at this image and answer the question.")

**Special Tokens:**

| Token | Purpose |
|-------|---------|
| `<image>` | Image placeholder (replaced with vision embeddings) |
| `<|eos|>` | End-of-turn token |

## Project Structure

```
phase1/
├── models/
│   ├── __init__.py
│   ├── vision_encoder.py      # SigLIP-v2 + S2-Wrapper
│   ├── projector.py           # 2-layer MLP projector
│   └── vlm.py                 # Complete VLM model
├── data/
│   ├── __init__.py
│   ├── preprocessing.py       # Image preprocessing
│   ├── datasets.py            # Caption & Instruction datasets
│   ├── ocr_qa_datasets.py     # OCR and QA dataset classes
│   └── paddle_ocr_dataset.py  # PaddleOCR-based dataset
├── utils/
│   ├── __init__.py
│   ├── constants.py           # Special tokens, defaults
│   ├── conversation.py        # Conversation templates
│   └── siglip_verifier.py     # SigLIP model verification
├── download_datasets.py       # Dataset & image downloader
├── train_stage1_1.py          # Stage 1-1: Caption + OCR pretraining
├── train_stage1_1_two_phase.py # Stage 1-1: Two-phase variant (STAIR → OCR)
├── train_stage1_2.py          # Stage 1-2: Instruction + QA tuning
├── evaluate_vlm.py            # Evaluation script
├── requirements.txt           # Python dependencies
├── README.md                  # This file
└── README_ja.md               # Japanese README
```

## Quick Start

### Step 1: Download Datasets

```bash
# Download everything (~35GB total)
python download_datasets.py --output_dir ./data --download_all

# Or download step by step:
# 1. HuggingFace datasets only (fast, ~5 min)
python download_datasets.py --output_dir ./data --datasets_only

# 2. MS-COCO images for STAIR Captions (~13GB, ~30 min)
python download_datasets.py --output_dir ./data --images coco

# 3. Visual Genome images for ja-vg-vqa (~20GB, ~1 hour)
python download_datasets.py --output_dir ./data --images visual_genome

# Verify downloads
python download_datasets.py --output_dir ./data --verify_only
```

### Step 2: Run Training

#### Stage 1-1: Caption + OCR Pretraining

```bash
python train_stage1_1.py \
    --llm_path $LLM_PATH \
    --vision_tower google/siglip2-so400m-patch14-384 \
    --no_anyres \
    --ocr_mode huggingface \
    --output_dir ./outputs/phase1/stage1-1
```

#### Stage 1-2: Instruction + QA Tuning

```bash
python train_stage1_2.py \
    --llm_path ./outputs/phase1/stage1-1/checkpoint-best \
    --base_llm_path $LLM_PATH \
    --vision_tower google/siglip2-so400m-patch14-384 \
    --use_anyres \
    --vision_lr 2e-6 \
    --use_huggingface \
    --image_dir ./data/images \
    --output_dir ./outputs/phase1/stage1-2 \
    --use_lora \
    --lora_r 64 \
    --lora_alpha 128
```

### Local Data Workflow

If you want to train from PDFs processed inside this repository rather than from the HuggingFace OCR/QA datasets, first generate local data with `data-prepare/`, then pass the generated directories to the Phase 1 scripts.

#### Stage 1-1 with local OCR markdown

```bash
python train_stage1_1.py \
    --llm_path $LLM_PATH \
    --vision_tower google/siglip2-so400m-patch14-384 \
    --ocr_mode precomputed \
    --ocr_data_dir ./data/prepared_data/ocr \
    --pdf_dir ./data/pdf_downloads/other_pdfs \
    --output_dir ./outputs/phase1/stage1-1
```

#### Stage 1-1 two-phase variant with local OCR data

```bash
python train_stage1_1_two_phase.py \
    --llm_path $LLM_PATH \
    --vision_tower google/siglip2-so400m-patch14-384 \
    --ocr_data_dir ./data/prepared_data/ocr \
    --pdf_dir ./data/pdf_downloads/other_pdfs \
    --image_dir ./data/images/coco/train2014 \
    --stair_epochs 10 \
    --ocr_epochs 1 \
    --ocr_mode precomputed \
    --output_dir ./outputs/phase1/stage1-1
```

#### Stage 1-2 with local QA data

```bash
python train_stage1_2.py \
    --llm_path ./outputs/phase1/stage1-1/checkpoint-best \
    --base_llm_path $LLM_PATH \
    --vision_tower google/siglip2-so400m-patch14-384 \
    --qa_data_dir ./data/prepared_data/qa \
    --pdf_dir ./data/pdf_downloads/other_pdfs \
    --output_dir ./outputs/phase1/stage1-2
```

Local OCR and QA data are expected to follow the output layouts documented in `data-prepare/README.md`.

## Training Modes

### Option A: Train only projector (Stage 1-1 default)

```bash
# Vision encoder and LLM are frozen; only projector trains
python train_stage1_1.py --llm_path $LLM_PATH ...
```

### Option B: Train projector + LLM with LoRA

```bash
# Add LoRA to also train the LLM
python train_stage1_1.py --use_lora --lora_r 64 --lora_alpha 128 ...
python train_stage1_2.py --use_lora --lora_r 16 --lora_alpha 32 ...
```

## Output Structure

```
outputs/phase1/
├── stage1-1/
│   ├── checkpoint-best/          # Best checkpoint (by validation loss)
│   │   ├── mm_projector.bin      # Projector weights
│   │   └── vlm_config.json
│   ├── checkpoint-final/         # Final checkpoint
│   ├── checkpoint-epoch{N}/      # Per-epoch checkpoints
│   ├── metrics/
│   │   ├── {run_name}_train.csv  # Training loss
│   │   └── {run_name}_eval.csv   # Validation loss
│   ├── eval_outputs/
│   │   ├── {run_name}_license5_eval.json      # Post-training: License ID 5 raw outputs
│   │   └── {run_name}_ocr_samples_eval.json   # Post-training: OCR sample raw outputs
│   └── plots/
│       └── {run_name}_dashboard.png            # Training dashboard plot
├── stage1-2/
│   ├── checkpoint-best/
│   │   ├── mm_projector.bin      # Projector weights
│   │   └── model.safetensors     # LLM weights
│   └── checkpoint-final/
└── eval_results/
    └── evaluation_results.json   # Evaluation metrics
```

## Requirements

```
torch>=2.0.0
transformers>=4.40.0
datasets>=2.19.0
Pillow>=10.0.0
matplotlib>=3.8.0
tqdm>=4.66.0
peft>=0.10.0
```

Install all dependencies:

```bash
pip install -r requirements.txt
```

## Notes

- Distributed training uses NCCL backend and supports `torchrun`, SLURM, and OpenMPI.
- Gradient checkpointing is enabled by default to reduce memory usage.
- All training uses fixed seed (42) for reproducibility.
- For repository-local PDF workflows, prepare OCR/QA data with `data-prepare/` and use `--ocr_data_dir`, `--qa_data_dir`, and `--pdf_dir` instead of relying only on HuggingFace datasets.
- The pipeline execution order is: **phase1** → **phase2** → **phase3** → **eval**.
- STAIR Captions uses **random multi-caption sampling**: each image has 5 captions, and a different caption is randomly selected at each access, providing 5x effective data diversity.
- After Stage 1-1 training completes, the pipeline automatically evaluates the model on **License ID 5** STAIR samples and **OCR test samples**.

## References

- [LLaVA-1.5](https://arxiv.org/abs/2310.03744): Improved Baselines with Visual Instruction Tuning
- [LLaVA-JP](https://github.com/tosiyuki/LLaVA-JP): Japanese LLaVA implementation
- [SigLIP](https://arxiv.org/abs/2303.15343): Sigmoid Loss for Language Image Pre-Training
- [Training Strategy](https://aclanthology.org/2025.findings-emnlp.666.pdf): VLM training best practices

