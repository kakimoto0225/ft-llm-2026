# Phase 3: Domain Fine-tuning

> [Japanese README / 日本語版 README はこちら](./README_ja.md)

Fine-tunes the LLM (or full VLM) on financial QA datasets to improve domain-specific reasoning. This phase trains on three public financial QA benchmarks -- **ConvFinQA**, **FinQA**, and **TAT-QA** -- as well as **domain-specific QA** pairs generated from scraped Japanese government PDFs (CAO, FSA, MOF).

**Note:** EDINET data is NOT used in this phase due to competition time constraints.

## Architecture Overview

```
Phase 1 Checkpoint ──────────────────────────────────────────────┐
     │                                                            │
     ▼                                                            │
┌──────────────────────────────────────────────────────────┐      │
│  Text-only Financial QA Fine-tuning                       │      │
│  (ConvFinQA, FinQA, TAT-QA)                               │      │
│  → Trains LLM only (no vision components)                  │      │
└──────────────────────────────────────────────────────────┘      │
                                                                   │
┌──────────────────────────────────────────────────────────┐      │
│  Domain-Specific VLM Fine-tuning                          │      │
│  (train_domain_qa.py)                                     │◄─────┘
│  → Trains Projector + LLM with PDF page images            │
│  → Vision Encoder remains frozen                          │
└──────────────────────────────────────────────────────────┘
     │
     ▼
  Output: Domain-adapted LLM / VLM
```

## Training Scripts

| Script | Purpose | Input |
|--------|---------|-------|
| `train_convfinqa.py` | Multi-turn conversational financial QA | ConvFinQA dataset |
| `train_finqa.py` | Single-turn numerical reasoning | FinQA dataset |
| `train_tatqa.py` | Hybrid tabular-textual QA | TAT-QA dataset |
| `train_domain_qa.py` | VLM fine-tuning with PDF page images | Domain-specific QA + PDFs |
| `download_datasets.py` | Download ConvFinQA, FinQA, TAT-QA from GitHub | - |

## Hyperparameters

| Parameter | ConvFinQA / FinQA / TAT-QA | Domain QA | Notes |
|-----------|---------------------------|-----------|-------|
| `learning_rate` | 2e-5 | 2e-5 | - |
| `batch_size` | 2 | 2 | Per-device |
| `gradient_accumulation_steps` | 8 | 8 | Effective batch = 16 per GPU |
| `epochs` | 3 | 3 | - |
| `warmup_ratio` | 0.03 | 0.03 | Standard warmup |
| `weight_decay` | 0.01 | 0.01 | Standard regularization |
| `max_seq_length` | 2048 | 2048 | Token limit per sample |
| `mixed_precision` | bf16 | bf16 | Recommended for modern GPUs |
| `seed` | 42 | 42 | Fixed for reproducibility |

## Dataset Support

### Financial QA Datasets

| Dataset | Source | Samples | Format |
|---------|--------|---------|--------|
| ConvFinQA | [czyssrs/ConvFinQA](https://github.com/czyssrs/ConvFinQA) | ~3.6k conversations | Multi-turn conversational |
| FinQA | [czyssrs/FinQA](https://github.com/czyssrs/FinQA) | ~8k questions | Single-turn numerical reasoning |
| TAT-QA | [NExTplusplus/TAT-QA](https://github.com/NExTplusplus/TAT-QA) | ~16.5k questions | Hybrid tabular-textual |

### Domain-Specific QA Dataset

| Dataset | HuggingFace | Samples | Images Required |
|---------|-------------|---------|-----------------|
| ft-llm-2026-domain-specific-qa | [Yana/ft-llm-2026-domain-specific-qa](https://huggingface.co/datasets/Yana/ft-llm-2026-domain-specific-qa) | Variable | PDF page images (rendered at runtime) |

## Project Structure

```
phase3/
├── datasets/
│   ├── ConvFinQA/             # ConvFinQA dataset (downloaded)
│   ├── FinQA/                 # FinQA dataset (downloaded)
│   └── TAT-QA/               # TAT-QA dataset (downloaded)
├── download_datasets.py       # Dataset downloader (GitHub repos)
├── train_convfinqa.py         # ConvFinQA fine-tuning
├── train_finqa.py             # FinQA fine-tuning
├── train_tatqa.py             # TAT-QA fine-tuning
├── train_domain_qa.py         # Domain-specific QA with PDF images
├── requirements.txt           # Python dependencies
├── README.md                  # This file
└── README_ja.md               # Japanese README
```

## Quick Start

### Step 1: Download Datasets

```bash
# Download all datasets (ConvFinQA, FinQA, TAT-QA)
python download_datasets.py --output_dir ./datasets

# Download a specific dataset only
python download_datasets.py --output_dir ./datasets --datasets ConvFinQA

# Force re-download
python download_datasets.py --output_dir ./datasets --force
```

### Step 2: Text-only Financial QA Fine-tuning

#### ConvFinQA (Multi-turn Conversational)

```bash
# Single GPU
python train_convfinqa.py \
    --llm_path llm-jp/llm-jp-4-8b \
    --data_path ./datasets/ConvFinQA/data.zip \
    --output_dir ./outputs/convfinqa

# Distributed (8 GPUs)
torchrun --nproc_per_node=8 train_convfinqa.py \
    --llm_path llm-jp/llm-jp-4-8b \
    --data_path ./datasets/ConvFinQA/data.zip \
    --output_dir ./outputs/convfinqa
```

#### FinQA (Single-turn Numerical Reasoning)

```bash
python train_finqa.py \
    --llm_path llm-jp/llm-jp-4-8b \
    --data_path ./datasets/FinQA \
    --output_dir ./outputs/finqa
```

#### TAT-QA (Hybrid Tabular-Textual)

```bash
python train_tatqa.py \
    --llm_path llm-jp/llm-jp-4-8b \
    --data_path ./datasets/TAT-QA \
    --output_dir ./outputs/tatqa
```

### Step 3: Domain-Specific QA Fine-tuning (with PDF images)

```bash
# Single GPU
python train_domain_qa.py \
    --llm_path ./outputs/phase1/stage1-2/checkpoint-final \
    --vision_tower google/siglip2-so400m-patch14-384 \
    --qa_data_dir ./prepared_data/domain_qa \
    --pdf_dir ./pdf_downloads/specified_pdfs \
    --output_dir ./outputs/phase3/domain_qa

# Distributed (8 GPUs)
torchrun --nproc_per_node=8 train_domain_qa.py \
    --llm_path ./outputs/phase1/stage1-2/checkpoint-final \
    --vision_tower google/siglip2-so400m-patch14-384 \
    --qa_data_dir ./prepared_data/domain_qa \
    --pdf_dir ./pdf_downloads/specified_pdfs \
    --output_dir ./outputs/phase3/domain_qa
```

## Training Modes

### Text-only Fine-tuning (ConvFinQA, FinQA, TAT-QA)

These scripts fine-tune the LLM without vision components. Supports full fine-tuning, LoRA, and 4-bit quantization.

```bash
# Full fine-tuning (default)
python train_convfinqa.py --llm_path llm-jp/llm-jp-4-8b ...

# LoRA fine-tuning
python train_convfinqa.py --use_lora --lora_r 16 --lora_alpha 32 ...

# 4-bit quantized + LoRA
python train_convfinqa.py --use_4bit --use_lora ...
```

### VLM Fine-tuning (Domain QA)

These scripts fine-tune the full VLM pipeline (Projector + LLM) with vision input from PDF pages.

```bash
# Domain QA with LoRA
python train_domain_qa.py --use_lora --lora_r 128 --lora_alpha 256 ...
```

## Output Structure

```
outputs/<dataset_name>/
├── checkpoint-best/             # Best model (lowest validation loss)
├── checkpoint-epoch1/           # Epoch 1 checkpoint
├── checkpoint-epoch2/           # Epoch 2 checkpoint
├── checkpoint-epoch3/           # Epoch 3 checkpoint
├── checkpoint-final/            # Final model after all epochs
├── metrics/
│   ├── <run_name>_train_metrics.csv   # Step-level training metrics
│   ├── <run_name>_eval_metrics.csv    # Per-epoch validation metrics
│   ├── <run_name>_test_metrics.csv    # Per-epoch test metrics
│   ├── <run_name>_epoch_metrics.csv   # Epoch summary
│   ├── <run_name>_config.json         # Training configuration snapshot
│   ├── <run_name>_summary.json        # Final training summary
│   └── <run_name>_test_examples_epoch*.txt  # Test generation examples
└── plots/
    ├── <run_name>_dashboard.png       # Combined 4-panel dashboard
    ├── <run_name>_training_loss.png   # Loss over steps
    ├── <run_name>_learning_rate.png   # LR schedule
    └── <run_name>_epoch_comparison.png # Train vs eval per epoch
```

Each checkpoint directory contains model weights, tokenizer files, and `training_state.bin` (optimizer/scheduler state).

For VLM scripts (`train_domain_qa.py`), checkpoints additionally contain:
- `mm_projector.bin` -- MLP projector weights
- `vlm_config.json` -- VLM configuration (vision hidden size, LLM hidden size, etc.)

## Requirements

```
torch>=2.0.0
transformers>=4.40.0
datasets>=2.19.0
Pillow>=10.0.0
tqdm>=4.66.0
matplotlib>=3.8.0
PyMuPDF>=1.23.0

# Optional
bitsandbytes>=0.41.0    # For 4-bit quantization
peft>=0.5.0             # For LoRA fine-tuning
```

Install all dependencies:

```bash
pip install -r requirements.txt
```

## Notes

- **Datasets**: ConvFinQA uses conversational (multi-turn) data; FinQA and TAT-QA use single-turn formats. TAT-QA includes hybrid tabular-textual contexts with 16,552 questions.
- **Distributed training**: All scripts use DDP (DistributedDataParallel) and detect `RANK`/`WORLD_SIZE` environment variables, SLURM variables, or OpenMPI variables automatically. Launch with `torchrun --nproc_per_node=N` for multi-GPU. DeepSpeed and FSDP are NOT supported.
- **LoRA**: Disabled by default for text-only scripts. `train_domain_qa.py` uses larger LoRA settings (r=128, alpha=256) when enabled.
- **4-bit quantization**: Available via `--use_4bit` in ConvFinQA, FinQA, and TAT-QA scripts. Requires `bitsandbytes`.
- **PyMuPDF**: Required by `train_domain_qa.py` for rendering PDF pages to images at runtime.
- **Checkpointing**: Training saves checkpoints per epoch (`checkpoint-epoch{N}`), plus `checkpoint-best` (lowest validation loss) and `checkpoint-final`. The `--save_steps` and `--eval_steps` arguments are accepted but currently unused -- saving and evaluation happen only at epoch boundaries. The `--save_total_limit` argument (text-only scripts) is accepted but not enforced.
- **No checkpoint resume**: Although `training_state.bin` is saved inside each checkpoint, automatic resume from checkpoint is NOT implemented. Re-running the same command starts training from scratch.
- **VLM import path**: `train_domain_qa.py` uses `Path(__file__).parent.parent.parent / 'phase1'` to locate the phase1 model code. This path assumes `phase3/` is nested two levels deep in the repo. If the repo structure changes, this import may break.
- **No EDINET**: EDINET-Bench data is not used in this phase due to competition time constraints.
- **Logging**: Local CSV + matplotlib (no wandb/tensorboard).
- The pipeline execution order is: **phase1** (VLM pre-training) -> **phase2** (SFT/DPO) -> **phase3** (domain fine-tuning) -> **eval**.

## Data Generation Prompts

### Question Generation (data-prepare/2_3_domain_qa)

The domain-specific QA pairs ([Yana/ft-llm-2026-domain-specific-qa](https://huggingface.co/datasets/Yana/ft-llm-2026-domain-specific-qa)) were generated using a two-stage process with Qwen3-VL:

**Stage 1 - Question Generation:**
The model analyzes financial document images and generates 3-5 questions per page.
- Type A: Numeric Extraction & Comprehension (Easy)
- Type B: Rate of Change & Comparison (Medium)
- Type C: Financial Formula Application (Medium-Hard)
- Type D: Complex Reasoning (Hard)

System prompt (excerpt):
```
You are an expert in financial and economic education.
Based on the attached document, create 3-5 questions that meet the following requirements...
```
(日本語: 「あなたは金融・経済教育の専門家です。添付の文書に基づき、以下の要件を満たす3〜5問の質問を作成してください...」)

**Stage 2 - Answer Generation:**
A separate model call generates structured answers with reasoning steps.

Output format:
```json
{
  "answer": "Concise answer with correct format/unit",
  "reasoning": "Step-by-step calculation process",
  "explanation": "Supplementary context"
}
```

## References

- [ConvFinQA](https://arxiv.org/abs/2210.03849): Exploring the Chain of Numerical Reasoning in Conversational Finance QA
- [FinQA](https://arxiv.org/abs/2109.00122): A Dataset of Numerical Reasoning over Financial Data
- [TAT-QA](https://arxiv.org/abs/2105.07624): A Question Answering Benchmark on a Hybrid of Tabular and Textual Content in Finance
