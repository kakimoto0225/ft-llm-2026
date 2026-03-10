# DPO: Direct Preference Optimization

> [Japanese README / 日本語版 README はこちら](./README_ja.md)

Preference optimization for model alignment training.

## 📋 Overview

DPO (Direct Preference Optimization) further improves SFT models by training them to prefer correct reasoning over incorrect reasoning. 

**Key Feature**: By default, all available datasets (including the `source` folder) are used for data distillation and training. This creates a unified pipeline that automatically incorporates all available data sources.

### Training Pipeline

```
SFT Model → DPO Pair Generation → DPO Training → Aligned Model
   ↓              ↓                      ↓
Chosen      Rejected (synthetic)    Preference Learning
```

### Key Features

- ✅ **Unified Dataset Processing**: Automatically includes all datasets (source folder included by default)
- ✅ **Synthetic Rejection**: Three strategies for generating negative examples
- ✅ **Preference Learning**: Direct optimization without reward modeling
- ✅ **LoRA Efficient**: Memory-efficient training with LoRA adapters

This directory contains scripts and data processing tools for DPO training.

## Directory Structure

```
DPO/
├── train_dpo.py              # Main DPO training script
├── build_pairs.py            # SFT to DPO pair conversion
├── create_dpo_pairs.py      # DPO pair generation wrapper
├── synth_rejected.py        # Rejected response synthesis logic
├── distill_dpo_main.py      # DPO distillation script
├── run_dpo.sh               # DPO training execution script
└── README.md                # This file
```

## Data Format

### DPO Data Format

DPO training requires pairs of prompts, chosen (preferred) responses, and rejected responses:

```json
{
  "prompt": "<question>...</question>",
  "chosen": "<Problem>...</Problem><Thinking>Correct reasoning...</Thinking><Answer>Correct</Answer>",
  "rejected": "<Problem>...</Problem><Thinking>Incorrect reasoning...</Thinking><Answer>Incorrect</Answer>",
  "strategy": "omit_thinking"
}
```

### Rejected Response Synthesis Strategies

`synth_rejected.py` uses the following strategies to generate rejected responses:

- **omit_thinking**: Remove `<Thinking>` tag
- **tamper_thinking_numbers**: Tamper with numbers in `<Thinking>`
- **tamper_answer**: Change `<Answer>` value to incorrect value

## Training Execution

### Using Pre-built HuggingFace Dataset (Recommended)

You can skip the distillation and pair generation steps entirely and use a pre-built dataset directly from HuggingFace:

```bash
python train_dpo.py \
    --base_model /path/to/base_model \
    --sft_adapter /path/to/sft_adapter \
    --hf_dataset Yana/ft-llm-2026-reasoning-dpo \
    --output_dir /path/to/output \
    --num_gpus 4
```

Dataset: [Yana/ft-llm-2026-reasoning-dpo](https://huggingface.co/datasets/Yana/ft-llm-2026-reasoning-dpo) (130K samples, `prompt`/`chosen`/`rejected` format)

### Using Local JSONL File

```bash
python train_dpo.py \
    --base_model /path/to/base_model \
    --sft_adapter /path/to/sft_adapter \
    --data_file /path/to/dpo_data.jsonl \
    --output_dir /path/to/output \
    --num_gpus 4 \
    --learning_rate 5e-6 \
    --global_batch_size 32 \
    --micro_batch_size 1 \
    --num_epochs 1 \
    --beta 0.1
```

**Note:** DPO training loads the pre-existing SFT adapter via `--sft_adapter`. It does not create a new LoRA config -- there are no `--lora_r` / `--lora_alpha` arguments.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--base_model` | Base model path (required) | - |
| `--sft_adapter` | SFT adapter path | `{REPO_ROOT}/phase2/outputs/Phase2/SFT` |
| `--hf_dataset` | HuggingFace dataset name (takes priority over `--data_file`) | None |
| `--data_file` | DPO data file (JSONL format) | `./output/train_dpo.jsonl` |
| `--output_dir` | Output directory | `{REPO_ROOT}/phase2/outputs/Phase2/DPO` |
| `--num_gpus` | Number of GPUs to use | 4 |
| `--learning_rate` | Learning rate | 5e-6 |
| `--global_batch_size` | Global batch size | 32 |
| `--micro_batch_size` | Micro batch size | 1 |
| `--num_epochs` | Number of epochs | 1 |
| `--beta` | DPO beta parameter | 0.1 |
| `--max_length` | Maximum sequence length | 4096 |
| `--max_prompt_length` | Maximum prompt length | 1024 |
| `--max_steps` | Max training steps (for testing) | -1 |
| `--attn_implementation` | Attention implementation | `flash_attention_2` |

### Using Execution Script

```bash
bash run_dpo.sh
```

Edit paths and parameters (number of GPUs, batch size, etc.) in the script according to your environment.

## Data Preparation

### Converting SFT Format to DPO Format

To convert SFT-formatted data (`messages` format) to DPO format:

```bash
python create_dpo_pairs.py \
    --input_sft_jsonl path/to/sft_data.jsonl \
    --output_dpo_jsonl path/to/dpo_data.jsonl \
    --seed 42 \
    --mix_weights "0.34,0.33,0.33" \
    --require_tags
```

### Full DPO Data Pipeline

For a complete workflow including data distillation from a teacher model:

```bash
# 1. Distill reasoning from teacher model (includes all datasets by default)
python distill_dpo_main.py \
    --model path/to/teacher_model \
    --output_file ./output/distilled_dpo.jsonl \
    --tensor_parallel_size 8 \
    --include_source  # Include source folder (default: True)

# 2. Generate DPO pairs
python create_dpo_pairs.py \
    --input_sft_jsonl ./output/distilled_dpo.jsonl \
    --output_dpo_jsonl ./output/train_dpo.jsonl

# 3. Train DPO model (see Training Execution section)
python train_dpo.py \
    --base_model path/to/base_model \
    --data_file ./output/train_dpo.jsonl
```

### Dataset Source Options

The `distill_dpo_main.py` script handles multiple dataset sources:

```bash
# Include source folder (default behavior)
python distill_dpo_main.py \
    --model path/to/teacher_model \
    --output_file ./output/dpo_all.jsonl \
    --include_source

# Exclude source folder (use --excluded_datasets since --no-include_source
# does not work with store_true action; alternatively omit --include_source)
python distill_dpo_main.py \
    --model path/to/teacher_model \
    --output_file ./output/dpo_no_source.jsonl \
    --excluded_datasets source

# Exclude additional datasets
python distill_dpo_main.py \
    --model path/to/teacher_model \
    --output_file ./output/dpo_filtered.jsonl \
    --excluded_datasets "dataset1" "dataset2"
```

## Training Workflow

1. **Prepare Base Model**
   - Use SFT-trained model or pretrained model

2. **Prepare Data**
   - Prepare DPO-formatted data (`prompt`, `chosen`, `rejected`)
   - Optionally, convert from SFT format to DPO format

3. **Run Training**
   - Execute `train_dpo.py`
   - Or use `run_dpo.sh`

4. **Save Model**
   - Trained model is saved to `--output_dir`
   - Models are saved as LoRA adapters; if you need to merge with the base model, perform a separate merge operation

## Output Structure

```
output_dir/
├── adapter_config.json       # LoRA configuration
├── adapter_model.safetensors # LoRA weights
├── tokenizer_config.json     # Tokenizer configuration
└── ...
```

## Troubleshooting

### Common Issues

1. **Out of Memory (OOM)**
   - Reduce `--micro_batch_size` (e.g., 1 → 0.5)
   - Reduce `--max_length` (e.g., 4096 → 2048)

2. **Training Not Progressing**
   - Adjust `--learning_rate` (e.g., 5e-6 → 1e-5)
   - Adjust `--beta` (e.g., 0.1 → 0.2)

3. **Data Format Errors**
   - Verify that data file contains `prompt`, `chosen`, `rejected` fields
   - Check that JSONL format is correct (each line is valid JSON)

---

## 📚 References

### Research Papers

1. **DPO: Direct Preference Optimization**
   - Paper: https://arxiv.org/abs/2305.18290
   - Rafailov et al. (2023)
   - "Direct Preference Optimization: Your Language Model is Secretly a Reward Model"

2. **LoRA: Low-Rank Adaptation**
   - Paper: https://arxiv.org/abs/2106.09685
   - Hu et al. (2021)

3. **RLHF (Related Work)**
   - Paper: https://arxiv.org/abs/2203.02155
   - Ouyang et al. (2022)
   - "Training language models to follow instructions with human feedback"

### Datasets

| Dataset | Size | Source | License |
|---------|------|--------|---------|
| OpenHermes 2.5 | 1M+ | Teknium | Apache 2.0 |
| UltraFeedback | 64K | OpenBMB | MIT |
| GSM8K | 7.5K | OpenAI | MIT |
| MATH | 12.5K | Hendrycks et al. | MIT |

### Tools

- [TRL](https://github.com/huggingface/trl) - DPO implementation
- [vLLM](https://github.com/vllm-project/vllm) - Fast inference
- [PEFT](https://github.com/huggingface/peft) - LoRA adapters
