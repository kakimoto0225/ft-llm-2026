# Phase 2: LLM Fine-tuning

> [Japanese README / 日本語版 README はこちら](./README_ja.md)

Mathematical reasoning enhancement through Supervised Fine-Tuning (SFT) and Direct Preference Optimization (DPO).

Phase 2 (SFT/DPO) was primarily implemented and executed by [Genshin Kakimoto](https://github.com/kakimoto0225).

See also the co-authored repository: [AtsushiYanaigsawa768/ft-llm-2026](https://github.com/AtsushiYanaigsawa768/ft-llm-2026)

> **Warning:** The data generation/distillation scripts (Step 0) may not function correctly due to API changes and dependency issues. Pre-generated datasets are available on HuggingFace as an alternative.

### Pre-generated Datasets (Recommended)

Instead of running distillation, you can directly use pre-generated datasets:

| Dataset | URL | Purpose |
|---------|-----|---------|
| SFT Dataset | [Yana/ft-llm-2026-reasoning-sft](https://huggingface.co/datasets/Yana/ft-llm-2026-reasoning-sft) | SFT training data |
| DPO Dataset | [Yana/ft-llm-2026-reasoning-dpo](https://huggingface.co/datasets/Yana/ft-llm-2026-reasoning-dpo) | DPO training data |

## Overview

Phase 2 focuses on improving the mathematical reasoning capabilities of LLM-JP-4-8B-Instruction-model through a two-stage training process:

1. **SFT (Supervised Fine-Tuning)**: Train the model to generate detailed reasoning paths using data distilled from a teacher model
2. **DPO (Direct Preference Optimization)**: Further align the model to prefer correct reasoning over incorrect reasoning

### Training Pipeline

```mermaid
graph TD
    A[Base Model] --> B[Step 0: Data Distillation]
    B --> C[Teacher Model generates reasoning traces]
    C --> D[Step 1: SFT Training]
    D --> E[SFT Model]
    E --> F[Step 2: DPO Pair Generation]
    F --> G[Step 3: DPO Training]
    G --> H[Final Model]
    H --> I[Evaluation]
```

### Key Features

- ✅ **Knowledge Distillation**: Extract reasoning from large teacher models (Qwen3-30B)
- ✅ **Unified Dataset Processing**: Automatically processes all available datasets
- ✅ **Flexible Configuration**: Easily include/exclude specific datasets
- ✅ **LoRA Adaptation**: Efficient fine-tuning with Low-Rank Adaptation
- ✅ **Production Ready**: PBS job scripts for cluster environments

## 🗂️ Directory Structure

```
phase2/
├── README.md               # This file
│
├── SFT/                   # Supervised Fine-Tuning
│   ├── README.md
│   ├── train_sft.py          # Main training script
│   ├── distill_main.py       # Knowledge distillation from teacher
│   ├── prompts.py            # Prompt templates
│   ├── dataset/              # Training datasets (symlink)
│   │   ├── gsm8k/
│   │   ├── math/
│   │   ├── hendrycks/
│   │   ├── svamp/
│   │   ├── aqua/
│   │   ├── math_instruct/
│   │   ├── mgsm_ja/
│   │   ├── openr1_math/
│   │   ├── orca_math/
│   │   ├── numina_math/
│   │   └── open_math_reasoning/  # Now included by default
│   └── output/               # Generated distilled data
│
├── DPO/                   # Direct Preference Optimization
│   ├── README.md
│   ├── train_dpo.py          # Main training script
│   ├── distill_dpo_main.py   # Knowledge distillation for DPO
│   ├── build_pairs.py        # SFT → DPO pair conversion
│   ├── create_dpo_pairs.py   # DPO pair generation wrapper
│   ├── synth_rejected.py     # Rejected response synthesis
│   ├── run_dpo.sh            # PBS job script
│   ├── dataset/              # DPO datasets (symlink)
│   │   ├── source/           # Source datasets (included by default)
│   │   │   ├── openhermes_dpo/
│   │   │   └── ultrafeedback/
│   │   ├── gsm8k/
│   │   ├── math/
│   │   ├── hendrycks/
│   │   ├── svamp/
│   │   └── aqua/
│   └── output/               # Generated DPO pairs
│
└── outputs/               # Training outputs (gitignored)
    └── Phase2/
        ├── SFT/              # SFT LoRA adapters
        └── DPO/              # DPO LoRA adapters
```

## 🚀 Quick Start

### Prerequisites

**System Requirements:**
- Python 3.10+
- CUDA 11.8+
- Multi-GPU system recommended (4-8 GPUs)
- 80GB+ GPU VRAM for 8B models (or use LoRA)

**For ABCI:**
- Group access configured
- PBS job submission permissions

### Installation

1. **Navigate to phase2:**
```bash
cd phase2
```

2. **Set up environment:**
```bash
python -m venv venv
source venv/bin/activate
pip install torch transformers trl peft bitsandbytes datasets accelerate
pip install vllm  # For distillation
```

### Quick Training Test

**SFT Quick Test:**
```bash
cd SFT
python train_sft.py \
    --base_model path/to/base_model \
    --data_file ./output/distilled_sft.jsonl \
    --output_dir ./test_output \
    --num_epochs 1 \
    --max_steps 10  # Quick test with limited steps
```

## 📖 Complete Workflow

### Step 0: Data Distillation (Optional)

Generate training data using a large teacher model.

#### SFT Data Distillation

**Process all math datasets (all datasets included by default):**

```bash
cd SFT

python distill_main.py \
    --model path/to/teacher_model \
    --output_file ./output/distilled_sft.jsonl \
    --tensor_parallel_size 8 \
    --max_new_tokens 512
```

**Available Datasets:**
| Dataset | Description | Size | Status |
|---------|-------------|------|--------|
| `gsm8k` | Grade School Math 8K | 7,473 | ✅ Included |
| `math` | MATH competition problems | 7,500 | ✅ Included |
| `hendrycks` | MATH dataset variant | 12,500 | ✅ Included |
| `svamp` | Simple math problems | 1,000 | ✅ Included |
| `aqua` | Algebra questions | 100,000 | ✅ Included |
| `math_instruct` | Math instruction dataset | 262,000 | ✅ Included |
| `mgsm_ja` | Japanese GSM8K | 250 | ✅ Included |
| `openr1_math` | OpenR1 Math | 10,000 | ✅ Included |
| `orca_math` | Orca Math | 200,000 | ✅ Included |
| `numina_math` | Numina Math | 50,000 | ✅ Included |
| `open_math_reasoning` | Math reasoning | 100,000 | ✅ Included |

**Key Options:**
```bash
--model path/to/teacher_model          # Teacher model path (required)
--output_file ./output/distilled.jsonl # Output file
--dataset_base ./dataset               # Dataset directory
--excluded_datasets dataset_name       # Datasets to exclude (default: none)
--tensor_parallel_size 8               # Number of GPUs
--max_new_tokens 512                   # Max generation length
--max_model_len 4096                   # Max context length
--limit_per_dataset 1000               # Limit per dataset (testing)
```

**For detailed instructions, see [SFT/README.md](SFT/README.md)**

---

#### DPO Data Distillation

**Process all datasets (includes source folder by default):**

```bash
cd DPO

# Include all datasets (default behavior)
python distill_dpo_main.py \
    --model path/to/teacher_model \
    --output_file ./output/distilled_dpo.jsonl \
    --tensor_parallel_size 8 \
    --include_source  # Default: True
```

**Exclude source folder:**
```bash
python distill_dpo_main.py \
    --model path/to/teacher_model \
    --output_file ./output/distilled_dpo_no_source.jsonl \
    --excluded_datasets source
```

**Available Datasets:**

The DPO distillation script only has handlers for datasets in the `source/` subfolder:

| Dataset | Location | Description | Status |
|---------|----------|-------------|--------|
| `openhermes_dpo` | source/ | OpenHermes DPO data | ✅ Supported |
| `ultrafeedback` | source/ | UltraFeedback | ✅ Supported |

**Key Options:**
```bash
--model path/to/teacher_model          # Teacher model (required)
--output_file ./output/distilled.jsonl # Output file
--dataset_base ./dataset               # Dataset directory (default: DPO/dataset)
--include_source                       # Include source/ folder (default: True)
--excluded_datasets dataset1 dataset2  # Additional exclusions
--tensor_parallel_size 8               # Number of GPUs
--max_new_tokens 1024                  # Max generation length (longer for DPO)
```

**For detailed instructions, see [DPO/README.md](DPO/README.md)**

---

### Step 1: SFT Training

Train the base model using distilled data.

**Command:**
```bash
cd SFT

python train_sft.py \
    --base_model path/to/base_model \
    --data_file ./output/distilled_sft.jsonl \
    --output_dir ./outputs/Phase2/SFT \
    --num_gpus 4 \
    --learning_rate 2e-4 \
    --global_batch_size 64 \
    --micro_batch_size 2 \
    --num_epochs 1 \
    --lora_r 32 \
    --lora_alpha 64
```

**Key Parameters:**
| Parameter | Description | Default | Recommended |
|-----------|-------------|---------|-------------|
| `--base_model` | Base model path | - | Required |
| `--data_file` | Training data JSONL | `./output/train_sft.jsonl` | Use distilled data |
| `--output_dir` | Output directory | `{REPO_ROOT}/phase2/outputs/Phase2/SFT` | - |
| `--num_gpus` | Number of GPUs | 4 | 4-8 |
| `--learning_rate` | Learning rate | 2e-4 | 1e-4 to 5e-4 |
| `--global_batch_size` | Global batch size | 64 | 32-128 |
| `--micro_batch_size` | Per-device batch size | 2 | 1-2 |
| `--num_epochs` | Training epochs | 1 | 1-3 |
| `--lora_r` | LoRA rank | 32 | 32-128 |
| `--lora_alpha` | LoRA alpha | 64 | 64-256 |
| `--max_seq_length` | Max sequence length | 4096 | 2048-8192 |

**Output:** LoRA adapter saved to `{output_dir}/`

**For detailed instructions, see [SFT/README.md](SFT/README.md)**

---

### Step 2: DPO Pair Generation

Convert SFT data to DPO format (prompt, chosen, rejected).

**Command:**
```bash
cd DPO

python create_dpo_pairs.py \
    --input_sft_jsonl ./output/distilled_dpo.jsonl \
    --output_dpo_jsonl ./output/train_dpo.jsonl \
    --seed 42 \
    --mix_weights "0.34,0.33,0.33"
```

**Rejection Strategies:**
| Strategy | Weight | Description |
|----------|--------|-------------|
| `omit_thinking` | 0.34 | Remove `<Thinking>` tags entirely |
| `tamper_thinking_numbers` | 0.33 | Corrupt numbers in reasoning |
| `tamper_answer` | 0.33 | Change final answer |

**Key Options:**
```bash
--input_sft_jsonl ./output/distilled.jsonl  # Input SFT data
--output_dpo_jsonl ./output/train_dpo.jsonl # Output DPO pairs
--seed 42                                    # Random seed
--mix_weights "0.34,0.33,0.33"              # Strategy weights
--require_tags                               # Require proper XML tags
```

**For detailed instructions, see [DPO/README.md](DPO/README.md)**

---

### Step 3: DPO Training

Train the model with preference optimization.

**Command:**
```bash
cd DPO

python train_dpo.py \
    --base_model path/to/base_model \
    --sft_adapter path/to/sft_adapter \
    --data_file ./output/train_dpo.jsonl \
    --output_dir ./outputs/Phase2/DPO \
    --num_gpus 4 \
    --learning_rate 5e-6 \
    --global_batch_size 32 \
    --micro_batch_size 1 \
    --num_epochs 1 \
    --beta 0.1
```

**Or use PBS script:**
```bash
bash run_dpo.sh
```

**Key Parameters:**
| Parameter | Description | Default | Recommended |
|-----------|-------------|---------|-------------|
| `--base_model` | Base model path | - | Required |
| `--sft_adapter` | SFT adapter path | - | Use Step 1 output |
| `--data_file` | DPO training data | `./output/train_dpo.jsonl` | Use Step 2 output |
| `--output_dir` | Output directory | `./outputs/Phase2/DPO` | - |
| `--learning_rate` | Learning rate | 5e-6 | 1e-6 to 1e-5 |
| `--beta` | DPO beta parameter | 0.1 | 0.05-0.2 |
| `--num_epochs` | Training epochs | 1 | 1-2 |

**Output:** LoRA adapter saved to `{output_dir}/`

**For detailed instructions, see [DPO/README.md](DPO/README.md)**

---

## 📊 Data Formats

### SFT Data Format

```json
{
  "messages": [
    {
      "role": "user",
      "content": "<question>If John has 5 apples and gives 2 to Mary, how many does he have left?</question>"
    },
    {
      "role": "assistant",
      "content": "<Problem>John starts with 5 apples and gives away 2.</Problem><Thinking>Initial apples: 5\nApples given: 2\nRemaining: 5 - 2 = 3</Thinking><Answer>3</Answer>"
    }
  ],
  "origin_dataset": "gsm8k"
}
```

### DPO Data Format

```json
{
  "prompt": "<question>If John has 5 apples and gives 2 to Mary, how many does he have left?</question>",
  "chosen": "<Problem>John starts with 5 apples and gives away 2.</Problem><Thinking>Initial apples: 5\nApples given: 2\nRemaining: 5 - 2 = 3</Thinking><Answer>3</Answer>",
  "rejected": "<Problem>John starts with 5 apples and gives away 2.</Problem><Thinking></Thinking><Answer>3</Answer>",
  "strategy": "omit_thinking"
}
```

### XML Tags Explanation

| Tag | Purpose | Example |
|-----|---------|---------|
| `<question>` | User query | `<question>What is 2+2?</question>` |
| `<Problem>` | Problem restatement | `<Problem>Calculate 2 plus 2</Problem>` |
| `<Thinking>` | Reasoning process | `<Thinking>2 + 2 = 4</Thinking>` |
| `<Answer>` | Final answer | `<Answer>4</Answer>` |

---

## 🔧 Environment Setup

### Required Python Packages

**Core Dependencies:**
```txt
torch==2.4.0
torchvision==0.19.0
torchaudio==2.4.0
transformers==4.46.0
trl==0.12.0
peft==0.7.1
bitsandbytes==0.44.1
datasets==2.21.0
accelerate==0.34.0
```

**For Distillation:**
```txt
vllm==0.6.3.post1
```

**Optional (Performance):**
```txt
flash-attn>=2.5.0
deepspeed==0.15.4
wandb  # For experiment tracking
scipy
sentencepiece
protobuf
```

**Complete requirements.txt location:** `phase2/env/src/requirements.txt`

### Installation

**Local Environment:**
```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

**ABCI Environment:**
```bash
# Load modules
module load python/3.10 cuda/11.8

# Run setup script
bash setup_env.sh

# Activate environment
source venv/bin/activate
```

### Hardware Requirements

| Training Stage | Min GPUs | Min VRAM | Recommended |
|----------------|----------|----------|-------------|
| Distillation | 1 | 40GB | 8x A100 80GB |
| SFT (8B model) | 4 | 40GB/GPU | 4x A100 40GB |
| DPO (8B model) | 4 | 40GB/GPU | 4x A100 40GB |

---

## 🛠️ Troubleshooting

### Common Issues

#### 1. Out of Memory (OOM)

**Symptoms:**
```
RuntimeError: CUDA out of memory
```

**Solutions:**
```bash
# Reduce batch size
--micro_batch_size 1

# Reduce sequence length (SFT: --max_seq_length, DPO: --max_length)
--max_seq_length 2048  # for SFT
--max_length 2048      # for DPO

# Use LoRA with lower rank (SFT only)
--lora_r 16  # instead of 32
```

#### 2. Slow Training

**Solutions:**
```bash
# Use Flash Attention
pip install flash-attn

# Increase batch size (if memory allows)
--micro_batch_size 2

# DPO: set attention implementation
--attn_implementation flash_attention_2
```

#### 3. Data Loading Errors

**Symptoms:**
```
FileNotFoundError: dataset not found
```

**Solutions:**
```bash
# Download datasets
python download_datasets.py

# Check dataset structure
ls -R SFT/dataset/
ls -R DPO/dataset/

# Verify dataset format
python -c "from datasets import load_from_disk; ds = load_from_disk('SFT/dataset/gsm8k'); print(len(ds))"
```

#### 4. vLLM Errors (Distillation)

**Symptoms:**
```
ValueError: prompt longer than max_model_len
```

**Solutions:**
```bash
# Increase max_model_len
--max_model_len 8192

# Reduce max_new_tokens
--max_new_tokens 512

# Use sharding
--num_shards 4 --shard_idx 0  # Process in chunks
```

#### 5. LoRA Adapter Issues

**Symptoms:**
```
KeyError: 'lora_alpha'
```

**Solutions:**
```bash
# Verify adapter structure
ls path/to/adapter/
# Should contain: adapter_config.json, adapter_model.safetensors

# Check adapter config
cat path/to/adapter/adapter_config.json

# Merge adapter if needed (see merge scripts)
```

### Performance Tips

**Optimize GPU Utilization:**
```bash
# Monitor GPU usage
nvidia-smi -l 1

# Use tensor parallelism (for distillation)
--tensor_parallel_size 2
```

**Optimize Memory:**
```bash
# Clear cache between runs
python -c "import torch; torch.cuda.empty_cache()"

# Increase gradient accumulation by adjusting global_batch_size / micro_batch_size ratio
--global_batch_size 64 --micro_batch_size 1  # = 16 accum steps on 4 GPUs
```

---

## 📚 References

### Research Papers

1. **DPO (Direct Preference Optimization)**
   - Rafailov et al. (2023)
   - Paper: https://arxiv.org/abs/2305.18290
   - "Direct Preference Optimization: Your Language Model is Secretly a Reward Model"

2. **LoRA (Low-Rank Adaptation)**
   - Hu et al. (2021)
   - Paper: https://arxiv.org/abs/2106.09685
   - "LoRA: Low-Rank Adaptation of Large Language Models"

3. **GSM8K Benchmark**
   - Cobbe et al. (2021)
   - Paper: https://arxiv.org/abs/2110.14168
   - "Training Verifiers to Solve Math Word Problems"

4. **Qwen Technical Report**
   - Qwen Team (2023)
   - Paper: https://arxiv.org/abs/2309.16609
   - Model: https://huggingface.co/Qwen

### Datasets

| Dataset | Source | Size | License | URL |
|---------|--------|------|---------|-----|
| GSM8K | OpenAI | 8.5K | MIT | [Link](https://github.com/openai/grade-school-math) |
| MATH | Hendrycks | 12.5K | MIT | [Link](https://github.com/hendrycks/math) |
| OpenHermes | Teknium | 1M+ | Apache 2.0 | [Link](https://huggingface.co/datasets/teknium/OpenHermes-2.5) |
| UltraFeedback | OpenBMB | 64K | MIT | [Link](https://huggingface.co/datasets/openbmb/UltraFeedback) |
| MGSM | Google | 250 | CC-BY-4.0 | [Link](https://github.com/google-research/multilingual-t5) |
| Orca Math | Microsoft | 200K | MIT | [Link](https://huggingface.co/datasets/microsoft/orca-math-word-problems-200k) |
| Numina Math | AI2 | 50K | Apache 2.0 | [Link](https://huggingface.co/datasets/AI-MO/NuminaMath-CoT) |
| OpenR1 Math | OpenR1 | 10K | Apache 2.0 | [Link](https://huggingface.co/datasets/openr1/openr1-math) |
| SVAMP | ASU | 1K | MIT | [Link](https://github.com/arkilpatel/SVAMP) |
| AQUA-RAT | Google | 100K | Apache 2.0 | [Link](https://github.com/deepmind/AQuA) |
| Math Instruct | Community | 262K | Various | [Link](https://huggingface.co/datasets/TIGER-Lab/MathInstruct) |

### Dataset Download

**Automatic Download (Recommended):**
```bash
python download_datasets.py
```

**Implementation note:** `phase2/download_datasets.py` still contains placeholder base paths (`{REPO_ROOT}/...`). Replace them with actual paths before running it directly.

**Exact dataset IDs currently hard-coded in `phase2/download_datasets.py`:**

| Category | Dataset ID |
|---------|------------|
| SFT | `sbintuitions/MGSM_ja` |
| SFT | `TIGER-Lab/MathInstruct` |
| SFT | `nvidia/OpenMathReasoning` |
| SFT | `open-r1/OpenR1-Math-220k` |
| SFT | `microsoft/orca-math-word-problems-200k` |
| SFT | `AI-MO/NuminaMath-1.5` |
| DPO | `HuggingFaceH4/ultrafeedback_binarized` |
| DPO | `argilla/OpenHermes2.5-dpo-binarized-alpha` |

**Manual Download via Hugging Face:**
```python
from datasets import load_dataset

# SFT datasets
load_dataset("openai/gsm8k", "main")
load_dataset("hendrycks/competition_math")
load_dataset("microsoft/orca-math-word-problems-200k")
load_dataset("AI-MO/NuminaMath-CoT")

# DPO datasets
load_dataset("teknium/OpenHermes-2.5")
load_dataset("openbmb/UltraFeedback")
```

**Dataset Organization:**
- SFT datasets: `phase2/SFT/dataset/`
- DPO datasets: `phase2/DPO/dataset/`
- Use symlinks to avoid duplication across projects

### Tools & Libraries

- **[Transformers](https://github.com/huggingface/transformers)** - Model training framework
- **[TRL](https://github.com/huggingface/trl)** - Reinforcement learning for transformers
- **[vLLM](https://github.com/vllm-project/vllm)** - Fast inference engine
- **[PEFT](https://github.com/huggingface/peft)** - Parameter-efficient fine-tuning
- **[Accelerate](https://github.com/huggingface/accelerate)** - Distributed training
- **[DeepSpeed](https://github.com/microsoft/DeepSpeed)** - Training optimization

## Chat Template & Input Prompts

### SFT Training Format

The SFT training uses XML-structured prompts for mathematical reasoning:

**System Prompt:**
```
You are an advanced mathematical AI assistant. Your task is to solve the given math problem step-by-step and provide a final answer.
```
(日本語: 「あなたは高度な数学AIアシスタントです。与えられた数学問題をステップバイステップで解き、最終回答を提示してください。」)

**Output Format:**
```xml
<Problem>
(Problem statement)
</Problem>

<Thinking>
(Step-by-step reasoning)
</Thinking>

<Answer>
(Final answer in \boxed{})
</Answer>
```

**User Input Format:**
```
Solve the following problem.

Problem:
{problem_text}

Reference Solution:
{reference_solution}
```
(日本語: 「以下の問題を解いてください。\n\n問題:\n{problem_text}\n\n参考解法:\n{reference_solution}」)

## Implementation Notes

- In `phase2/DPO/distill_dpo_main.py`, `--include_source` is effectively treated as enabled in the documented default workflow. Use `--excluded_datasets source` if you need to exclude `source/` explicitly.
- `phase2/DPO/run_dpo.sh` passes `--lora_r`, `--lora_alpha`, and `--lora_dropout`, but `phase2/DPO/train_dpo.py` does not define those arguments. If you use the shell script as-is, adjust the script or the trainer arguments first.
