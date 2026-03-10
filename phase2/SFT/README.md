# SFT: Supervised Fine-Tuning

> [Japanese README / 日本語版 README はこちら](./README_ja.md)

Knowledge distillation from teacher model for fine-tuning student models.

## 📋 Overview

SFT (Supervised Fine-Tuning) distills knowledge from a large teacher model (e.g., Qwen3-30B) to train a smaller student model. The training process teaches the model to generate structured reasoning traces using XML tags.

### Training Pipeline

```
Teacher Model → Distillation → Training Data → SFT Training → Fine-tuned Model
```

### Key Features

- ✅ **vLLM Integration**: Fast distillation with tensor parallelism
- ✅ **Multi-Dataset Support**: Processes 10+ math datasets automatically
- ✅ **Structured Output**: Trains models to use `<Problem>`, `<Thinking>`, `<Answer>` tags
- ✅ **LoRA Efficient**: Memory-efficient fine-tuning with LoRA adapters

## Directory Structure

```
SFT/
├── train_sft.py          # Main SFT training script
├── distill_main.py       # Distillation script (Teacher -> Student, uses vLLM)
├── prompts.py            # Prompt templates
└── README.md             # This file
```

## Data Format

### SFT Data Format

SFT training requires conversation-formatted data:

```json
{
  "messages": [
    {"role": "user", "content": "<question>Math problem...</question>"},
    {"role": "assistant", "content": "<Problem>...</Problem><Thinking>Reasoning process...</Thinking><Answer>Answer</Answer>"}
  ]
}
```

## Training Execution

### Using Pre-built HuggingFace Dataset (Recommended)

You can skip the distillation step entirely and use a pre-built dataset directly from HuggingFace:

```bash
python train_sft.py \
    --base_model /path/to/base_model \
    --hf_dataset Yana/ft-llm-2026-reasoning-sft \
    --output_dir /path/to/output \
    --num_gpus 4
```

Dataset: [Yana/ft-llm-2026-reasoning-sft](https://huggingface.co/datasets/Yana/ft-llm-2026-reasoning-sft) (597K samples, `messages` format)

### Using Local JSONL File

```bash
python train_sft.py \
    --base_model /path/to/base_model \
    --data_file /path/to/sft_data.jsonl \
    --output_dir /path/to/output \
    --num_gpus 4 \
    --learning_rate 2e-4 \
    --global_batch_size 64 \
    --micro_batch_size 2 \
    --num_epochs 1
```

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--base_model` | Base model path (required) | - |
| `--hf_dataset` | HuggingFace dataset name (takes priority over `--data_file`) | None |
| `--data_file` | SFT data file (JSONL format) | `./output/train_sft.jsonl` |
| `--output_dir` | Output directory | `{REPO_ROOT}/phase2/outputs/Phase2/SFT` |
| `--num_gpus` | Number of GPUs to use | 4 |
| `--learning_rate` | Learning rate | 2e-4 |
| `--global_batch_size` | Global batch size | 64 |
| `--micro_batch_size` | Micro batch size | 2 |
| `--num_epochs` | Number of epochs | 1 |
| `--lora_r` | LoRA rank | 32 |
| `--lora_alpha` | LoRA alpha | 64 |
| `--max_seq_length` | Maximum sequence length | 4096 |
| `--eval_file` | Optional evaluation data file | None |
| `--max_steps` | Max training steps (for testing) | -1 |
| `--report_to` | Logging destination (`none`, `wandb`, `tensorboard`) | `none` |

## Data Distillation

### Distillation from Teacher Model

To generate data from a large teacher model:

```bash
python distill_main.py \
    --model path/to/teacher_model \
    --output_file path/to/distilled_data.jsonl \
    --tensor_parallel_size 8 \
    --max_new_tokens 512
```

**Key Options**:
- `--model`: Path to teacher model (required)
- `--output_file`: Output JSONL file path (required)
- `--dataset_base`: Base directory for input datasets (default: SFT/dataset)
- `--excluded_datasets`: Datasets to exclude (default: none, all datasets included)
- `--tensor_parallel_size`: Number of GPUs for parallel inference (default: 1)
- `--max_new_tokens`: Maximum tokens per generation (default: 512)
- `--max_model_len`: Maximum model context length (default: 4096)
- `--enforce_eager`: Disable CUDA graph capture for debugging
- `--limit_per_dataset`: Limit samples per dataset (useful for testing)

### Available Datasets

The distillation script processes all math datasets in `SFT/dataset/` by default:

Available datasets include:
- `gsm8k/`: Grade School Math 8K
- `math/`: MATH competition problems
- `hendrycks/`: MATH dataset variant
- `svamp/`: Simple Variations of Math Problems
- `aqua/`: Algebra Question Answering
- `math_instruct/`: Math instruction dataset
- `mgsm_ja/`: Multilingual GSM8K (Japanese)
- `openr1_math/`: OpenR1 Math dataset
- `orca_math/`: Orca Math dataset
- `numina_math/`: Numina Math dataset
- `open_math_reasoning/`: Open Math Reasoning dataset

**Note:** All datasets are included by default. Use `--excluded_datasets` to exclude specific datasets if needed.

## Training Workflow

1. **Prepare Base Model**
   - Use a pretrained model or Phase 2 checkpoint

2. **Prepare Data**
   - Prepare SFT-formatted data (`messages` format)
   - Optionally, generate distilled data from teacher model

3. **Run Training**
   - Execute `train_sft.py`
   - Adjust parameters according to your environment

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
   - Reduce `--micro_batch_size`
   - Reduce `--max_seq_length`
   - Reduce `--lora_r`

2. **Training Not Progressing**
   - Adjust `--learning_rate`
   - Check data quality

3. **Data Format Errors**
   - Verify that data file contains `messages` field
   - Check that JSONL format is correct

---

## 📚 References

### Research Papers

1. **LoRA: Low-Rank Adaptation**
   - Paper: https://arxiv.org/abs/2106.09685
   - Hu et al. (2021)

2. **Qwen Technical Report**
   - Paper: https://arxiv.org/abs/2309.16609
   - Model: https://huggingface.co/Qwen

3. **GSM8K Benchmark**
   - Paper: https://arxiv.org/abs/2110.14168
   - Dataset: https://github.com/openai/grade-school-math

### Datasets

| Dataset | Size | Source | License |
|---------|------|--------|---------|
| GSM8K | 7.5K | OpenAI | MIT |
| MATH | 12.5K | Hendrycks et al. | MIT |
| SVAMP | 1K | Patel et al. | MIT |
| AQUA | 100K | Ling et al. | Apache 2.0 |
| Math Instruct | 262K | Community | Various |

### Tools

- [vLLM](https://github.com/vllm-project/vllm) - Fast inference engine
- [TRL](https://github.com/huggingface/trl) - Training library
- [PEFT](https://github.com/huggingface/peft) - Parameter-efficient fine-tuning
