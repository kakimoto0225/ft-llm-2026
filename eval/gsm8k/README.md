# GSM8K: Math Reasoning Evaluation

> [Japanese README / 日本語版 README はこちら](./README_ja.md)

Generate-based evaluation for GSM8K (Grade School Math 8K).

## Overview

This directory provides a **generate-based** evaluation for GSM8K. The goal is to measure whether a model produces the **correct final numeric answer** for each math word problem.

GSM8K is a benchmark of grade-school math word problems that require multi-step reasoning.

- Dataset (HF): https://huggingface.co/datasets/openai/gsm8k
- Paper: https://arxiv.org/abs/2110.14168

## Directory Structure

```
gsm8k/
├── eval_gsm8k.py          # Main evaluation script
├── run_eval_gsm8k.sh      # Execution wrapper script
├── script/                 # PBS job scripts
│   ├── common/            # Common setup scripts
│   └── run_test.sh        # Main PBS job script
└── README.md              # This file
```

## Metric and Evaluation Rule

This evaluation reports **exact-match accuracy** on the extracted final answer:

$$\text{accuracy} = \frac{\text{correct}}{\text{total}}$$

Where:
- `correct`: number of samples where the extracted final numeric answer matches the reference answer
- `total`: number of evaluated samples

**Important**: This is **not** a reasoning-quality metric. The generated chain-of-thought is not scored; only the final extracted answer is.

### Answer Extraction

The evaluator tries the following patterns (in this order):

1. `#### <number>` (original GSM8K format)
2. `The answer is <number>`
3. the last number-like token in the output

Numbers are normalized (commas, `$`, integer-vs-float normalization) before comparison.

## Usage

### Quick Start (Recommended on ABCI / PBS)

```bash
cd {REPO_ROOT}/eval

bash gsm8k/run_eval_gsm8k.sh \
  --llm-path {MODEL_PATH}/your_model_path
```

### Direct Python Execution

```bash
python eval/gsm8k/eval_gsm8k.py \
  --model_path /path/to/model \
  --output_dir ./eval_results/gsm8k \
  --n_shots 8
```

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--model_path` | Path to model directory (required; supports full model, merged model, or PEFT adapter) | - |
| `--base_model_path` | Path to base model (required only if model_path is a PEFT adapter without embedded path) | None |
| `--output_dir` | Output directory for results | `./eval_results/gsm8k` |
| `--cache_dir` | Hugging Face cache directory for datasets | None |
| `--n_shots` | Number of few-shot examples (0-8) | 8 |
| `--use_cot` | Use Chain-of-Thought (enabled by default) | true |
| `--no_cot` | Disable Chain-of-Thought | - |
| `--use_chat_template` | Use chat template (enabled by default) | true |
| `--no_chat_template` | Disable chat template | - |
| `--torch_dtype` | Model data type (`auto`, `bf16`, `fp16`, `fp32`) | `auto` |
| `--use_flash_attention` | Use Flash Attention 2 if available | off |
| `--max_new_tokens` | Maximum tokens to generate per sample | 512 |
| `--max_samples` | Evaluate only first N samples (for testing) | None |

## Output Format

Results are saved as two JSON files in the output directory:
- `gsm8k_metrics_<timestamp>.json` -- metrics only
- `gsm8k_predictions_<timestamp>.json` -- metrics + per-sample results

The predictions file format:

```json
{
  "metrics": {
    "accuracy": 0.75,
    "correct": 989,
    "total": 1319,
    "n_shots": 8,
    "use_cot": true,
    "use_chat_template": true
  },
  "results": [
    {
      "id": 0,
      "question": "...",
      "reference": "42",
      "generated": "Model output...",
      "predicted": "42",
      "correct": true
    }
  ]
}
```

## Dataset Split Usage

- `train` split (7,473 samples): used only as a pool for few-shot examples (when `--n_shots > 0`)
- `test` split (1,319 samples): used for evaluation

## PEFT/LoRA Adapter Support

The script automatically detects PEFT adapter checkpoints (directories containing `adapter_config.json`). When detected:

1. The base model path is read from `adapter_config.json`, or you can supply it with `--base_model_path`.
2. The adapter is merged into the base model for faster inference.

```bash
python eval/gsm8k/eval_gsm8k.py \
  --model_path /path/to/lora_adapter \
  --base_model_path /path/to/base_model \
  --output_dir ./eval_results/gsm8k
```

## Troubleshooting

### Common Issues

1. **Dataset Download/Cache Issues**
   - Point cache to a writable directory (`--cache_dir`)
   - Remove stale HF lock files if you own the cache path

2. **CUDA OOM**
   - Run a smaller model
   - Use `--torch_dtype fp16` to reduce memory
   - Reduce memory pressure (fewer concurrent allocations)

3. **Very Low Accuracy Due to Formatting Mismatch**
   - Prompt and answer format must match between fine-tuning and evaluation
   - Check that the model outputs answers in the expected format

4. **Chat Template Errors**
   - If the model does not support chat templates, use `--no_chat_template`

## References

- GSM8K dataset: https://huggingface.co/datasets/openai/gsm8k
- GSM8K paper: https://arxiv.org/abs/2110.14168
