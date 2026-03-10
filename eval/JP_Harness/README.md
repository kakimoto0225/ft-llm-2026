# JP Harness: Financial Domain Evaluation

> [Japanese README / 日本語版 README はこちら](./README_ja.md)

Multiple-choice question evaluation for Japanese financial domain tasks.

## Overview

JP Harness is an evaluation script for multiple-choice questions in the Japanese financial domain. It reads local datasets (JSON/XLSX) directly, runs `generate()` for each sample, extracts choice IDs from generated text, computes accuracy, and saves JSON with `generated` / `predicted` per sample.

This script intentionally does **not** use lm-eval-harness task YAMLs.

## Supported Tasks

The following five tasks are supported:

- **chabsa**: Financial sentiment analysis (binary: positive/negative)
- **cma_basics**: Securities analyst basics
- **cpa_audit**: Certified public accountant audit
- **fp2**: Financial planner level 2
- **security_sales_1**: Securities sales representative type 1

## Directory Structure

```
JP_Harness/
├── eval_harness.py          # Main evaluation script
├── run_eval_jp_harness.sh   # Execution wrapper script
├── jlm_fin_eval/            # Datasets and task definitions
│   ├── datasets/            # Dataset files for each task
│   └── tasks/               # Task definitions
├── script/                  # PBS job scripts
│   ├── common/              # Common setup scripts
│   │   └── setup.sh         # Environment setup
│   ├── run_test.sh          # Main PBS job script
│   └── logs/                # PBS stdout/stderr logs (created by PBS)
└── README.md                # This file
```

## Usage

### Basic Execution

```bash
python eval/JP_Harness/eval_harness.py \
    --model_path /path/to/model \
    --task chabsa \
    --output_dir ./outputs/jp_harness
```

### Key Parameters

| Parameter | Description | Required | Default |
|-----------|-------------|----------|---------|
| `--model_path` | Path to the model to evaluate | Yes | - |
| `--task` | Task name (`chabsa`, `cma_basics`, `cpa_audit`, `fp2`, `security_sales_1`) | Yes | - |
| `--output_dir` | Output directory for results | Yes | - |
| `--max_samples` | Maximum number of samples to evaluate (for testing) | No | None |
| `--max_new_tokens` | Maximum tokens to generate per sample | No | 32 |
| `--dtype` | Model data type (`bfloat16`, `float16`, `float32`) | No | `bfloat16` |
| `--use_chat_template` | Use chat template for prompting | No | off |
| `--do_sample` | Enable sampling (otherwise greedy) | No | off |
| `--temperature` | Sampling temperature (used only with `--do_sample`) | No | 0.0 |
| `--top_p` | Nucleus sampling parameter | No | 1.0 |
| `--device` | Device to use (`cuda`, `cpu`) | No | `cuda` if available |

### Using Execution Script (Recommended on ABCI / PBS)

```bash
cd {REPO_ROOT}/eval

bash JP_Harness/run_eval_jp_harness.sh \
    --llm-path {MODEL_PATH}/your_model_path \
    --task chabsa
```

The wrapper passes environment variables to PBS and runs `JP_Harness/script/run_test.sh`.

### Direct PBS Submission (Advanced)

The PBS job script supports these variables via `qsub -v`:

- `LLM_PATH`: model path (required)
- `TASK`: task name (required)
- `OUTPUT_DIR`: output directory (default: `outputs/JP_harness/<task>`)
- `MAX_SAMPLES`: evaluate only first N samples (for testing)

Example:
```bash
cd {REPO_ROOT}/eval

qsub -v LLM_PATH=/path/to/model,TASK=chabsa,MAX_SAMPLES=50 JP_Harness/script/run_test.sh
```

## Output Format

Evaluation results are saved as `jp_harness_<task>_<model_name>_<timestamp>.json`:

```json
{
  "config": {
    "model_path": "/path/to/model",
    "task": "chabsa",
    "output_dir": "./outputs/jp_harness",
    "dtype": "bfloat16",
    ...
  },
  "metrics": {
    "accuracy": 0.85,
    "correct": 85,
    "total": 100
  },
  "results": [
    {
      "id": 0,
      "question": "...",
      "choices": [{"id": 0, "text": "positive"}, {"id": 1, "text": "negative"}],
      "label": 0,
      "generated": "Model generated text...",
      "predicted": 0,
      "correct": true,
      "error": null
    }
  ]
}
```

For the **chabsa** task, metrics additionally include:
- `macro_f1`: Binary macro F1 score (positive vs negative)
- `macro_f1_adjusted`: `macro_f1 * 1.5`

PBS Logs:
- `JP_Harness/script/logs/jp_harness_eval-<JOBID>.out`
- `JP_Harness/script/logs/jp_harness_eval-<JOBID>.err`

## Datasets

Each task's dataset is included in the `jlm_fin_eval/datasets/` directory:

- `cma_basics/data.json`
- `fp2/data.json`
- `security_sales_1/data.json`
- `cpa/CPA_AUDIT.xlsx` (for cpa_audit)
- `chabsa/chABSA-dataset/*.json` (Kaggle download required)

## Troubleshooting

### Common Issues

1. **Dataset Not Found**
   - Check that `jlm_fin_eval/datasets/<task>/data.json` exists
   - For `cpa_audit`, check for `jlm_fin_eval/datasets/cpa/CPA_AUDIT.xlsx`
   - For `chabsa`, download and extract the chABSA dataset from Kaggle into `jlm_fin_eval/datasets/chabsa/chABSA-dataset/`

2. **Model Not Extracting Choices Correctly**
   - Check generated text and adjust prompt template
   - The script parses numeric choice IDs from the model output
   - For chabsa, it also recognizes the words "positive" and "negative"

3. **Out of Memory**
   - Use `--max_samples` to test with a subset
   - Use `--dtype float16` to reduce memory

4. **PBS Job Fails Immediately**
   - Ensure you're running from the repo root using the wrapper script
   - Check that `LLM_PATH` and `TASK` are correctly set
