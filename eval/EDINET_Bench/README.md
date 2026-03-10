# EDINET Bench: Financial Forecasting and Fraud Detection

> [Japanese README / 日本語版 README はこちら](./README_ja.md)

Generation-based evaluation for EDINET-Bench financial tasks.

## Overview

EDINET Bench is a generation-based evaluation tool for financial forecasting and fraud detection tasks using EDINET (Financial Services Agency's corporate disclosure system) data. It builds prompts from JSON datasets and extracts normalized predictions from model outputs.

**Metric:** Accuracy only (correct/total). The script does not compute F1, precision, recall, or confusion matrices.

## Supported Tasks

- **fraud_detection**: Fraud detection (binary classification: 0/1)
- **earnings_forecast**: Earnings forecast (binary classification: 0/1)
- **industry_prediction**: Industry classification (16-class, closed-set label matching)

## Directory Structure

```
EDINET_Bench/
├── eval_edinet.py          # Main evaluation script
├── run_eval_edinet.sh      # Execution wrapper script
├── dataset/                 # Dataset files (<task>.json)
├── script/                  # PBS job scripts
│   ├── common/             # Common setup scripts
│   └── run_test.sh         # Main PBS job script
└── README.md               # This file
```

## Usage

### Basic Execution

```bash
python eval/EDINET_Bench/eval_edinet.py \
    --model_path /path/to/model \
    --task fraud_detection \
    --output_dir ./outputs/edinet
```

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--model_path` | Path to the model to evaluate (required) | - |
| `--task` | Task name (`fraud_detection`, `earnings_forecast`, `industry_prediction`) | `fraud_detection` |
| `--output_dir` | Output directory for results | `../outputs/benchmark/EDINET_Bench` |
| `--split` | Dataset split | `test` |
| `--n_shots` | Number of few-shot examples | 0 |
| `--use_cot` | Enable Chain-of-Thought prompting | off |
| `--use_chat_template` | Use chat template for prompting | off |
| `--max_samples` | Maximum number of samples to evaluate (for testing) | None |

### Using Execution Script

```bash
cd {REPO_ROOT}/eval

bash EDINET_Bench/run_eval_edinet.sh \
    --llm-path {MODEL_PATH}/your_model_path \
    --tasks fraud_detection  # To run only a specific task
```

## Output Format

Results are saved as `edinet_<task>_<timestamp>.json`:

```json
{
  "config": {
    "model_path": "/path/to/model",
    "task": "fraud_detection",
    "split": "test",
    "output_dir": "./outputs/edinet",
    ...
  },
  "metrics": {
    "accuracy": 0.82,
    "correct": 820,
    "total": 1000
  },
  "results": [
    {
      "prediction": "1",
      "label": "1",
      "response": "Model output...",
      "correct": true
    }
  ]
}
```

## Task Details

### Fraud Detection

Binary classification task to detect fraudulent financial statements.
- Prompt is in Japanese, asks the model to output `1` (fraud) or `0` (no fraud).
- Prediction extraction: finds the last standalone `0` or `1` in the response.

### Earnings Forecast

Binary classification task to predict whether net income will increase.
- Prompt is in English, asks the model to return a JSON object with `prediction`, `prob`, and `reasoning`.
- Prediction extraction: parses JSON from the response, falls back to regex for `0`/`1`.

### Industry Prediction

16-class classification task to predict the industry sector of a company.
- Prompt is in Japanese with a candidate label list appended.
- Prediction extraction: matches the response against the closed set of known industry labels.

## Prompt Customization

- **Few-shot examples** (`--n_shots`): Examples are drawn from the same split, excluding the current sample.
- **Chain-of-Thought** (`--use_cot`): Adds reasoning instructions to the prompt. For fraud_detection and industry_prediction, the model is asked to explain briefly before giving the final answer. For earnings_forecast, the template already requests reasoning.
- **Chat template** (`--use_chat_template`): Wraps the prompt in a system+user chat format using the tokenizer's `apply_chat_template`.

## Input Truncation

Long financial report texts are truncated to fit within the model's context window:
- Token-budget truncation: estimates available tokens after the prompt template and truncates the report text, keeping head and tail with a `...(abbreviated)...` marker.
- Character-based fallback: truncates to 8,000 characters (4,000 head + 4,000 tail).

## Troubleshooting

### Common Issues

1. **Model Path Not Found**
   - Verify that `--model_path` points to a valid model directory

2. **Task Not Recognized**
   - Ensure task name is one of: `fraud_detection`, `earnings_forecast`, `industry_prediction`

3. **Dataset Not Found**
   - Ensure dataset files exist at `dataset/<task>.json` (e.g., `dataset/fraud_detection.json`)
   - Each JSON file should contain a `test` key with a list of samples

4. **Low Accuracy on Industry Prediction**
   - The script builds label candidates from the full dataset and appends them to the prompt
   - Check that the model output contains one of the expected industry labels

5. **Output Format Issues**
   - For earnings_forecast, the model must output valid JSON; the script attempts multiple extraction strategies
   - For fraud_detection, ensure the model outputs a standalone `0` or `1`

## References

- EDINET: https://disclosure2.edinet-fsa.go.jp/
- Financial Services Agency: https://www.fsa.go.jp/
- EDINET-Bench: https://github.com/SakanaAI/EDINET-Bench
