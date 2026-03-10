# Evaluation Scripts

> [Japanese README / 日本語版 README はこちら](./README_ja.md)

Comprehensive evaluation suite for fine-tuned Japanese financial domain language models.

## Overview

This directory contains evaluation scripts for assessing model performance across multiple benchmarks. Each benchmark is organized in its own subdirectory with independent evaluation methods and standardized output formats.

### Supported Benchmarks

| Benchmark | Type | Language | Domain | Metrics | Dataset Size |
|-----------|------|----------|--------|---------|--------------|
| **GSM8K** | Math Reasoning | English | General | Exact Match Accuracy | 1,319 test |
| **JDocQA** | Document QA (MCQ) | Japanese | Financial | Accuracy | ~1,000 |
| **JP Harness** | Multiple Choice | Japanese | Financial | Accuracy (+ macro F1 for chabsa) | Varies by task |
| **EDINET Bench** | Classification | Japanese | Financial | Accuracy | ~2,000+ |

### Evaluation Workflow

```mermaid
graph LR
    A[Fine-tuned Model] --> B{Choose Benchmark}
    B --> C[GSM8K]
    B --> D[JDocQA]
    B --> E[JP Harness]
    B --> F[EDINET Bench]
    C --> G[Results JSON]
    D --> G
    E --> G
    F --> G
    G --> H[Analysis & Comparison]
```

## Directory Structure

```
eval/
├── README.md               # This file
├── download_eval_datasets.sh # Dataset download script
├── gsm8k/                  # Math reasoning evaluation
│   ├── README.md
│   ├── eval_gsm8k.py
│   └── run_eval_gsm8k.sh
├── JDocQA/                 # Document QA evaluation (VLM, MCQ)
│   ├── README.md
│   ├── eval_jdocqa.py
│   ├── run_eval_jdocqa.sh
│   └── script/
├── JP_Harness/             # Financial domain MCQ evaluation
│   ├── README.md
│   ├── eval_harness.py
│   ├── run_eval_jp_harness.sh
│   └── jlm_fin_eval/       # Dataset files
├── EDINET_Bench/           # Financial classification
│   ├── README.md
│   ├── eval_edinet.py
│   └── run_eval_edinet.sh
└── .gitignore
```

## Prerequisites

**System Requirements:**
- Python 3.10+
- CUDA 11.8+ (for GPU acceleration)
- 32GB+ RAM recommended
- 40GB+ GPU VRAM for large models (e.g., 8B+ parameters)

**Python Dependencies:**
```bash
pip install torch>=2.0.0
pip install transformers>=4.48.0
pip install accelerate>=0.34.0
pip install datasets>=2.20.0
pip install pandas>=2.0.0 openpyxl>=3.1.2  # For JP Harness (cpa_audit task)
pip install tqdm>=4.65.0
pip install PyMuPDF  # Or: pip install pdf2image
```

**Optional (for faster inference):**
```bash
pip install flash-attn>=2.0.0
```

**For private HuggingFace models**, set `HF_TOKEN` in the `.env` file. See `.env.sample` in the repository root for the required format.

## Dataset Download

```bash
bash eval/download_eval_datasets.sh
```

## Quick Start

### 1. GSM8K: Math Reasoning

**Description:** Grade school math word problems requiring multi-step reasoning.

**Source:** [openai/grade-school-math](https://github.com/openai/grade-school-math)

```bash
# Using a local model
python eval/gsm8k/eval_gsm8k.py \
    --model_path /path/to/local/model \
    --output_dir ./eval_results/gsm8k \
    --n_shots 8

# Using a HuggingFace model
python eval/gsm8k/eval_gsm8k.py \
    --model_path Yana/compass-vlm-modelB \
    --output_dir ./eval_results/gsm8k \
    --n_shots 8

# Using a private HuggingFace model (requires HF_TOKEN in .env)
python eval/gsm8k/eval_gsm8k.py \
    --model_path Yana/compass-vlm-private \
    --output_dir ./eval_results/gsm8k \
    --n_shots 8
```

**Key Parameters:**
| Parameter | Description | Default |
|-----------|-------------|---------|
| `--model_path` | Path to model or HuggingFace model ID (required) | - |
| `--output_dir` | Output directory for results | `./eval_results/gsm8k` |
| `--n_shots` | Few-shot examples (0-8) | 8 |
| `--use_cot` / `--no_cot` | Chain-of-Thought prompting | enabled |
| `--use_chat_template` / `--no_chat_template` | Use chat template | enabled |
| `--torch_dtype` | Model dtype (`auto`, `bf16`, `fp16`, `fp32`) | `auto` |
| `--max_samples` | Limit evaluation samples (testing) | None |

**Output Format:**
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
  "results": [...]
}
```

**Reference:** Cobbe et al. (2021) - [Training Verifiers to Solve Math Word Problems](https://arxiv.org/abs/2110.14168)

**Detailed documentation:** [gsm8k/README.md](gsm8k/README.md)

---

### 2. JDocQA: Japanese Document QA

**Description:** Japanese document question answering evaluation using a Vision-Language Model. This is a **multiple-choice (A/B/C/D)** task where the model reads a PDF page image and selects the correct answer.

**Source:** [mizuumi/JDocQA](https://github.com/mizuumi/JDocQA)

```bash
python eval/JDocQA/eval_jdocqa.py \
    --model_path /path/to/vlm_checkpoint \
    --output_dir ./eval_results/jdocqa
```

**Key Parameters:**
| Parameter | Description | Default |
|-----------|-------------|---------|
| `--model_path` | Path to VLM checkpoint (required) | - |
| `--llm_name_or_path` | Base LLM path for adapter-only checkpoints | None |
| `--vision_tower_name` | Vision encoder name | `google/siglip2-so400m-patch14-384` |
| `--split` | Dataset split (`train` / `test`) | `test` |
| `--output_dir` | Output directory for results | `outputs/JDocQA` |
| `--max_samples` | Limit evaluation samples (testing) | None |

**Prerequisites:**
- PDF renderer: PyMuPDF or pdf2image
- PDF files in `dataset/pdf_files/`
- Annotation JSONL in `dataset/annotation_files/`

**Detailed documentation:** [JDocQA/README.md](JDocQA/README.md)

---

### 3. JP Harness: Financial Domain MCQ

**Description:** Japanese financial domain multiple-choice question evaluation across 5 tasks.

**Source:** [pfnet-research/japanese-lm-fin-harness](https://github.com/pfnet-research/japanese-lm-fin-harness)

**Tasks:**
| Task | Description | Questions |
|------|-------------|-----------|
| `chabsa` | Financial sentiment analysis | ~800 |
| `cma_basics` | Securities analyst basics | ~500 |
| `cpa_audit` | CPA audit knowledge | ~600 |
| `fp2` | Financial planner level 2 | ~400 |
| `security_sales_1` | Securities sales rep type 1 | ~300 |

```bash
# Using a local model
python eval/JP_Harness/eval_harness.py \
    --model_path /path/to/local/model \
    --task chabsa \
    --output_dir ./eval_results/jp_harness

# Using a HuggingFace model
python eval/JP_Harness/eval_harness.py \
    --model_path Yana/compass-vlm-modelB \
    --task chabsa \
    --output_dir ./eval_results/jp_harness

# Run all tasks
for task in chabsa cma_basics cpa_audit fp2 security_sales_1; do
    python eval/JP_Harness/eval_harness.py \
        --model_path /path/to/model \
        --task $task \
        --output_dir ./eval_results/jp_harness/${task}
done
```

**Key Parameters:**
| Parameter | Description | Required |
|-----------|-------------|----------|
| `--model_path` | Path to model or HuggingFace model ID | Yes |
| `--task` | Task name (see table above) | Yes |
| `--output_dir` | Output directory for results | Yes |
| `--max_samples` | Limit samples (testing) | No |
| `--dtype` | Model dtype (`bfloat16`, `float16`, `float32`) | No (default: `bfloat16`) |
| `--use_chat_template` | Use chat template | No |

Note: For the `chabsa` task, metrics also include `macro_f1` and `macro_f1_adjusted`.

**Detailed documentation:** [JP_Harness/README.md](JP_Harness/README.md)

---

### 4. EDINET Bench: Financial Classification

**Description:** EDINET-based financial classification evaluation across 3 tasks.

**Source:** [SakanaAI/EDINET-Bench](https://github.com/SakanaAI/EDINET-Bench) (based on [EDINET (FSA Japan)](https://disclosure.edinet-fsa.go.jp/))

**Tasks:**
| Task | Type | Classes | Samples |
|------|------|---------|---------|
| `fraud_detection` | Binary | 2 | ~1,000 |
| `earnings_forecast` | Binary | 2 | ~1,500 |
| `industry_prediction` | Multi-class | 16 | ~800 |

```bash
# Using a local model
python eval/EDINET_Bench/eval_edinet.py \
    --model_path /path/to/local/model \
    --task fraud_detection \
    --output_dir ./eval_results/edinet

# Using a HuggingFace model
python eval/EDINET_Bench/eval_edinet.py \
    --model_path Yana/compass-vlm-modelB \
    --task fraud_detection \
    --output_dir ./eval_results/edinet

# Run all tasks
for task in fraud_detection earnings_forecast industry_prediction; do
    python eval/EDINET_Bench/eval_edinet.py \
        --model_path /path/to/model \
        --task $task \
        --output_dir ./eval_results/edinet
done
```

**Key Parameters:**
| Parameter | Description | Default |
|-----------|-------------|---------|
| `--model_path` | Path to model or HuggingFace model ID (required) | - |
| `--task` | Task name (see table above) | `fraud_detection` |
| `--output_dir` | Output directory | `../outputs/benchmark/EDINET_Bench` |
| `--split` | Dataset split | `test` |
| `--n_shots` | Few-shot examples | 0 |
| `--use_cot` | Chain-of-Thought prompting | off |
| `--use_chat_template` | Use chat template | off |
| `--max_samples` | Limit samples (testing) | None |

**Metrics:** Accuracy only (correct/total).

**Detailed documentation:** [EDINET_Bench/README.md](EDINET_Bench/README.md)

---

## Usage Examples

### Example 1: Full GSM8K Evaluation

```bash
python eval/gsm8k/eval_gsm8k.py \
    --model_path /path/to/fine-tuned-model \
    --output_dir ./eval_results/gsm8k \
    --n_shots 8 \
    --torch_dtype bf16
```

### Example 2: All JP Harness Tasks

```bash
for task in chabsa cma_basics cpa_audit fp2 security_sales_1; do
    python eval/JP_Harness/eval_harness.py \
        --model_path /path/to/model \
        --task $task \
        --output_dir ./eval_results/jp_harness/${task}
done
```

### Example 3: EDINET All Tasks

```bash
for task in fraud_detection earnings_forecast industry_prediction; do
    python eval/EDINET_Bench/eval_edinet.py \
        --model_path /path/to/model \
        --task $task \
        --output_dir ./eval_results/edinet
done
```

### Example 4: Quick Smoke Test

```bash
# Test with 5 samples across all benchmarks
python eval/gsm8k/eval_gsm8k.py --model_path /path/to/model --max_samples 5
python eval/JP_Harness/eval_harness.py --model_path /path/to/model --task chabsa --output_dir ./eval_results/smoke --max_samples 5
python eval/EDINET_Bench/eval_edinet.py --model_path /path/to/model --task fraud_detection --max_samples 5
```

---

## Reading Results

### Result Schema

**Common Fields:**
```json
{
  "config": { ... },
  "metrics": {
    "accuracy": 0.75,
    "correct": 750,
    "total": 1000
  },
  "results": [...]
}
```

### Analyzing Results

```python
import json

# Load results
with open("eval_results/gsm8k/gsm8k_predictions_20260204_120000.json") as f:
    results = json.load(f)

# Print summary
print(f"Accuracy: {results['metrics']['accuracy']:.2%}")
print(f"Total: {results['metrics']['total']}")
print(f"Correct: {results['metrics']['correct']}")
```

---

## Troubleshooting

### Common Issues

#### 1. Out of Memory (OOM)

```bash
# Use --max_samples to test with a small subset first
--max_samples 5

# For GSM8K, use a lighter dtype
--torch_dtype fp16

# For JP Harness, use float16
--dtype float16
```

#### 2. Slow Inference

```bash
# Use Flash Attention
pip install flash-attn
python eval/gsm8k/eval_gsm8k.py --model_path /path/to/model --use_flash_attention
```

#### 3. Model Loading Errors

```bash
# Verify model path
ls /path/to/model/

# Try loading model manually
python -c "from transformers import AutoModel; AutoModel.from_pretrained('/path/to/model')"
```

#### 4. Tokenizer Errors

```bash
# For GSM8K, disable chat template
--no_chat_template

# For JP Harness and EDINET, chat template is off by default
```

---

## References

### Research Papers

1. **GSM8K:**
   - Cobbe et al. (2021) - "Training Verifiers to Solve Math Word Problems"
   - arXiv: https://arxiv.org/abs/2110.14168

### Datasets

| Dataset | Source | License | Citation |
|---------|--------|---------|----------|
| GSM8K | [GitHub](https://github.com/openai/grade-school-math) | MIT | Cobbe et al. 2021 |
| EDINET-Bench | [GitHub](https://github.com/SakanaAI/EDINET-Bench) | - | SakanaAI |
| JP Harness | [GitHub](https://github.com/pfnet-research/japanese-lm-fin-harness) | Various | - |

### Tools & Libraries

- [Transformers](https://github.com/huggingface/transformers) - Model training & inference
- [Accelerate](https://github.com/huggingface/accelerate) - Distributed training
- [Datasets](https://github.com/huggingface/datasets) - Dataset management
