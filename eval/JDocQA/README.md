# JDocQA: Document Question Answering

> [Japanese README / 日本語版 README はこちら](./README_ja.md)

Document image question answering evaluation for Japanese documents.

## Overview

JDocQA evaluation measures model performance on Japanese document question answering tasks. This is a **multiple-choice (A/B/C/D)** task that requires a Vision-Language Model (VLM) to read a PDF page image and select the correct answer from four choices.

The evaluation uses next-token log-probability scoring over the candidates A/B/C/D rather than free-form generation, for more reliable choice extraction.

**Metric:** Accuracy only (fraction of correctly selected choices). This is MCQ-based, not free-text QA, so F1/EM metrics do not apply.

## Directory Structure

```
JDocQA/
├── eval_jdocqa.py          # Main evaluation script
├── run_eval_jdocqa.sh      # Execution wrapper script
├── dataset/                 # Dataset files
│   ├── annotation_files/   # JSONL annotation files (e.g., jdocqa_test_all.json)
│   └── pdf_files/          # PDF documents
├── script/                  # PBS job scripts
│   ├── common/             # Common setup scripts
│   └── run_test.sh         # Main PBS job script
└── README.md               # This file
```

## Usage

### Basic Execution

```bash
python eval/JDocQA/eval_jdocqa.py \
    --model_path /path/to/vlm_checkpoint \
    --output_dir outputs/JDocQA
```

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--model_path` | Path to VLM checkpoint (required) | - |
| `--llm_name_or_path` | Base LLM path (optional, for adapter-only checkpoints) | None |
| `--vision_tower_name` | Vision encoder model name | `google/siglip2-so400m-patch14-384` |
| `--task` | Task name | `jdocqa` |
| `--split` | Dataset split (`train` / `test`) | `test` |
| `--output_dir` | Output directory for results | `outputs/JDocQA` |
| `--n_shots` | Number of few-shot examples | 0 |
| `--use_cot` | Enable Chain-of-Thought | off |
| `--use_chat_template` | Enable chat template | off |
| `--dpi` | PDF rendering DPI | 150 |
| `--max_new_tokens` | Maximum tokens to generate | 256 |
| `--max_samples` | Limit evaluation samples (testing) | None |

### Using Execution Script

```bash
bash eval/JDocQA/run_eval_jdocqa.sh --llm-path /path/to/model
```

## How It Works

1. Loads JSONL annotation file from `dataset/annotation_files/`.
2. For each question, renders the specified PDF page(s) to an image (using PyMuPDF or pdf2image).
3. If multiple pages are referenced, they are stacked vertically into a single image.
4. Builds a Japanese MCQ prompt asking the model to select A/B/C/D.
5. Scores each candidate (A, B, C, D) by next-token log-probability and selects the highest.
6. Compares the predicted choice against the gold label.

## Output Format

Results are saved as `results_<timestamp>.json`:

```json
{
  "config": {
    "model_path": "/path/to/model",
    "task": "jdocqa",
    "split": "test",
    ...
  },
  "metrics": {
    "accuracy": 0.68,
    "correct": 680,
    "total": 1000
  },
  "results": [
    {
      "index": 1,
      "pdf_name": "document.pdf",
      "question_page_number": 5,
      "question_page_numbers": [5],
      "multiple_select_question": "...",
      "gold": "A",
      "pred": "A",
      "raw_response": "A",
      "correct": true,
      "error": null
    }
  ]
}
```

## Prerequisites

- A VLM checkpoint compatible with `phase1.models.vlm.JapaneseVLM`
- PDF renderer: PyMuPDF (`pip install PyMuPDF`) or pdf2image (`pip install pdf2image`)
- PDF files in `dataset/pdf_files/`
- Annotation JSONL in `dataset/annotation_files/`

## Troubleshooting

### Common Issues

1. **Model Path Not Found**
   - Verify that `--model_path` points to a valid VLM checkpoint directory

2. **PDF Rendering Errors**
   - Install PyMuPDF: `pip install PyMuPDF`
   - Or install pdf2image: `pip install pdf2image` (requires poppler)

3. **`<image>` Token Not Found**
   - The tokenizer must include the `<image>` special token. The script adds it automatically, but if issues persist, check that the checkpoint's tokenizer is compatible.

4. **Dataset Not Found**
   - Ensure annotation files exist at `dataset/annotation_files/jdocqa_test_all.json`
   - Ensure PDF files are placed in `dataset/pdf_files/`
