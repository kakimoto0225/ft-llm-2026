# QA Pair Generation (De-Dr)

> [Japanese README / 日本語版 README はこちら](./README_ja.md)

## Overview

Two-stage QA generation pipeline using Qwen3-VL. For each PDF page, generates De (extractive QA) pairs followed by Dr (self-explain/reasoning QA) pairs. Outputs per-page JSON files with paired De-Dr Q&A.

- **De (Stage 1)**: Extractive QA -- questions about visible content (text, figures, tables, numbers)
- **Dr (Stage 2)**: Reasoning QA -- "why/where/how was this answer obtained?" for each De pair

## Scripts

| Script | Purpose |
|--------|---------|
| `run_qa_dir.py` | Distributed batch QA generation (8 GPU via torchrun) |
| `run_qa_single.py` | Single-PDF QA generation for local testing |

## Usage

```bash
# Distributed (8 GPUs)
torchrun --nproc_per_node=8 run_qa_dir.py \
    --input_dir /path/to/pdfs \
    --output_dir /path/to/output

# Single PDF (local, low VRAM)
python run_qa_single.py \
    --input_pdf doc.pdf \
    --output_dir ./output \
    --load_in_4bit
```

## Key Arguments (run_qa_dir.py)

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--input_dir` | str[] | - | Input directories containing PDFs |
| `--manifest_file` | str | None | JSON manifest (alternative to --input_dir) |
| `--output_dir` | str | required | Output directory for JSON files |
| `--model_name` | str | `Qwen/Qwen3-VL-32B-Instruct` | Model name |
| `--dpi` | int | `150` | DPI for PDF rendering |
| `--max_retries` | int | `3` | Maximum retry attempts for failed pages |
| `--max_new_tokens` | int | `8192` | Maximum tokens to generate |
| `--checkpoint_interval` | int | `10` | Save checkpoint every N pages |
| `--torch_dtype` | str | `auto` | Torch dtype: auto, float16, bfloat16, float32 |
| `--attn_implementation` | str | `eager` | Attention implementation: eager, flash_attention_2, sdpa |
| `--no_resume` | flag | - | Disable checkpoint resume |
| `--max_pages` | int | None | Debug: process only first N pages per PDF |
| `--max_total_pages` | int | None | Limit total pages across all PDFs |

## Key Arguments (run_qa_single.py)

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--input_pdf` | str | required | Path to input PDF file |
| `--output_dir` | str | required | Path to output directory |
| `--model_name` | str | `Qwen/Qwen3-VL-4B-Instruct` | Model name |
| `--dpi` | int | `150` | DPI for PDF rendering |
| `--max_retries` | int | `3` | Maximum retry attempts |
| `--max_new_tokens` | int | `4096` | Maximum tokens to generate |
| `--torch_dtype` | str | `bfloat16` | Torch dtype: auto, float16, bfloat16, float32 |
| `--attn_implementation` | str | `eager` | Attention implementation: eager, flash_attention_2, sdpa |
| `--load_in_4bit` | flag | - | 4-bit quantization |
| `--load_in_8bit` | flag | - | 8-bit quantization |
| `--max_pages` | int | None | Debug: process only first N pages |

## Prompt Language

- `run_qa_dir.py` uses **English** prompts for De/Dr generation.
- `run_qa_single.py` uses **Japanese** prompts for De/Dr generation.

Both scripts produce the same JSON output format regardless of prompt language.

## Output

```
output_dir/{pdf_stem}/
  page_0001.json    # {"source_pdf", "page_num", "total_pages", "qa_pairs": [{"de": {...}, "dr": {...}}], "metadata"}
  page_0002.json
  ...
  summary.json      # Per-PDF statistics (success/fail counts, De/Dr pair counts)
```
