# OCR Text Extraction

> [Japanese README / 日本語版 README はこちら](./README_ja.md)

> CURRENTLY UNUSED in the pipeline. OCR is handled directly during Phase 1 training.

## Overview

Distributed batch OCR pipeline using HuggingFace Transformers + Qwen3-VL. Converts PDF pages to Markdown text via per-page streaming OCR with multi-GPU support.

## Scripts

| Script | Purpose |
|--------|---------|
| `run_ocr_dir.py` | Distributed batch OCR for directories of PDFs (8 GPU via torchrun) |
| `run_ocr_single.py` | Single-PDF OCR for local testing (single GPU, supports 4-bit/8-bit quantization) |

## Usage

```bash
# Distributed (8 GPUs)
torchrun --nproc_per_node=8 run_ocr_dir.py \
    --input_dir /path/to/pdfs \
    --output_dir /path/to/output

# Single GPU
python run_ocr_dir.py \
    --input_dir /path/to/pdfs \
    --output_dir /path/to/output

# Single PDF (local, low VRAM)
python run_ocr_single.py \
    --input_pdf doc.pdf \
    --output_md out.md \
    --load_in_4bit
```

## Key Arguments (run_ocr_dir.py)

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--input_dir` | str[] | - | Input directories containing PDFs |
| `--manifest_file` | str | None | JSON manifest (alternative to --input_dir) |
| `--output_dir` | str | required | Output directory for Markdown files |
| `--model_name` | str | `Qwen/Qwen3-VL-32B-Instruct` | Model name |
| `--dpi` | int | `150` | DPI for PDF rendering |
| `--max_retries` | int | `3` | Maximum retry attempts for failed pages |
| `--max_new_tokens` | int | `8192` | Maximum tokens to generate |
| `--checkpoint_interval` | int | `10` | Save checkpoint every N pages |
| `--torch_dtype` | str | `auto` | Torch dtype: auto, float16, bfloat16, float32 |
| `--attn_implementation` | str | `eager` | Attention implementation: eager, flash_attention_2, sdpa |
| `--no_resume` | flag | - | Disable checkpoint resume |
| `--max_pages` | int | None | Debug: process only first N pages per PDF |
| `--skip_page_headers` | flag | - | Use ---PAGE:X--- delimiter for Phase 1 training |

## Key Arguments (run_ocr_single.py)

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--input_pdf` | str | required | Path to input PDF file |
| `--output_md` | str | required | Path to output Markdown file |
| `--model_name` | str | `Qwen/Qwen3-VL-4B-Instruct` | Model name |
| `--dpi` | int | `150` | DPI for PDF rendering |
| `--max_retries` | int | `3` | Maximum retry attempts |
| `--max_new_tokens` | int | `4096` | Maximum tokens to generate |
| `--torch_dtype` | str | `bfloat16` | Torch dtype: auto, float16, bfloat16, float32 |
| `--attn_implementation` | str | `eager` | Attention implementation: eager, flash_attention_2, sdpa |
| `--load_in_4bit` | flag | - | 4-bit quantization (requires bitsandbytes) |
| `--load_in_8bit` | flag | - | 8-bit quantization (requires bitsandbytes) |
| `--max_pages` | int | None | Debug: process only first N pages |

## Prompt Language

- `run_ocr_dir.py` uses **English** prompts for OCR extraction.
- `run_ocr_single.py` uses **Japanese** prompts for OCR extraction.

Both scripts produce the same output format regardless of prompt language.

## Output

Per-PDF Markdown files with YAML frontmatter and page-level content sections.
