# Data Preparation

> [Japanese README / 日本語版 README はこちら](./README_ja.md)

## Overview

Generates training data from PDF documents: OCR text extraction, QA pair generation, and domain-specific financial QA with voting-based answer validation. This module feeds prepared data into the VLM pre-training pipeline (Phase 1).

## Prerequisites

- Python 3.10+
- PyTorch with CUDA support
- `transformers` (latest version with Qwen3-VL support)
- `PyMuPDF` (`fitz`) or `pdf2image` - PDF rendering
- `Pillow` - Image processing
- `tqdm` (optional) - Progress bars
- `PyYAML` (optional) - YAML source configuration for split_pdfs.py
- GPU: 12GB+ VRAM for single GPU (2B/4B models), 8x H100 for distributed (32B+ models)

## Setup

```bash
pip install torch transformers pillow pymupdf tqdm pyyaml
```

## Directory Structure

| Sub-directory | Purpose | Status |
|---------------|---------|--------|
| `2_1_ocr/` | OCR text extraction (PDF to Markdown) | CURRENTLY UNUSED |
| `2_2_qa/` | De-Dr QA pair generation per page | Active |
| `2_3_domain_qa/` | Financial domain QA with Jaccard voting | Active |
| `split_pdfs.py` | Split PDFs into ABCI job manifests | Utility |

## Usage

### Step 0: Split PDFs into Job Manifests (split_pdfs.py)

Splits large PDF collections into non-overlapping OCR and QA job manifests for ABCI. Supports parallel page counting, persistent caching, and checkpoint/resume.

```bash
# Basic usage
python split_pdfs.py \
    --source_dirs /path/to/folder1 /path/to/folder2 \
    --output_manifest_dir ./manifests

# With YAML source configuration
python split_pdfs.py \
    --source_config ./pdf_sources.yaml \
    --output_manifest_dir ./manifests

# Resume interrupted run
python split_pdfs.py \
    --source_dirs /path/to/pdfs \
    --resume
```

### Step 1: OCR (2_1_ocr/) -- CURRENTLY UNUSED

See [2_1_ocr/README.md](./2_1_ocr/README.md) for details. This step is currently not used in the active pipeline.

### Step 2: QA Generation (2_2_qa/)

Two-stage QA generation: De (extractive) followed by Dr (self-explain/reasoning).

```bash
# Distributed (8 GPUs)
torchrun --nproc_per_node=8 2_2_qa/run_qa_dir.py \
    --input_dir /path/to/pdfs \
    --output_dir /path/to/output

# Single GPU
python 2_2_qa/run_qa_dir.py \
    --input_dir /path/to/pdfs \
    --output_dir /path/to/output

# Single PDF (local testing)
python 2_2_qa/run_qa_single.py \
    --input_pdf doc.pdf \
    --output_dir ./output \
    --load_in_4bit
```

See [2_2_qa/README.md](./2_2_qa/README.md) for details.

### Step 3: Domain-Specific Financial QA (2_3_domain_qa/)

Generates complex financial questions and validates answers through multi-iteration voting (default: 8, configurable via `--num_answer_iterations`) with Jaccard similarity.

```bash
# Distributed (8 GPUs)
torchrun --nproc_per_node=8 2_3_domain_qa/run_financial_qa_dir.py \
    --input_dir /path/to/pdfs \
    --output_dir /path/to/output

# Single PDF (local testing)
python 2_3_domain_qa/run_financial_qa_single.py \
    --input_pdf doc.pdf \
    --output_dir ./output \
    --load_in_4bit
```

See [2_3_domain_qa/README.md](./2_3_domain_qa/README.md) for details.

## Arguments

### split_pdfs.py

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--source_dirs` | Path[] | - | Source directories containing PDFs |
| `--source_config` | Path | - | YAML config file for PDF sources (alternative) |
| `--output_manifest_dir` | Path | `./manifests` | Output directory for manifest files |
| `--ocr_max_pages` | int | `100000` | Maximum total pages for OCR |
| `--qa_max_pages` | int | `20000` | Maximum total pages for QA |
| `--ocr_pages_per_job` | int | `5000` | Maximum pages per OCR job |
| `--qa_pages_per_job` | int | `1000` | Maximum pages per QA job |
| `--ocr_max_jobs` | int | `20` | Maximum number of OCR jobs |
| `--qa_max_jobs` | int | `20` | Maximum number of QA jobs |
| `--ocr_output_dir` | str | `./outputs/ocr_data` | Output directory for OCR results |
| `--qa_output_dir` | str | `./outputs/qa_data` | Output directory for QA results |
| `--ratio` | float | `5.0` | OCR:QA page ratio (default 5:1) |
| `--cache_file` | Path | `.page_count_cache.json` | Page count cache file path |
| `--checkpoint_file` | Path | `.discovery_checkpoint.json` | Checkpoint file path |
| `--resume` | flag | - | Resume from checkpoint |
| `--workers` | int | `32` | Parallel workers for page counting |
| `--batch_size` | int | `1000` | Batch size for parallel processing |
| `--no_cache` | flag | - | Disable page count caching |
| `--default_pages` | int | `1` | Default page count for PDFs that fail counting |

## Output

### split_pdfs.py

```
manifests/
  ocr_job_01.json ... ocr_job_XX.json    # OCR job manifests
  qa_job_01.json ... qa_job_XX.json      # QA job manifests
  summary.json                            # Overall summary
```

### QA Generation (2_2_qa/)

```
output_dir/
  {pdf_stem}/
    page_0001.json    # Per-page De-Dr QA pairs
    page_0002.json
    ...
    summary.json      # Per-PDF summary statistics
```

### Domain QA (2_3_domain_qa/)

```
output_dir/
  {pdf_stem}/
    page_0001.json    # Per-page financial QA with voting results
    page_0002.json
    ...
    summary.json
```

## Notes

- **2_1_ocr is currently unused** in the active pipeline. OCR is handled in Phase 1 training directly.
- All pipelines use HuggingFace Transformers (not vLLM) for inference.
- Checkpoint/resume is built into all distributed pipelines via `.checkpoint.json`.
- For ABCI: use `torchrun --nproc_per_node=8` for 8-GPU distributed processing.
- Default model for OCR and QA distributed processing is `Qwen/Qwen3-VL-32B-Instruct`; for domain QA distributed processing is `Qwen/Qwen3-VL-235B-A22B-Thinking`. For single GPU testing use `Qwen/Qwen3-VL-4B-Instruct` with `--load_in_4bit`.
- Distributed scripts (`run_*_dir.py`) use **English** prompts; single scripts (`run_*_single.py`) use **Japanese** prompts. Both produce the same output format.
