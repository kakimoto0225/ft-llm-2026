# Domain-Specific Financial QA

> [Japanese README / 日本語版 README はこちら](./README_ja.md)

## Overview

Financial domain QA generation pipeline with multi-iteration answer voting. Generates complex financial questions requiring domain expertise, then validates answers through configurable iterations of answer generation (default: 8) with Jaccard similarity voting to determine the most reliable ground truth.

Each page is first validated for financial/economic content relevance (scored 1-5). Only pages meeting the domain threshold proceed to QA generation.

## Processing Flow

1. Validate page for financial/economic content (domain relevance score 1-5)
2. If page passes the domain threshold (default: >= 3), generate complex financial domain questions
3. For each question, generate N answer iterations (default: 8) with varying temperature
4. Calculate Jaccard similarity between all short answer pairs
5. Determine correct answer via majority voting
6. Separate correct and incorrect answers in the output

## Scripts

| Script | Purpose |
|--------|---------|
| `run_financial_qa_dir.py` | Distributed batch processing (8 GPU via torchrun) |
| `run_financial_qa_single.py` | Single-PDF processing for local testing |
| `run_page_filter.py` / `run_page_filter_single.py` | Filter pages by financial content relevance |
| `run_qa_direct.py` / `run_qa_direct_single.py` | Direct QA generation (without voting) |
| `run_qa_direct_all.py` / `run_qa_direct_all_parallel.py` | Batch direct QA generation |
| `run_qa_from_filtered.py` / `run_qa_from_filtered_single.py` | QA from pre-filtered pages |

## Usage

```bash
# Distributed (8 GPUs)
torchrun --nproc_per_node=8 run_financial_qa_dir.py \
    --input_dir /path/to/pdfs \
    --output_dir /path/to/output

# Single PDF (local, low VRAM)
python run_financial_qa_single.py \
    --input_pdf doc.pdf \
    --output_dir ./output \
    --load_in_4bit
```

## Key Arguments (run_financial_qa_dir.py)

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--input_dir` | str[] | required | Input directories containing PDFs |
| `--output_dir` | str | required | Output directory for JSON files |
| `--model_name` | str | `Qwen/Qwen3-VL-235B-A22B-Thinking` | Model name |
| `--dpi` | int | `150` | DPI for PDF rendering |
| `--max_retries` | int | `3` | Maximum retry attempts for failed pages |
| `--max_new_tokens` | int | `8192` | Maximum tokens to generate |
| `--checkpoint_interval` | int | `10` | Save checkpoint every N pages |
| `--torch_dtype` | str | `auto` | Torch dtype: auto, float16, bfloat16, float32 |
| `--attn_implementation` | str | `eager` | Attention implementation: eager, flash_attention_2, sdpa |
| `--num_answer_iterations` | int | `8` | Number of answer iterations for voting |
| `--similarity_threshold` | float | `0.5` | Jaccard similarity threshold for voting |
| `--domain_threshold` | int | `3` | Minimum relevance score (1-5) for QA generation |
| `--max_pages` | int | None | Debug: process only first N pages per PDF |
| `--max_total_pages` | int | None | Limit total pages across all PDFs |
| `--no_resume` | flag | - | Disable checkpoint resume |

## Key Arguments (run_financial_qa_single.py)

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
| `--num_answer_iterations` | int | `8` | Number of answer iterations for voting |
| `--similarity_threshold` | float | `0.5` | Jaccard similarity threshold |
| `--domain_threshold` | int | `3` | Minimum relevance score (1-5) for QA generation |
| `--load_in_4bit` | flag | - | 4-bit quantization |
| `--load_in_8bit` | flag | - | 8-bit quantization |
| `--max_pages` | int | None | Debug: process only first N pages |

## Output

```
output_dir/{pdf_stem}/
  page_0001.json
  page_0002.json
  ...
  summary.json
```

Per-page JSON structure:

```json
{
  "source_pdf": "document.pdf",
  "page_num": 1,
  "total_pages": 10,
  "relevance_score": 4,
  "passes_threshold": true,
  "qa_pairs": [
    {
      "question": "...",
      "question_type": "Type_A",
      "difficulty": "medium",
      "answer": "Concise correct answer",
      "reasoning": "Step-by-step reasoning",
      "explanation": "Supplementary explanation",
      "correct_short_answer": "Concise correct answer",
      "incorrect_short_answers": ["Wrong answer 1", "Wrong answer 2"],
      "answer_iterations": [
        {"answer": "...", "reasoning": "...", "explanation": "..."}
      ],
      "jaccard_matrix": [[1.0, 0.5], [0.5, 1.0]],
      "voting_details": {
        "method": "majority_voting",
        "correct_index": 0,
        "similarity_threshold": 0.5,
        "similarity_counts": [3, 2],
        "avg_similarities": [0.65, 0.45],
        "num_candidates": 1,
        "total_iterations": 8
      }
    }
  ],
  "metadata": {
    "model": "Qwen/Qwen3-VL-235B-A22B-Thinking",
    "generated_at": "...",
    "success": true,
    "pipeline": "financial-qa-voting",
    "num_answer_iterations": 8,
    "similarity_threshold": 0.5,
    "domain_relevance_threshold": 3
  }
}
```
