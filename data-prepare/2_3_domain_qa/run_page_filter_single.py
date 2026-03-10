#!/usr/bin/env python
"""
Stage 1: Single PDF Page Filtering for Financial Domain QA Pipeline

Fast relevance scoring of a single PDF using Qwen/Qwen3-VL-8B-Instruct.
Use this for testing before running the full distributed pipeline.

Features:
- Fast 8B model for quick page classification
- Outputs filtered_pages.json manifest
- Support for 4-bit/8-bit quantization for low VRAM

Usage:
    python run_page_filter_single.py --input_pdf /path/to/doc.pdf --output_dir /path/to/output

For low VRAM:
    python run_page_filter_single.py --input_pdf doc.pdf --output_dir out --load_in_4bit
"""

import argparse
import gc
import json
import logging
import re
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from PIL import Image

# Try PyMuPDF first (memory efficient), fallback to pdf2image
try:
    import fitz  # PyMuPDF
    USE_PYMUPDF = True
except ImportError:
    import pdf2image
    USE_PYMUPDF = False


# =============================================================================
# Logging setup
# =============================================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger(__name__)


# =============================================================================
# Domain Validation Prompts
# =============================================================================

DOMAIN_VALIDATION_SYSTEM_PROMPT = """You are an expert document classifier specializing in financial and economic content.

Task:
Analyze the given document page and rate its relevance to financial/economic domains.

**Output: A single integer from 1 to 5. No other text.**

Scoring Criteria:

**Score 1: No financial/economic content**
- General text, articles, news unrelated to finance
- Personal narratives, literature, entertainment content
- Technical/scientific documents without economic context
- Images, photos, or graphics without financial data

**Score 2: Minimal financial relevance**
- Mentions money amounts without financial context
- Generic business communications (letters, memos)
- Product descriptions with prices only
- Company profiles without financial data

**Score 3: Moderate financial content**
- Basic revenue/profit mentions in text
- Simple financial tables (single metrics)
- Business performance summaries (qualitative)
- Economic news articles with data
- Company overview with basic financial highlights

**Score 4: Strong financial/economic focus**
- Income statements, balance sheets (partial)
- Quarterly/annual financial summaries
- Investment analysis with numerical data
- Economic indicators and market trends
- Financial ratio analysis
- Cash flow discussions with figures
- Segment revenue breakdowns

**Score 5: Core financial document**
- Complete financial statements (income, balance sheet, cash flow)
- Detailed annual report financial sections
- SEC filings (10-K, 10-Q equivalent)
- Auditor reports with financial data
- Comprehensive earnings reports
- Detailed financial footnotes
- Multi-year financial comparisons"""

DOMAIN_VALIDATION_USER_PROMPT = """Analyze this document page and rate its financial/economic relevance.
Output only a single integer from 1 to 5."""


# =============================================================================
# Configuration
# =============================================================================

@dataclass
class PageFilterConfig:
    """Configuration for single PDF page filtering."""
    input_pdf: Path
    output_dir: Path
    model_name: str = "Qwen/Qwen3-VL-8B-Instruct"
    dpi: int = 150
    max_retries: int = 3
    retry_delay: float = 1.0
    max_new_tokens: int = 256
    torch_dtype: str = "bfloat16"
    attn_implementation: str = "eager"
    load_in_4bit: bool = False
    load_in_8bit: bool = False
    max_pages: Optional[int] = None
    relevance_threshold: int = 3


# =============================================================================
# PDF Renderer
# =============================================================================

class StreamingPDFRenderer:
    """Memory-efficient PDF renderer."""

    def __init__(self, dpi: int):
        self.dpi = dpi

    def get_page_count(self, pdf_path: Path) -> int:
        """Get total page count."""
        if USE_PYMUPDF:
            try:
                doc = fitz.open(pdf_path)
                count = len(doc)
                doc.close()
                return count
            except Exception:
                return 0
        else:
            try:
                info = pdf2image.pdfinfo_from_path(pdf_path)
                return info.get("Pages", 0)
            except Exception:
                return 0

    def render_page(self, pdf_path: Path, page_num: int) -> Optional[Image.Image]:
        """Render a single page (1-indexed) to PIL Image."""
        if USE_PYMUPDF:
            return self._render_page_pymupdf(pdf_path, page_num)
        else:
            return self._render_page_pdf2image(pdf_path, page_num)

    def _render_page_pymupdf(self, pdf_path: Path, page_num: int) -> Optional[Image.Image]:
        """Render using PyMuPDF."""
        try:
            doc = fitz.open(pdf_path)
            if page_num < 1 or page_num > len(doc):
                doc.close()
                return None

            page = doc.load_page(page_num - 1)
            zoom = self.dpi / 72.0
            mat = fitz.Matrix(zoom, zoom)
            pix = page.get_pixmap(matrix=mat)
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)

            del pix
            doc.close()
            return img
        except Exception as e:
            logger.error(f"PyMuPDF render error: {e}")
            return None

    def _render_page_pdf2image(self, pdf_path: Path, page_num: int) -> Optional[Image.Image]:
        """Render using pdf2image."""
        try:
            images = pdf2image.convert_from_path(
                pdf_path,
                dpi=self.dpi,
                fmt="png",
                first_page=page_num,
                last_page=page_num,
            )
            return images[0] if images else None
        except Exception as e:
            logger.error(f"pdf2image render error: {e}")
            return None


# =============================================================================
# Model Wrapper
# =============================================================================

class PageFilterModel:
    """Wrapper for Qwen3-VL for page filtering."""

    def __init__(self, config: PageFilterConfig):
        self.config = config
        self.model = None
        self.processor = None
        self._initialized = False

    def initialize(self):
        """Initialize model and processor."""
        if self._initialized:
            return

        logger.info(f"Initializing model: {self.config.model_name}")

        from transformers import AutoProcessor

        # Determine torch dtype
        if self.config.torch_dtype == "auto":
            torch_dtype = "auto"
        elif self.config.torch_dtype == "float16":
            torch_dtype = torch.float16
        elif self.config.torch_dtype == "bfloat16":
            torch_dtype = torch.bfloat16
        else:
            torch_dtype = torch.float32

        # Quantization config
        quantization_config = None
        if self.config.load_in_4bit or self.config.load_in_8bit:
            try:
                from transformers import BitsAndBytesConfig
                if self.config.load_in_4bit:
                    logger.info("Loading model with 4-bit quantization")
                    quantization_config = BitsAndBytesConfig(
                        load_in_4bit=True,
                        bnb_4bit_compute_dtype=torch.bfloat16,
                        bnb_4bit_use_double_quant=True,
                        bnb_4bit_quant_type="nf4",
                    )
                else:
                    logger.info("Loading model with 8-bit quantization")
                    quantization_config = BitsAndBytesConfig(load_in_8bit=True)
            except ImportError:
                logger.warning("bitsandbytes not installed, loading without quantization")
                quantization_config = None

        model_name_lower = self.config.model_name.lower()
        model_loaded = False

        # Try Qwen3-VL first
        if "qwen3" in model_name_lower:
            try:
                from transformers import AutoModelForVision2Seq
                logger.info("Loading with AutoModelForVision2Seq (Qwen3-VL)")

                load_kwargs = {
                    "trust_remote_code": True,
                    "device_map": "auto",
                    "low_cpu_mem_usage": True,
                    "attn_implementation": self.config.attn_implementation,
                }
                if quantization_config:
                    load_kwargs["quantization_config"] = quantization_config
                else:
                    load_kwargs["torch_dtype"] = torch_dtype

                self.model = AutoModelForVision2Seq.from_pretrained(
                    self.config.model_name,
                    **load_kwargs
                )
                model_loaded = True
            except Exception as e:
                logger.warning(f"AutoModelForVision2Seq failed: {e}")

        # Fallback to Qwen2-VL
        if not model_loaded:
            try:
                from transformers import Qwen2VLForConditionalGeneration
                logger.info("Loading with Qwen2VLForConditionalGeneration")

                load_kwargs = {
                    "trust_remote_code": True,
                    "device_map": "auto",
                    "low_cpu_mem_usage": True,
                    "attn_implementation": self.config.attn_implementation,
                }
                if quantization_config:
                    load_kwargs["quantization_config"] = quantization_config
                else:
                    load_kwargs["torch_dtype"] = torch_dtype

                self.model = Qwen2VLForConditionalGeneration.from_pretrained(
                    self.config.model_name,
                    **load_kwargs
                )
                model_loaded = True
            except Exception as e:
                logger.warning(f"Qwen2VLForConditionalGeneration failed: {e}")

        if not model_loaded:
            raise RuntimeError(f"Failed to load model: {self.config.model_name}")

        self.processor = AutoProcessor.from_pretrained(
            self.config.model_name,
            trust_remote_code=True,
        )

        if torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated() / 1024**3
            reserved = torch.cuda.memory_reserved() / 1024**3
            logger.info(f"GPU Memory - Allocated: {allocated:.2f}GB, Reserved: {reserved:.2f}GB")

        logger.info(f"Model loaded successfully, dtype: {self.model.dtype}")
        self._initialized = True

    def validate_domain(self, pil_image: Image.Image) -> Tuple[bool, int, Optional[str]]:
        """Validate if page contains financial/economic content."""
        if not self._initialized:
            self.initialize()

        try:
            conversation = [
                {
                    "role": "system",
                    "content": [{"type": "text", "text": DOMAIN_VALIDATION_SYSTEM_PROMPT}],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": pil_image},
                        {"type": "text", "text": DOMAIN_VALIDATION_USER_PROMPT},
                    ],
                }
            ]

            text_prompt = self.processor.apply_chat_template(
                conversation,
                add_generation_prompt=True,
            )

            inputs = self.processor(
                text=[text_prompt],
                images=[pil_image],
                padding=True,
                return_tensors="pt",
            )
            inputs = inputs.to(self.model.device)

            with torch.inference_mode():
                output_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=self.config.max_new_tokens,
                    do_sample=False,
                    temperature=None,
                )

            generated_ids = output_ids[0][inputs["input_ids"].shape[1]:]
            output_text = self.processor.decode(
                generated_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=True,
            )

            del inputs, output_ids, generated_ids
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            score = parse_validation_score(output_text)
            return True, score, None

        except torch.cuda.OutOfMemoryError as e:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return False, 1, f"OOM: {e}"
        except Exception as e:
            return False, 1, str(e)


def parse_validation_score(text: str) -> int:
    """Parse domain validation score from model output."""
    text = text.strip()

    # Handle Thinking model format
    if '</think>' in text:
        after_think = text.split('</think>')[-1].strip()
        if after_think:
            match = re.search(r'[1-5]', after_think)
            if match:
                return int(match.group())

    matches = re.findall(r'[1-5]', text)
    if matches:
        return int(matches[-1])

    return 1


# =============================================================================
# Main Pipeline
# =============================================================================

def process_pdf(config: PageFilterConfig):
    """Process a single PDF file for page filtering."""
    start_time = time.time()

    logger.info("=" * 70)
    logger.info("Stage 1: Single PDF Page Filtering")
    logger.info("=" * 70)
    logger.info(f"Input PDF: {config.input_pdf}")
    logger.info(f"Output Dir: {config.output_dir}")
    logger.info(f"Model: {config.model_name}")
    logger.info(f"DPI: {config.dpi}")
    logger.info(f"Relevance Threshold: {config.relevance_threshold}")
    logger.info(f"Dtype: {config.torch_dtype}")
    logger.info(f"4-bit: {config.load_in_4bit}, 8-bit: {config.load_in_8bit}")
    logger.info(f"Using PyMuPDF: {USE_PYMUPDF}")
    logger.info("=" * 70)

    # Create output directory
    config.output_dir.mkdir(parents=True, exist_ok=True)

    renderer = StreamingPDFRenderer(config.dpi)

    total_pages = renderer.get_page_count(config.input_pdf)
    if total_pages == 0:
        logger.error(f"Could not read PDF or no pages: {config.input_pdf}")
        sys.exit(1)

    max_pages = min(total_pages, config.max_pages) if config.max_pages else total_pages
    logger.info(f"Total pages: {total_pages}, processing: {max_pages}")

    logger.info("Initializing model...")
    model = PageFilterModel(config)
    model.initialize()

    # Process pages
    relevant_pages = []
    page_results = []
    success_count = 0
    fail_count = 0

    for page_num in range(1, max_pages + 1):
        logger.info(f"Processing page {page_num}/{max_pages}...")

        pil_image = renderer.render_page(config.input_pdf, page_num)
        if pil_image is None:
            logger.error(f"Failed to render page {page_num}")
            page_results.append({
                "page_num": page_num,
                "relevance_score": 0,
                "passes_threshold": False,
                "success": False,
                "error": "Render Error",
            })
            fail_count += 1
            continue

        last_error = None
        for attempt in range(config.max_retries):
            v_success, relevance_score, v_error = model.validate_domain(pil_image)
            if v_success:
                break
            last_error = v_error
            logger.warning(f"Page {page_num} attempt {attempt+1} failed: {v_error}")
            if attempt < config.max_retries - 1:
                time.sleep(config.retry_delay * (attempt + 1))
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        pil_image.close()

        if not v_success:
            page_results.append({
                "page_num": page_num,
                "relevance_score": 1,
                "passes_threshold": False,
                "success": False,
                "error": last_error,
            })
            fail_count += 1
            continue

        passes_threshold = relevance_score >= config.relevance_threshold
        status = "PASS" if passes_threshold else "FILTERED"
        logger.info(f"  Page {page_num}: score={relevance_score} [{status}]")

        page_results.append({
            "page_num": page_num,
            "relevance_score": relevance_score,
            "passes_threshold": passes_threshold,
            "success": True,
        })
        success_count += 1

        if passes_threshold:
            relevant_pages.append({
                "page_num": page_num,
                "relevance_score": relevance_score,
            })

    # Build manifest
    manifest = {
        "version": "1.0",
        "stage": "page_filter",
        "model": config.model_name,
        "threshold": config.relevance_threshold,
        "generated_at": datetime.now().isoformat(),
        "statistics": {
            "total_pdfs": 1,
            "total_pages_scanned": max_pages,
            "pages_passed": len(relevant_pages),
            "pages_filtered": max_pages - len(relevant_pages),
        },
        "pdfs": [
            {
                "pdf_path": str(config.input_pdf.absolute()),
                "pdf_name": config.input_pdf.name,
                "unique_name": config.input_pdf.stem,
                "total_pages": total_pages,
                "relevant_pages": relevant_pages,
            }
        ] if relevant_pages else [],
    }

    # Save manifest
    manifest_path = config.output_dir / "filtered_pages.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )
    logger.info(f"Manifest written to {manifest_path}")

    # Save detailed results
    results_path = config.output_dir / "page_results.json"
    results_data = {
        "source_pdf": config.input_pdf.name,
        "total_pages": total_pages,
        "processed_pages": max_pages,
        "model": config.model_name,
        "threshold": config.relevance_threshold,
        "generated_at": datetime.now().isoformat(),
        "statistics": {
            "success_count": success_count,
            "fail_count": fail_count,
            "pages_passed": len(relevant_pages),
            "pages_filtered": success_count - len(relevant_pages),
        },
        "pages": page_results,
    }
    results_path.write_text(
        json.dumps(results_data, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )
    logger.info(f"Detailed results written to {results_path}")

    elapsed = time.time() - start_time
    elapsed_str = time.strftime("%H:%M:%S", time.gmtime(elapsed))

    logger.info("=" * 70)
    logger.info("Stage 1: Page Filtering Complete")
    logger.info("=" * 70)
    logger.info(f"Elapsed time: {elapsed_str}")
    logger.info(f"Pages processed: {max_pages}")
    logger.info(f"Success: {success_count}")
    logger.info(f"Failed: {fail_count}")
    logger.info(f"Passed threshold: {len(relevant_pages)}")
    logger.info(f"Filtered out: {success_count - len(relevant_pages)}")
    logger.info(f"Manifest: {manifest_path}")
    logger.info("=" * 70)


def main():
    parser = argparse.ArgumentParser(
        description="Stage 1: Single PDF Page Filtering"
    )
    parser.add_argument(
        "--input_pdf",
        type=str,
        required=True,
        help="Path to input PDF file",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Path to output directory",
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="Qwen/Qwen3-VL-8B-Instruct",
        help="Model name (default: Qwen/Qwen3-VL-8B-Instruct)",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=150,
        help="DPI for PDF rendering (default: 150)",
    )
    parser.add_argument(
        "--max_retries",
        type=int,
        default=3,
        help="Maximum retry attempts (default: 3)",
    )
    parser.add_argument(
        "--torch_dtype",
        type=str,
        default="bfloat16",
        choices=["auto", "float16", "bfloat16", "float32"],
        help="Torch dtype (default: bfloat16)",
    )
    parser.add_argument(
        "--attn_implementation",
        type=str,
        default="eager",
        choices=["eager", "flash_attention_2", "sdpa"],
        help="Attention implementation (default: eager)",
    )
    parser.add_argument(
        "--load_in_4bit",
        action="store_true",
        help="Load model in 4-bit quantization",
    )
    parser.add_argument(
        "--load_in_8bit",
        action="store_true",
        help="Load model in 8-bit quantization",
    )
    parser.add_argument(
        "--threshold",
        type=int,
        default=3,
        choices=[1, 2, 3, 4, 5],
        help="Minimum relevance score to pass filtering (default: 3)",
    )
    parser.add_argument(
        "--max_pages",
        type=int,
        default=None,
        help="Debug: process only first N pages",
    )

    args = parser.parse_args()

    input_pdf = Path(args.input_pdf)
    if not input_pdf.exists():
        logger.error(f"Input PDF does not exist: {input_pdf}")
        sys.exit(1)

    output_dir = Path(args.output_dir)

    config = PageFilterConfig(
        input_pdf=input_pdf,
        output_dir=output_dir,
        model_name=args.model_name,
        dpi=args.dpi,
        max_retries=args.max_retries,
        torch_dtype=args.torch_dtype,
        attn_implementation=args.attn_implementation,
        load_in_4bit=args.load_in_4bit,
        load_in_8bit=args.load_in_8bit,
        relevance_threshold=args.threshold,
        max_pages=args.max_pages,
    )

    process_pdf(config)


if __name__ == "__main__":
    main()
