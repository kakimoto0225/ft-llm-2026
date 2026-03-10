#!/usr/bin/env python
"""
Single-PDF OCR Script with Per-Page Streaming Output

Processes a single PDF with per-page streaming OCR:
  For each page: Load → OCR (Qwen) → Write to Markdown immediately

Purpose:
    OCR a single PDF using Qwen3-VL model with per-page streaming output.
    Designed to run on a single GPU (e.g., RTX-3060 with 12GB VRAM).

Features:
- Per-page streaming: Each page is written to markdown immediately after OCR
- Uses Qwen/Qwen3-VL models (2B/4B for single GPU)
- Single GPU operation (no distributed processing)
- Memory-efficient: processes one page at a time
- Optional 4-bit/8-bit quantization for low VRAM GPUs
- Page-by-page streaming PDF rendering

Processing Flow:
  1. Write markdown header (frontmatter + title)
  2. For each page:
     - Load page image from PDF
     - Run OCR with Qwen VL model
     - Append result to markdown file immediately
  3. Complete

Usage:
    python run_ocr_single_qwen3vl2b.py --input_pdf /path/to/document.pdf --output_md /path/to/output.md

For low VRAM GPUs (RTX-3060):
    python run_ocr_single_qwen3vl2b.py --input_pdf doc.pdf --output_md out.md --load_in_4bit
"""

import argparse
import gc
import logging
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional, Tuple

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
# OCR Prompts
# =============================================================================

OCR_SYSTEM_PROMPT = """あなたは高精度なOCRアシスタントです。
これから1枚の画像を入力します。

タスク:
- 画像の中に書かれている文字情報だけを、できるだけ多く・正確にテキストとして抽出してください。
- テキストは日本語か英語で書かれています。どちらもそのままの言語で書き写してください（翻訳しない）。
- 文字を読む順番を考慮し、自然な読書順で並べてください。
  - ページ全体として左上から右下へ進むイメージで、
  - 見出し → 本文 → 図や表のキャプション → 脚注や注釈
    のように、人間が読む流れを意識してください。

出力形式:
- 出力はプレーンテキストのみとし、説明や要約は書かないでください。
- 行や段落が変わるところでは改行を入れ、元のレイアウトがある程度わかるようにしてください。
- 読めない文字や欠けている箇所は推測しないでください。

禁止事項:
- 画像の内容を要約したり、説明文を追加したりしないでください。
- 画像に存在しないテキストを新たに作成しないでください。
- テキストの翻訳や言い換えを行わないでください。画像に書かれている文字を、そのままの言語で忠実に転記してください。"""

OCR_USER_PROMPT = "与えられた画像内で確認できるすべてのテキストを列挙してください。"


# =============================================================================
# Configuration
# =============================================================================

@dataclass
class SingleOCRConfig:
    """Configuration for single-PDF OCR."""
    input_pdf: Path
    output_md: Path
    model_name: str = "Qwen/Qwen3-VL-2B-Instruct"
    dpi: int = 150
    max_retries: int = 3
    retry_delay: float = 2.0
    max_new_tokens: int = 4096
    torch_dtype: str = "bfloat16"
    attn_implementation: str = "eager"
    load_in_4bit: bool = False
    load_in_8bit: bool = False
    max_pages: Optional[int] = None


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
# Model Wrapper for Qwen3-VL-2B
# =============================================================================

class Qwen3VL2BModel:
    """
    Wrapper for Qwen3-VL-2B-Instruct using HuggingFace Transformers.

    Optimized for low VRAM GPUs:
    - Supports 4-bit and 8-bit quantization via bitsandbytes
    - Uses bf16/fp16 for efficient inference
    - Single-page processing (no batching)
    """

    def __init__(self, config: SingleOCRConfig):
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

    def run_ocr(self, pil_image: Image.Image) -> Tuple[bool, str, Optional[str]]:
        """Run OCR on a single image. Returns (success, text, error)."""
        if not self._initialized:
            self.initialize()

        try:
            conversation = [
                {
                    "role": "system",
                    "content": [{"type": "text", "text": OCR_SYSTEM_PROMPT}],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": pil_image},
                        {"type": "text", "text": OCR_USER_PROMPT},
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
                    do_sample=True,
                    temperature=0.1,
                    top_p=0.95,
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

            return True, output_text.strip(), None

        except torch.cuda.OutOfMemoryError as e:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return False, "", f"OOM: {e}"
        except Exception as e:
            return False, "", str(e)


# =============================================================================
# Output cleaning
# =============================================================================

def clean_ocr_output(text: str) -> str:
    """Minimal cleaning of OCR output."""
    lines = text.split("\n")
    cleaned_lines = []
    in_fence = False

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("```"):
            if not in_fence:
                in_fence = True
                fence_lang = stripped[3:].strip().lower()
                if fence_lang in ("", "markdown", "md", "text", "txt"):
                    continue
            else:
                in_fence = False
                continue
        cleaned_lines.append(line)

    return "\n".join(cleaned_lines).strip()


# =============================================================================
# Main Pipeline
# =============================================================================

def write_md_header(config: SingleOCRConfig, total_pages: int):
    """Write markdown header (frontmatter and title)."""
    config.output_md.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "---",
        f"source_pdf: {config.input_pdf.name}",
        f"total_pages: {total_pages}",
        f"generated_at: {datetime.now().isoformat()}",
        f"model: {config.model_name}",
        f"dpi: {config.dpi}",
        "---",
        "",
        f"# {config.input_pdf.stem}",
        "",
    ]
    config.output_md.write_text("\n".join(lines), encoding="utf-8")


def append_page_to_md(config: SingleOCRConfig, page_num: int, text: str):
    """Append a single page result to the markdown file."""
    with open(config.output_md, "a", encoding="utf-8") as f:
        f.write(f"## Page {page_num}\n\n")
        f.write(text)
        f.write("\n\n")


def process_pdf(config: SingleOCRConfig):
    """Process a single PDF file with per-page streaming output."""
    start_time = time.time()

    logger.info("=" * 70)
    logger.info("Single-PDF OCR (Per-Page Streaming)")
    logger.info("=" * 70)
    logger.info(f"Input PDF: {config.input_pdf}")
    logger.info(f"Output MD: {config.output_md}")
    logger.info(f"Model: {config.model_name}")
    logger.info(f"DPI: {config.dpi}")
    logger.info(f"Dtype: {config.torch_dtype}")
    logger.info(f"4-bit: {config.load_in_4bit}, 8-bit: {config.load_in_8bit}")
    logger.info(f"Using PyMuPDF: {USE_PYMUPDF}")
    logger.info("=" * 70)

    renderer = StreamingPDFRenderer(config.dpi)

    total_pages = renderer.get_page_count(config.input_pdf)
    if total_pages == 0:
        logger.error(f"Could not read PDF or no pages: {config.input_pdf}")
        sys.exit(1)

    max_pages = min(total_pages, config.max_pages) if config.max_pages else total_pages
    logger.info(f"Total pages: {total_pages}, processing: {max_pages}")

    # Write markdown header first
    logger.info("Writing markdown header...")
    write_md_header(config, total_pages)

    logger.info("Initializing model...")
    model = Qwen3VL2BModel(config)
    model.initialize()

    success_count = 0
    fail_count = 0

    for page_num in range(1, max_pages + 1):
        logger.info(f"Processing page {page_num}/{max_pages}...")

        # Step 1: Load page
        pil_image = renderer.render_page(config.input_pdf, page_num)
        if pil_image is None:
            logger.error(f"Failed to render page {page_num}")
            append_page_to_md(config, page_num, "<!-- Render Error -->")
            fail_count += 1
            continue

        # Step 2: OCR with Qwen
        last_error = None
        page_text = None
        for attempt in range(config.max_retries):
            success, text, error = model.run_ocr(pil_image)
            if success:
                page_text = clean_ocr_output(text)
                success_count += 1
                logger.info(f"Page {page_num}: OK ({len(page_text)} chars)")
                break
            else:
                last_error = error
                logger.warning(f"Page {page_num} attempt {attempt+1} failed: {error}")
                if attempt < config.max_retries - 1:
                    time.sleep(config.retry_delay * (attempt + 1))
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
        else:
            page_text = f"<!-- OCR Failed: {last_error} -->"
            fail_count += 1
            logger.error(f"Page {page_num}: FAILED after {config.max_retries} attempts")

        # Step 3: Write to markdown immediately
        append_page_to_md(config, page_num, page_text)
        logger.info(f"Page {page_num} written to markdown")

        pil_image.close()

    elapsed = time.time() - start_time
    elapsed_str = time.strftime("%H:%M:%S", time.gmtime(elapsed))

    logger.info("=" * 70)
    logger.info("OCR Complete")
    logger.info("=" * 70)
    logger.info(f"Elapsed time: {elapsed_str}")
    logger.info(f"Pages processed: {max_pages}")
    logger.info(f"Success: {success_count}")
    logger.info(f"Failed: {fail_count}")
    logger.info(f"Output: {config.output_md}")
    logger.info("=" * 70)


def main():
    parser = argparse.ArgumentParser(
        description="Single-PDF OCR Test using Qwen3-VL-2B-Instruct"
    )
    parser.add_argument(
        "--input_pdf",
        type=str,
        required=True,
        help="Path to input PDF file",
    )
    parser.add_argument(
        "--output_md",
        type=str,
        required=True,
        help="Path to output Markdown file",
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="Qwen/Qwen3-VL-4B-Instruct",
        help="Model name (default: Qwen/Qwen3-VL-4B-Instruct)",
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
        "--max_new_tokens",
        type=int,
        default=4096,
        help="Maximum new tokens (default: 4096)",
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
        help="Load model in 4-bit quantization (requires bitsandbytes)",
    )
    parser.add_argument(
        "--load_in_8bit",
        action="store_true",
        help="Load model in 8-bit quantization (requires bitsandbytes)",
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

    output_md = Path(args.output_md)

    config = SingleOCRConfig(
        input_pdf=input_pdf,
        output_md=output_md,
        model_name=args.model_name,
        dpi=args.dpi,
        max_retries=args.max_retries,
        max_new_tokens=args.max_new_tokens,
        torch_dtype=args.torch_dtype,
        attn_implementation=args.attn_implementation,
        load_in_4bit=args.load_in_4bit,
        load_in_8bit=args.load_in_8bit,
        max_pages=args.max_pages,
    )

    process_pdf(config)


if __name__ == "__main__":
    main()
