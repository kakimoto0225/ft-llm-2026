#!/usr/bin/env python
"""
Stage 2 (Direct): Sequential QA Generation for All Subfolders

Processes all subfolders sequentially in a single run.
Each subfolder is processed completely before moving to the next.

Features:
- Finds all filtered_pages.json manifests in Stage 1 output directory
- Processes subfolders one by one sequentially
- Generates question AND answer together in one inference (no voting)
- Checkpoint/resume support per subfolder
- Skips empty manifests (0 relevant pages)

Usage:
    python run_qa_direct_all.py \
        --stage1_output_dir /path/to/stage1_output \
        --output_dir /path/to/final_output

For ABCI:
    bash script/run_qa_direct_all.sh /stage1_output /final_output
"""

import argparse
import gc
import json
import logging
import os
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
# Financial Domain QA Prompts (Direct Q+A Generation)
# =============================================================================

QA_GENERATION_SYSTEM_PROMPT = """You are an expert in financial and economic education.
Based on the attached document, create 3-5 question-answer pairs that meet the following requirements.

**Document Types:**
Financial statements, earnings reports, economic reports, news articles, etc. (1 page)

**Question Design Principles:**

Purpose:
1. Document Comprehension: Ability to accurately extract necessary information from financial documents
2. Financial Knowledge Acquisition: Learn financial/economic concepts through problem-solving
3. Reasoning & Calculation: Ability to derive answers by combining multiple pieces of information

**Question Types:**
- Type_A: Numeric Extraction & Comprehension (Easy) - Read specific numbers/facts directly
- Type_B: Rate of Change & Comparison (Medium) - YoY changes, growth rates, composition ratios
- Type_C: Financial Formula Application (Medium-Hard) - ROE, WACC, PER, dividend yield, etc.
- Type_D: Complex Reasoning (Hard) - Multi-step calculations, derive non-obvious information

**Difficulty Distribution:**
- Easy: 1-2 questions (numeric extraction, ≤2 steps of reasoning)
- Medium: 1-2 questions (≥3 steps of calculation, basic financial formula application)
- Hard: 0-1 questions (~8 steps of reasoning, 10+ variables, complex financial concepts)

**Output Format:**
Output in the following JSON format only. No additional explanations needed.
IMPORTANT: Generate BOTH questions AND their answers together.

```json
{
  "qa_pairs": [
    {
      "question": "Clear, unambiguous question text.",
      "question_type": "Type_A/Type_B/Type_C/Type_D",
      "difficulty": "easy/medium/hard",
      "answer": "Concise answer with correct format/unit",
      "reasoning": "Step-by-step reasoning process",
      "explanation": "Brief explanation of the answer"
    }
  ]
}
```

**Critical Rules:**
- Generate BOTH question AND answer for each item
- The answer must be accurate and derived from the document
- Hallucination is strictly prohibited
- Do not generate questions that cannot be answered from the document
- Return an empty list if the image contains no financial/economic content
- All output must be in Japanese"""

QA_GENERATION_USER_PROMPT = """Analyze the attached financial document and create 3-5 question-answer pairs following the specified format.
For each question, provide the correct answer with reasoning.
Generate now."""


# =============================================================================
# Configuration
# =============================================================================

@dataclass
class QADirectAllConfig:
    """Configuration for sequential QA generation across all subfolders."""
    stage1_output_dir: Path
    output_dir: Path
    model_name: str = "Qwen/Qwen3-VL-32B-Thinking"
    dpi: int = 150
    max_retries: int = 1
    retry_delay: float = 2.0
    max_new_tokens: int = 8192
    torch_dtype: str = "bfloat16"
    attn_implementation: str = "flash_attention_2"
    load_in_4bit: bool = False
    load_in_8bit: bool = False
    checkpoint_interval: int = 10
    skip_empty: bool = True
    max_pages_per_subfolder: Optional[int] = None


# =============================================================================
# Checkpoint Manager
# =============================================================================

class CheckpointManager:
    """Manages checkpoint for resumable processing."""

    def __init__(self, checkpoint_path: Path):
        self.checkpoint_path = checkpoint_path
        self._completed: set = set()
        self._failed: dict = {}
        self._load()

    def _load(self):
        """Load checkpoint from file."""
        if self.checkpoint_path.exists():
            try:
                data = json.loads(self.checkpoint_path.read_text(encoding="utf-8"))
                self._completed = set(tuple(x) for x in data.get("completed_pages", []))
                self._failed = data.get("failed_pages", {})
                logger.info(f"Loaded checkpoint: {len(self._completed)} completed, {len(self._failed)} failed")
            except Exception as e:
                logger.warning(f"Failed to load checkpoint: {e}")
                self._completed = set()
                self._failed = {}

    def save(self):
        """Save checkpoint to file."""
        data = {
            "completed_pages": list(self._completed),
            "failed_pages": self._failed,
            "last_update": datetime.now().isoformat(),
        }
        self.checkpoint_path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2),
            encoding="utf-8"
        )

    def is_completed(self, pdf_name: str, page_num: int) -> bool:
        """Check if a page has been completed."""
        return (pdf_name, page_num) in self._completed

    def mark_completed(self, pdf_name: str, page_num: int):
        """Mark a page as completed."""
        self._completed.add((pdf_name, page_num))

    def mark_failed(self, pdf_name: str, page_num: int, error: str):
        """Mark a page as failed."""
        self._failed[f"{pdf_name}:{page_num}"] = error

    @property
    def completed_count(self) -> int:
        return len(self._completed)

    @property
    def failed_count(self) -> int:
        return len(self._failed)


# =============================================================================
# PDF Renderer
# =============================================================================

class StreamingPDFRenderer:
    """Memory-efficient PDF renderer."""

    def __init__(self, dpi: int):
        self.dpi = dpi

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

class QADirectModel:
    """Wrapper for Qwen VL for direct QA generation (Q+A together)."""

    def __init__(self, config: QADirectAllConfig):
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

    def generate_qa_pairs(self, pil_image: Image.Image) -> Tuple[bool, List[Dict], Optional[str]]:
        """Generate QA pairs (question + answer together) from document image."""
        if not self._initialized:
            self.initialize()

        try:
            conversation = [
                {
                    "role": "system",
                    "content": [{"type": "text", "text": QA_GENERATION_SYSTEM_PROMPT}],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": pil_image},
                        {"type": "text", "text": QA_GENERATION_USER_PROMPT},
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
                    temperature=0.3,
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

            qa_pairs = parse_qa_pairs_json(output_text)
            return True, qa_pairs, None

        except torch.cuda.OutOfMemoryError as e:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return False, [], f"OOM: {e}"
        except Exception as e:
            return False, [], str(e)


# =============================================================================
# JSON Parsing
# =============================================================================

def parse_qa_pairs_json(text: str) -> List[Dict]:
    """Parse QA pairs from model output."""
    # Remove thinking tags if present
    if '</think>' in text:
        text = text.split('</think>')[-1].strip()

    # Try to extract JSON from code block
    json_match = re.search(r'```(?:json)?\s*([\s\S]*?)\s*```', text)
    if json_match:
        json_str = json_match.group(1)
    else:
        # Try to find raw JSON
        json_match = re.search(r'\{[\s\S]*"qa_pairs"[\s\S]*\}', text)
        if json_match:
            json_str = json_match.group(0)
        else:
            logger.warning("No JSON found in QA output")
            return []

    try:
        data = json.loads(json_str)
        qa_pairs = data.get("qa_pairs", [])

        validated_pairs = []
        for pair in qa_pairs:
            if isinstance(pair, dict) and "question" in pair and "answer" in pair:
                validated_pairs.append({
                    "question": str(pair["question"]),
                    "question_type": pair.get("question_type", "Type_A"),
                    "difficulty": pair.get("difficulty", "medium"),
                    "answer": str(pair["answer"]),
                    "reasoning": str(pair.get("reasoning", "")),
                    "explanation": str(pair.get("explanation", "")),
                })
        return validated_pairs
    except json.JSONDecodeError as e:
        logger.warning(f"Failed to parse QA pairs JSON: {e}")
        return []


# =============================================================================
# Subfolder Discovery
# =============================================================================

def find_manifests(stage1_output_dir: Path, skip_empty: bool = True) -> List[Tuple[str, Path, int]]:
    """Find all filtered_pages.json manifests in Stage 1 output directory.

    Returns:
        List of (subfolder_name, manifest_path, pages_count) tuples
    """
    manifests = []

    for manifest_path in sorted(stage1_output_dir.glob("*/filtered_pages.json")):
        subfolder_name = manifest_path.parent.name

        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            pages_passed = manifest.get("statistics", {}).get("pages_passed", 0)

            if skip_empty and pages_passed == 0:
                logger.info(f"Skipping: {subfolder_name} (0 relevant pages)")
                continue

            manifests.append((subfolder_name, manifest_path, pages_passed))
            logger.info(f"Found manifest: {subfolder_name} ({pages_passed} relevant pages)")

        except Exception as e:
            logger.warning(f"Failed to read manifest {manifest_path}: {e}")
            continue

    return manifests


# =============================================================================
# Process Single Subfolder
# =============================================================================

def process_subfolder(
    subfolder_name: str,
    manifest_path: Path,
    output_dir: Path,
    model: QADirectModel,
    renderer: StreamingPDFRenderer,
    config: QADirectAllConfig,
) -> Tuple[int, int, int]:
    """Process a single subfolder.

    Returns:
        (success_count, fail_count, total_questions)
    """
    logger.info("=" * 60)
    logger.info(f"Processing subfolder: {subfolder_name}")
    logger.info("=" * 60)

    # Load manifest
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    pdfs = manifest.get("pdfs", [])

    if not pdfs:
        logger.warning(f"No PDFs in manifest for {subfolder_name}")
        return 0, 0, 0

    # Create output directory and checkpoint
    subfolder_output = output_dir / subfolder_name
    subfolder_output.mkdir(parents=True, exist_ok=True)
    checkpoint_path = subfolder_output / ".checkpoint.json"
    checkpoint = CheckpointManager(checkpoint_path)

    success_count = 0
    fail_count = 0
    total_questions = 0
    processed_count = 0

    for pdf_info in pdfs:
        pdf_name = pdf_info["pdf_name"]
        unique_name = pdf_info["unique_name"]
        pdf_path = Path(pdf_info["pdf_path"])
        total_pages = pdf_info["total_pages"]
        relevant_pages = pdf_info.get("relevant_pages", [])

        if config.max_pages_per_subfolder and processed_count >= config.max_pages_per_subfolder:
            logger.info(f"Reached max pages limit ({config.max_pages_per_subfolder}) for subfolder")
            break

        # Create output directory for this PDF
        pdf_output_dir = subfolder_output / unique_name
        pdf_output_dir.mkdir(parents=True, exist_ok=True)

        for page_data in relevant_pages:
            if config.max_pages_per_subfolder and processed_count >= config.max_pages_per_subfolder:
                break

            page_num = page_data["page_num"]
            relevance_score = page_data.get("relevance_score", 3)

            # Skip if already completed
            if checkpoint.is_completed(pdf_name, page_num):
                logger.debug(f"Skipping {pdf_name} page {page_num} (already completed)")
                continue

            logger.info(f"Processing {pdf_name} page {page_num} (score={relevance_score})...")

            # Render page
            pil_image = renderer.render_page(pdf_path, page_num)
            if pil_image is None:
                logger.error(f"Failed to render page {page_num}")
                checkpoint.mark_failed(pdf_name, page_num, "Render Error")
                fail_count += 1
                continue

            # Generate QA pairs
            last_error = None
            qa_pairs = []
            for attempt in range(config.max_retries):
                success, qa_pairs, error = model.generate_qa_pairs(pil_image)
                if success and qa_pairs:
                    logger.info(f"  Generated {len(qa_pairs)} QA pairs")
                    break
                last_error = error
                logger.warning(f"  QA generation attempt {attempt+1} failed: {error}")
                if attempt < config.max_retries - 1:
                    time.sleep(config.retry_delay * (attempt + 1))
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

            pil_image.close()

            if not qa_pairs:
                logger.error(f"  QA generation FAILED for page {page_num}")
                checkpoint.mark_failed(pdf_name, page_num, last_error or "No QA pairs generated")
                fail_count += 1
                continue

            # Write page JSON
            output_file = pdf_output_dir / f"page_{page_num:04d}.json"
            data = {
                "source_pdf": pdf_name,
                "unique_name": unique_name,
                "page_num": page_num,
                "total_pages": total_pages,
                "relevance_score": relevance_score,
                "qa_pairs": qa_pairs,
                "metadata": {
                    "model": config.model_name,
                    "generated_at": datetime.now().isoformat(),
                    "success": True,
                    "pipeline": "qa-direct-all",
                    "method": "direct_qa_generation",
                    "subfolder": subfolder_name,
                }
            }
            output_file.write_text(
                json.dumps(data, ensure_ascii=False, indent=2),
                encoding="utf-8"
            )

            checkpoint.mark_completed(pdf_name, page_num)
            success_count += 1
            total_questions += len(qa_pairs)
            processed_count += 1

            # Save checkpoint periodically
            if processed_count % config.checkpoint_interval == 0:
                checkpoint.save()

    # Final checkpoint save
    checkpoint.save()

    logger.info(f"Subfolder {subfolder_name} complete: {success_count} success, {fail_count} failed, {total_questions} QA pairs")

    return success_count, fail_count, total_questions


# =============================================================================
# Main Pipeline
# =============================================================================

def process_all_subfolders(config: QADirectAllConfig):
    """Process all subfolders sequentially."""
    start_time = time.time()

    logger.info("=" * 70)
    logger.info("Stage 2 (Direct): Sequential QA Generation for All Subfolders")
    logger.info("=" * 70)
    logger.info(f"Stage 1 Output Dir: {config.stage1_output_dir}")
    logger.info(f"Output Dir: {config.output_dir}")
    logger.info(f"Model: {config.model_name}")
    logger.info(f"Pipeline: Direct Q+A (no voting)")
    logger.info(f"Dtype: {config.torch_dtype}")
    logger.info(f"Skip Empty: {config.skip_empty}")
    logger.info(f"Using PyMuPDF: {USE_PYMUPDF}")
    logger.info("=" * 70)

    # Find all manifests
    manifests = find_manifests(config.stage1_output_dir, config.skip_empty)

    if not manifests:
        logger.error("No manifests found to process")
        sys.exit(1)

    logger.info(f"\nFound {len(manifests)} subfolders to process")
    logger.info("")

    # Create output directory
    config.output_dir.mkdir(parents=True, exist_ok=True)

    # Initialize components (model loaded once, reused for all subfolders)
    renderer = StreamingPDFRenderer(config.dpi)
    logger.info("Initializing model (will be reused for all subfolders)...")
    model = QADirectModel(config)
    model.initialize()

    # Process each subfolder sequentially
    total_success = 0
    total_fail = 0
    total_questions = 0
    completed_subfolders = []

    for idx, (subfolder_name, manifest_path, pages_count) in enumerate(manifests, 1):
        logger.info("")
        logger.info(f"[{idx}/{len(manifests)}] Starting subfolder: {subfolder_name} ({pages_count} pages)")

        subfolder_start = time.time()

        success, fail, questions = process_subfolder(
            subfolder_name=subfolder_name,
            manifest_path=manifest_path,
            output_dir=config.output_dir,
            model=model,
            renderer=renderer,
            config=config,
        )

        subfolder_elapsed = time.time() - subfolder_start
        subfolder_elapsed_str = time.strftime("%H:%M:%S", time.gmtime(subfolder_elapsed))

        total_success += success
        total_fail += fail
        total_questions += questions
        completed_subfolders.append({
            "name": subfolder_name,
            "success": success,
            "fail": fail,
            "questions": questions,
            "elapsed": subfolder_elapsed_str,
        })

        logger.info(f"[{idx}/{len(manifests)}] Completed {subfolder_name} in {subfolder_elapsed_str}")

    # Write overall summary
    summary_file = config.output_dir / "overall_summary.json"
    summary_data = {
        "stage1_output_dir": str(config.stage1_output_dir),
        "output_dir": str(config.output_dir),
        "model": config.model_name,
        "generated_at": datetime.now().isoformat(),
        "pipeline": "qa-direct-all",
        "statistics": {
            "total_subfolders": len(manifests),
            "completed_subfolders": len(completed_subfolders),
            "total_success": total_success,
            "total_fail": total_fail,
            "total_questions": total_questions,
        },
        "subfolders": completed_subfolders,
    }
    summary_file.write_text(
        json.dumps(summary_data, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    elapsed = time.time() - start_time
    elapsed_str = time.strftime("%H:%M:%S", time.gmtime(elapsed))

    logger.info("")
    logger.info("=" * 70)
    logger.info("Stage 2 (Direct): All Subfolders Complete")
    logger.info("=" * 70)
    logger.info(f"Total elapsed time: {elapsed_str}")
    logger.info(f"Subfolders processed: {len(completed_subfolders)}/{len(manifests)}")
    logger.info(f"Total success: {total_success}")
    logger.info(f"Total failed: {total_fail}")
    logger.info(f"Total QA pairs: {total_questions}")
    logger.info(f"Output directory: {config.output_dir}")
    logger.info(f"Summary: {summary_file}")
    logger.info("=" * 70)


def main():
    parser = argparse.ArgumentParser(
        description="Stage 2 (Direct): Sequential QA Generation for All Subfolders"
    )
    parser.add_argument(
        "--stage1_output_dir",
        type=str,
        required=True,
        help="Path to Stage 1 output directory containing subfolders with filtered_pages.json",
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
        default="Qwen/Qwen3-VL-32B-Thinking",
        help="Model name (default: Qwen/Qwen3-VL-32B-Thinking)",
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
        default=8192,
        help="Maximum new tokens (default: 8192)",
    )
    parser.add_argument(
        "--torch_dtype",
        type=str,
        default="auto",
        choices=["auto", "float16", "bfloat16", "float32"],
        help="Torch dtype (default: auto)",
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
        "--checkpoint_interval",
        type=int,
        default=10,
        help="Save checkpoint every N pages (default: 10)",
    )
    parser.add_argument(
        "--no_skip_empty",
        action="store_true",
        help="Do not skip subfolders with 0 relevant pages",
    )
    parser.add_argument(
        "--max_pages_per_subfolder",
        type=int,
        default=None,
        help="Debug: max pages per subfolder",
    )

    args = parser.parse_args()

    stage1_output_dir = Path(args.stage1_output_dir)
    if not stage1_output_dir.exists():
        logger.error(f"Stage 1 output directory does not exist: {stage1_output_dir}")
        sys.exit(1)

    output_dir = Path(args.output_dir)

    config = QADirectAllConfig(
        stage1_output_dir=stage1_output_dir,
        output_dir=output_dir,
        model_name=args.model_name,
        dpi=args.dpi,
        max_retries=args.max_retries,
        max_new_tokens=args.max_new_tokens,
        torch_dtype=args.torch_dtype,
        attn_implementation=args.attn_implementation,
        load_in_4bit=args.load_in_4bit,
        load_in_8bit=args.load_in_8bit,
        checkpoint_interval=args.checkpoint_interval,
        skip_empty=not args.no_skip_empty,
        max_pages_per_subfolder=args.max_pages_per_subfolder,
    )

    process_all_subfolders(config)


if __name__ == "__main__":
    main()
