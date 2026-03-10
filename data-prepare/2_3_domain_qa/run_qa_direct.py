#!/usr/bin/env python
"""
Stage 2 (Direct): Distributed QA Generation - Question + Answer Together

Generates QA pairs where question and answer are produced together in a single call.
The generated answer is used directly as ground truth (no voting).

Features:
- Reads filtered_pages.json manifest from Stage 1
- Generates question AND answer together in one inference
- No 8-iteration voting - answer is used directly as ground truth
- Distributed processing with torchrun (single process for 32B model)
- Checkpoint/resume support

Usage:
    # Single process (32B model spans all GPUs)
    torchrun --standalone --nnodes=1 --nproc_per_node=1 \
        run_qa_direct.py \
        --input_manifest /path/to/filtered_pages.json \
        --output_dir /path/to/output

For ABCI:
    bash script/run_qa_direct.sh <input_manifest> <output_dir>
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
import torch.distributed as dist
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
    format="%(asctime)s - %(levelname)s - [%(name)s] %(message)s",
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
class QADirectConfig:
    """Configuration for direct QA generation."""
    input_manifest: Path
    output_dir: Path
    model_name: str = "Qwen/Qwen3-VL-32B-Thinking"
    dpi: int = 150
    max_retries: int = 3
    retry_delay: float = 2.0
    max_new_tokens: int = 8192
    torch_dtype: str = "auto"
    attn_implementation: str = "eager"
    load_in_4bit: bool = False
    load_in_8bit: bool = False
    checkpoint_interval: int = 10
    max_pages: Optional[int] = None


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

    def __init__(self, config: QADirectConfig):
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
# Distributed utilities
# =============================================================================

def get_rank() -> int:
    """Get current process rank."""
    if dist.is_initialized():
        return dist.get_rank()
    return int(os.environ.get("RANK", 0))


def get_world_size() -> int:
    """Get world size."""
    if dist.is_initialized():
        return dist.get_world_size()
    return int(os.environ.get("WORLD_SIZE", 1))


def is_main_process() -> bool:
    """Check if this is the main process."""
    return get_rank() == 0


# =============================================================================
# Main Pipeline
# =============================================================================

def process_manifest(config: QADirectConfig):
    """Process all PDFs from filtered manifest with direct Q+A generation."""
    start_time = time.time()
    rank = get_rank()
    world_size = get_world_size()

    logger.info("=" * 70)
    logger.info("Stage 2 (Direct): Distributed QA Generation - Q+A Together")
    logger.info("=" * 70)
    logger.info(f"Rank: {rank}/{world_size}")
    logger.info(f"Input manifest: {config.input_manifest}")
    logger.info(f"Output Dir: {config.output_dir}")
    logger.info(f"Model: {config.model_name}")
    logger.info(f"Pipeline: Direct Q+A (no voting)")
    logger.info(f"Dtype: {config.torch_dtype}")
    logger.info(f"Using PyMuPDF: {USE_PYMUPDF}")
    logger.info("=" * 70)

    # Load manifest
    manifest = json.loads(config.input_manifest.read_text(encoding="utf-8"))

    logger.info(f"Manifest version: {manifest.get('version', 'unknown')}")
    logger.info(f"Stage 1 model: {manifest.get('model', 'unknown')}")

    pdfs = manifest.get("pdfs", [])
    if not pdfs:
        logger.error("No PDFs found in manifest")
        sys.exit(1)

    # Collect all tasks (pdf, page) pairs
    all_tasks = []
    for pdf_info in pdfs:
        pdf_name = pdf_info["pdf_name"]
        unique_name = pdf_info["unique_name"]
        pdf_path = Path(pdf_info["pdf_path"])
        total_pages = pdf_info["total_pages"]
        relevant_pages = pdf_info.get("relevant_pages", [])

        for page_data in relevant_pages:
            all_tasks.append({
                "pdf_name": pdf_name,
                "unique_name": unique_name,
                "pdf_path": pdf_path,
                "total_pages": total_pages,
                "page_num": page_data["page_num"],
                "relevance_score": page_data.get("relevance_score", 3),
            })

    if config.max_pages:
        all_tasks = all_tasks[:config.max_pages]

    logger.info(f"Total tasks: {len(all_tasks)}")

    # Create output directory and checkpoint
    config.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = config.output_dir / ".checkpoint.json"
    checkpoint = CheckpointManager(checkpoint_path)

    # Filter out completed tasks
    pending_tasks = [
        t for t in all_tasks
        if not checkpoint.is_completed(t["pdf_name"], t["page_num"])
    ]
    logger.info(f"Pending tasks: {len(pending_tasks)} (skipped {len(all_tasks) - len(pending_tasks)} completed)")

    if not pending_tasks:
        logger.info("All tasks already completed!")
        return

    # Distribute tasks across ranks (for single process, rank=0 gets all)
    my_tasks = [t for i, t in enumerate(pending_tasks) if i % world_size == rank]
    logger.info(f"Rank {rank}: assigned {len(my_tasks)} tasks")

    if not my_tasks:
        logger.info(f"Rank {rank}: no tasks assigned")
        return

    # Initialize components
    renderer = StreamingPDFRenderer(config.dpi)
    logger.info("Initializing model...")
    model = QADirectModel(config)
    model.initialize()

    # Process tasks
    success_count = 0
    fail_count = 0
    total_questions = 0
    processed_count = 0

    for task in my_tasks:
        pdf_name = task["pdf_name"]
        unique_name = task["unique_name"]
        pdf_path = task["pdf_path"]
        total_pages = task["total_pages"]
        page_num = task["page_num"]
        relevance_score = task["relevance_score"]

        logger.info(f"Processing {pdf_name} page {page_num} (score={relevance_score})...")

        # Create output directory for this PDF
        pdf_output_dir = config.output_dir / unique_name
        pdf_output_dir.mkdir(parents=True, exist_ok=True)

        # Render page
        pil_image = renderer.render_page(pdf_path, page_num)
        if pil_image is None:
            logger.error(f"Failed to render page {page_num}")
            checkpoint.mark_failed(pdf_name, page_num, "Render Error")
            fail_count += 1
            continue

        # Generate QA pairs (question + answer together)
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
                "pipeline": "qa-direct",
                "method": "direct_qa_generation",
                "rank": rank,
            }
        }
        output_file.write_text(
            json.dumps(data, ensure_ascii=False, indent=2),
            encoding="utf-8"
        )
        logger.info(f"  Page {page_num} written: {len(qa_pairs)} QA pairs")

        checkpoint.mark_completed(pdf_name, page_num)
        success_count += 1
        total_questions += len(qa_pairs)
        processed_count += 1

        # Save checkpoint periodically
        if processed_count % config.checkpoint_interval == 0:
            checkpoint.save()
            logger.info(f"Checkpoint saved: {checkpoint.completed_count} completed, {checkpoint.failed_count} failed")

    # Final checkpoint save
    checkpoint.save()

    elapsed = time.time() - start_time
    elapsed_str = time.strftime("%H:%M:%S", time.gmtime(elapsed))

    logger.info("=" * 70)
    logger.info(f"Stage 2 (Direct): QA Generation Complete (Rank {rank})")
    logger.info("=" * 70)
    logger.info(f"Elapsed time: {elapsed_str}")
    logger.info(f"Tasks processed: {processed_count}")
    logger.info(f"Success: {success_count}")
    logger.info(f"Failed: {fail_count}")
    logger.info(f"Total QA pairs: {total_questions}")
    logger.info(f"Checkpoint: {checkpoint.completed_count} completed, {checkpoint.failed_count} failed")
    logger.info(f"Output directory: {config.output_dir}")
    logger.info("=" * 70)


def main():
    parser = argparse.ArgumentParser(
        description="Stage 2 (Direct): Distributed QA Generation - Q+A Together"
    )
    parser.add_argument(
        "--input_manifest",
        type=str,
        required=True,
        help="Path to filtered_pages.json from Stage 1",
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
        "--max_pages",
        type=int,
        default=None,
        help="Debug: process only first N pages total",
    )

    args = parser.parse_args()

    input_manifest = Path(args.input_manifest)
    if not input_manifest.exists():
        logger.error(f"Input manifest does not exist: {input_manifest}")
        sys.exit(1)

    output_dir = Path(args.output_dir)

    config = QADirectConfig(
        input_manifest=input_manifest,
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
        max_pages=args.max_pages,
    )

    process_manifest(config)


if __name__ == "__main__":
    main()
