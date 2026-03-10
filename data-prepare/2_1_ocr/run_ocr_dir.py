#!/usr/bin/env python
"""
Distributed Batch OCR Pipeline using HuggingFace Transformers + Qwen3-VL

Processes all PDF files under specified directories with per-page streaming OCR:
  For each page: Load → OCR (Qwen3-VL) → Write to Markdown

Features:
- Per-page streaming: Each page is written to markdown immediately after OCR
- Multi-GPU distributed processing via torchrun (8GPU/1node)
- Task-based workload distribution: (pdf_idx, page_idx) % world_size == rank
- Memory-efficient streaming PDF rendering using PyMuPDF
- Checkpoint/resume system for crash recovery
- OOM recovery with per-page retry/skip
- Final MD file has page-level headers and metadata

Processing Flow:
  1. Discover all PDFs and build page task list
  2. For each page (distributed across GPUs):
     - Load page image from PDF
     - Run OCR with Qwen VL model
     - Write result to per-page markdown file immediately
  3. Aggregate all per-page markdown files into final PDF-level markdown

Usage (8 GPU distributed):
    torchrun --nproc_per_node=8 run_ocr_dir.py --input_dir /path/to/pdfs --output_dir /path/to/output

Usage (single GPU):
    python run_ocr_dir.py --input_dir /path/to/pdfs --output_dir /path/to/output

Note:
    This pipeline does NOT use vLLM. It uses HuggingFace Transformers for inference.
"""

import argparse
import gc
import json
import logging
import os
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional, List, Tuple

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
# Distributed utilities
# =============================================================================

def is_distributed() -> bool:
    """Check if running in distributed mode."""
    return dist.is_initialized()


def get_rank() -> int:
    """Get current rank (0 if not distributed)."""
    return dist.get_rank() if is_distributed() else 0


def get_world_size() -> int:
    """Get world size (1 if not distributed)."""
    return dist.get_world_size() if is_distributed() else 1


def is_main_process() -> bool:
    """Check if this is the main process (rank 0)."""
    return get_rank() == 0


def setup_distributed():
    """Initialize distributed processing if available."""
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))

        # Check available GPU count
        num_gpus = torch.cuda.device_count()
        if num_gpus == 0:
            raise RuntimeError("No CUDA devices available")

        # Adjust local_rank if it exceeds available GPUs
        # This handles cases where CUDA_VISIBLE_DEVICES limits visible GPUs
        actual_device = local_rank % num_gpus

        if local_rank >= num_gpus:
            print(f"Warning: local_rank={local_rank} >= num_gpus={num_gpus}, "
                  f"using device {actual_device} instead", flush=True)

        # Initialize process group
        dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)
        torch.cuda.set_device(actual_device)

        return rank, world_size, actual_device
    return 0, 1, 0


def cleanup_distributed():
    """Clean up distributed processing."""
    if is_distributed():
        dist.destroy_process_group()


def barrier():
    """Synchronize all processes."""
    if is_distributed():
        dist.barrier()


# =============================================================================
# Logging setup
# =============================================================================

def setup_logging(output_dir: Path, rank: int):
    """Setup logging with rank-specific log files."""
    log_dir = output_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    log_file = log_dir / f"ocr_rank{rank}.log"

    # Clear previous handlers
    root_logger = logging.getLogger()
    for handler in root_logger.handlers[:]:
        root_logger.removeHandler(handler)

    handlers = [
        logging.FileHandler(log_file, encoding="utf-8"),
    ]
    # Only rank 0 outputs to console
    if rank == 0:
        handlers.append(logging.StreamHandler(sys.stdout))

    logging.basicConfig(
        level=logging.INFO,
        format=f"%(asctime)s - [Rank {rank}] - %(levelname)s - %(message)s",
        handlers=handlers,
    )
    return logging.getLogger(__name__)


# =============================================================================
# OCR Prompts
# =============================================================================

OCR_SYSTEM_PROMPT = """You are a high-precision OCR assistant.
You will receive a single image as input.

Task:
- Extract only the text information written in the image as accurately and completely as possible.
- The text may be written in Japanese or English. Transcribe it exactly as written in the original language (do NOT translate).
- Consider the reading order of the text and arrange it in a natural reading sequence.
  - Imagine reading from top-left to bottom-right across the entire page.
  - Follow the order a human would read: headings → body text → figure/table captions → footnotes/annotations.

Output Format:
- Output plain text only. Do not include explanations or summaries.
- Insert line breaks where lines or paragraphs change, preserving the original layout to some extent.
- Do not guess or infer unreadable or missing characters.

Prohibited Actions:
- Do not summarize or add explanatory text about the image content.
- Do not create new text that does not exist in the image.
- Do not translate or paraphrase the text. Faithfully transcribe the characters exactly as they appear in the original language."""

OCR_USER_PROMPT = "List all text that can be confirmed in the given image."


# =============================================================================
# Data Classes
# =============================================================================

@dataclass
class OCRConfig:
    """Configuration for OCR pipeline."""
    input_dirs: List[Path]
    output_dir: Path
    model_name: str = "Qwen/Qwen3-VL-32B-Instruct"
    dpi: int = 150
    max_retries: int = 3
    retry_delay: float = 2.0
    max_new_tokens: int = 8192
    checkpoint_interval: int = 10
    torch_dtype: str = "auto"
    device_map: str = "auto"
    attn_implementation: str = "eager"
    low_cpu_mem_usage: bool = True
    resume: bool = True
    max_pages: Optional[int] = None  # Debug: process only first N pages per PDF
    skip_page_headers: bool = False  # Use ---PAGE:X--- delimiter instead of ## Page X
    manifest_file: Optional[Path] = None  # JSON manifest specifying PDFs to process


@dataclass
class PageTask:
    """Represents a single page task to be processed."""
    task_id: int
    pdf_path: Path
    pdf_name: str
    page_num: int  # 1-indexed
    total_pages: int


@dataclass
class PageResult:
    """Result of OCR processing for a single page."""
    task_id: int
    pdf_name: str
    page_num: int
    text: str
    success: bool
    error_message: Optional[str] = None


# =============================================================================
# Checkpoint Manager (adapted for distributed)
# =============================================================================

class DistributedCheckpointManager:
    """Manages checkpoint for distributed OCR pipeline."""

    def __init__(self, checkpoint_path: Path, rank: int):
        self.checkpoint_path = checkpoint_path
        self.rank = rank
        self._completed: set = set()
        self._failed: dict = {}
        self._load_checkpoint()

    def _load_checkpoint(self):
        """Load existing checkpoint if available."""
        if self.checkpoint_path.exists():
            try:
                data = json.loads(self.checkpoint_path.read_text(encoding="utf-8"))
                self._completed = set(tuple(x) for x in data.get("completed_pages", []))
                self._failed = data.get("failed_pages", {})
                if self.rank == 0:
                    logging.info(f"Loaded checkpoint: {len(self._completed)} completed, {len(self._failed)} failed")
            except Exception as e:
                if self.rank == 0:
                    logging.warning(f"Failed to load checkpoint: {e}")

    def is_completed(self, pdf_name: str, page_num: int) -> bool:
        """Check if a page was already processed."""
        return (pdf_name, page_num) in self._completed

    def mark_completed(self, pdf_name: str, page_num: int, success: bool, error: Optional[str] = None):
        """Mark a page as completed."""
        self._completed.add((pdf_name, page_num))
        if not success:
            self._failed[f"{pdf_name}:{page_num}"] = error or "Unknown error"

    def save(self):
        """Save checkpoint to disk (only rank 0 should call this)."""
        if self.rank != 0:
            return
        self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "completed_pages": [list(x) for x in self._completed],
            "failed_pages": self._failed,
            "last_update": datetime.now().isoformat(),
        }
        self.checkpoint_path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2),
            encoding="utf-8"
        )


# =============================================================================
# PDF Renderer
# =============================================================================

class StreamingPDFRenderer:
    """Memory-efficient PDF renderer that yields pages one at a time."""

    def __init__(self, dpi: int):
        self.dpi = dpi

    def get_page_count(self, pdf_path: Path) -> int:
        """Get total page count for a PDF."""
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

            page = doc.load_page(page_num - 1)  # 0-indexed internally
            zoom = self.dpi / 72.0
            mat = fitz.Matrix(zoom, zoom)
            pix = page.get_pixmap(matrix=mat)
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)

            del pix
            doc.close()
            return img
        except Exception as e:
            logging.error(f"PyMuPDF failed to render {pdf_path} page {page_num}: {e}")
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
            if images:
                return images[0]
            return None
        except Exception as e:
            logging.error(f"pdf2image failed to render {pdf_path} page {page_num}: {e}")
            return None


# =============================================================================
# Transformers Model Wrapper
# =============================================================================

class TransformersVLModel:
    """Wrapper for Qwen3-VL using HuggingFace Transformers."""

    def __init__(self, config: OCRConfig, local_rank: int):
        self.config = config
        self.local_rank = local_rank
        self.model = None
        self.processor = None
        self._initialized = False

    def initialize(self):
        """Initialize the model and processor."""
        if self._initialized:
            return

        logger = logging.getLogger(__name__)
        logger.info(f"Initializing Transformers model: {self.config.model_name}")

        from transformers import AutoProcessor

        # Check available GPUs
        num_gpus = torch.cuda.device_count()
        logger.info(f"Available GPUs: {num_gpus}")
        logger.info(f"CUDA_VISIBLE_DEVICES: {os.environ.get('CUDA_VISIBLE_DEVICES', 'not set')}")

        # Check if this is a large model that requires multiple GPUs
        model_name_lower = self.config.model_name.lower()
        # Include 32B models as "large" since they also benefit from multi-GPU
        is_large_model = any(size in model_name_lower for size in ["235b", "72b", "110b", "32b", "70b"])
        is_moe_model = "moe" in model_name_lower or ("a22b" in model_name_lower)  # A22B indicates MoE

        if is_large_model or is_moe_model:
            logger.info(f"Large/MoE model detected: {self.config.model_name}")
            # For very large models (70B+), require multiple GPUs
            # 32B models can run on single high-VRAM GPU (H200: 140GB)
            requires_multi_gpu = any(size in model_name_lower for size in ["235b", "72b", "110b", "70b", "a22b"])
            if requires_multi_gpu and num_gpus < 2:
                error_msg = (
                    f"FATAL: Insufficient GPUs for very large model!\n"
                    f"Available GPUs: {num_gpus}\n"
                    f"Required GPUs: 4+ for 70B+ models\n\n"
                    f"This model ({self.config.model_name}) requires multiple GPUs.\n"
                    f"Please ensure:\n"
                    f"  1. You are using rt_HG queue with ngpus=8\n"
                    f"  2. PBS allocated all requested GPUs\n"
                    f"  3. CUDA_VISIBLE_DEVICES is set correctly\n\n"
                    f"Current CUDA_VISIBLE_DEVICES: {os.environ.get('CUDA_VISIBLE_DEVICES', 'not set')}"
                )
                logger.error(error_msg)
                raise RuntimeError(error_msg)
            elif num_gpus == 1:
                logger.info(f"Running {self.config.model_name} on single GPU (high-VRAM GPU assumed)")

        # Determine torch dtype
        if self.config.torch_dtype == "auto":
            torch_dtype = "auto"
        elif self.config.torch_dtype == "float16":
            torch_dtype = torch.float16
        elif self.config.torch_dtype == "bfloat16":
            torch_dtype = torch.bfloat16
        else:
            torch_dtype = torch.float32

        # In distributed mode, assign specific GPU
        # For large models (>70B), use device_map="auto" to distribute across GPUs
        if is_large_model or is_moe_model:
            # Large models need device_map="auto" for multi-GPU distribution
            device_map = "auto"
            logger.info(f"Large model detected, using device_map='auto' for multi-GPU distribution")
        elif is_distributed():
            device_map = {"": f"cuda:{self.local_rank}"}
        else:
            device_map = self.config.device_map

        is_vl_model = "vl" in model_name_lower
        model_loaded = False
        last_error = None

        # Load Qwen3-VL model
        try:
            from transformers import AutoModelForImageTextToText
            logger.info(f"Loading Qwen3-VL model with AutoModelForImageTextToText: {self.config.model_name}")

            self.model = AutoModelForImageTextToText.from_pretrained(
                self.config.model_name,
                torch_dtype=torch_dtype,
                device_map=device_map,
                low_cpu_mem_usage=self.config.low_cpu_mem_usage,
                trust_remote_code=True,
                attn_implementation=self.config.attn_implementation,
            )
            model_loaded = True
        except Exception as e:
            last_error = e
            error_str = str(e)
            logger.warning(f"AutoModelForImageTextToText failed: {e}")

            # Check for CUDA OOM
            if "CUDA out of memory" in error_str or "OutOfMemoryError" in error_str:
                logger.error("CUDA out of memory! This model requires more GPUs or a node with more GPU memory.")
                logger.error("Consider using rt_HG queue (8x H100 GPUs) or reducing model size.")
                raise RuntimeError(f"CUDA out of memory for model {self.config.model_name}. "
                                 f"This large model requires multiple GPUs with device_map='auto'. "
                                 f"Ensure you have requested enough GPUs (ngpus=8) and the job is running on the correct queue.")

            # For Qwen3 VL-MOE models, try AutoModelForVision2Seq as fallback
            try:
                from transformers import AutoModelForVision2Seq
                logger.info(f"Trying AutoModelForVision2Seq for Qwen3-VL: {self.config.model_name}")

                self.model = AutoModelForVision2Seq.from_pretrained(
                    self.config.model_name,
                    torch_dtype=torch_dtype,
                    device_map=device_map,
                    low_cpu_mem_usage=self.config.low_cpu_mem_usage,
                    trust_remote_code=True,
                    attn_implementation=self.config.attn_implementation,
                )
                model_loaded = True
            except Exception as e2:
                logger.warning(f"AutoModelForVision2Seq also failed for Qwen3: {e2}")
                last_error = e2

        if not model_loaded:
            error_msg = f"Failed to load model {self.config.model_name}"
            if last_error:
                error_msg += f": {last_error}"
            if is_vl_model:
                error_msg += "\nNote: This is a Vision-Language model. Ensure transformers is updated to the latest version."
            raise RuntimeError(error_msg)

        self.processor = AutoProcessor.from_pretrained(
            self.config.model_name,
            trust_remote_code=True,
        )

        logger.info(f"Model loaded, dtype: {self.model.dtype}")
        self._initialized = True

    def run_ocr(self, pil_image: Image.Image) -> Tuple[bool, str, Optional[str]]:
        """Run OCR on a single image. Returns (success, text, error_message)."""
        if not self._initialized:
            self.initialize()

        try:
            # Build conversation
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

            # Clean up
            del inputs, output_ids, generated_ids
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            return True, output_text.strip(), None

        except torch.cuda.OutOfMemoryError as e:
            gc.collect()
            torch.cuda.empty_cache()
            return False, "", f"OOM: {e}"
        except Exception as e:
            return False, "", str(e)


# =============================================================================
# Output cleaning
# =============================================================================

def clean_ocr_output(text: str) -> str:
    """Minimal cleaning of OCR output without altering content."""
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

class DistributedOCRPipeline:
    """Main distributed OCR pipeline."""

    def __init__(self, config: OCRConfig, rank: int, world_size: int, local_rank: int):
        self.config = config
        self.rank = rank
        self.world_size = world_size
        self.local_rank = local_rank
        self.logger = logging.getLogger(__name__)

        # Setup paths
        self.output_dir = config.output_dir
        self.temp_dir = self.output_dir / ".temp"
        self.checkpoint_path = self.output_dir / ".checkpoint.json"

        # Components
        self.renderer = StreamingPDFRenderer(config.dpi)
        self.checkpoint = DistributedCheckpointManager(self.checkpoint_path, rank)
        self.model: Optional[TransformersVLModel] = None

    def discover_pdfs(self) -> List[Tuple[Path, int]]:
        """Discover all PDFs and their page counts.

        If manifest_file is specified, reads PDFs from the manifest.
        Otherwise, discovers PDFs from input directories.
        """
        pdfs = []

        # If manifest file is specified, read from it
        if self.config.manifest_file:
            self.logger.info(f"Reading PDFs from manifest: {self.config.manifest_file}")
            try:
                manifest = json.loads(self.config.manifest_file.read_text(encoding="utf-8"))
                for pdf_entry in manifest.get("pdfs", []):
                    pdf_path = Path(pdf_entry["path"])
                    if pdf_path.exists():
                        page_count = pdf_entry.get("total_pages", 0)
                        if page_count == 0:
                            page_count = self.renderer.get_page_count(pdf_path)
                        if page_count > 0:
                            pdfs.append((pdf_path, page_count))
                        else:
                            self.logger.warning(f"Could not read page count for: {pdf_path}")
                    else:
                        self.logger.warning(f"PDF from manifest does not exist: {pdf_path}")
            except Exception as e:
                self.logger.error(f"Failed to read manifest file: {e}")
                return []
        else:
            # Discover from input directories
            for input_dir in self.config.input_dirs:
                if not input_dir.exists():
                    self.logger.warning(f"Input directory does not exist: {input_dir}")
                    continue
                # Handle both .pdf and .PDF extensions
                for pattern in ["*.pdf", "*.PDF"]:
                    for pdf_path in input_dir.rglob(pattern):
                        if pdf_path.is_file():
                            page_count = self.renderer.get_page_count(pdf_path)
                            if page_count > 0:
                                pdfs.append((pdf_path, page_count))
                            else:
                                self.logger.warning(f"Could not read page count for: {pdf_path}")

        self.logger.info(f"Discovered {len(pdfs)} PDF files")
        return pdfs

    def build_task_list(self, pdfs: List[Tuple[Path, int]]) -> List[PageTask]:
        """Build list of (pdf, page) tasks and assign to this rank."""
        all_tasks = []
        task_id = 0

        for pdf_path, page_count in pdfs:
            pdf_name = pdf_path.name
            max_pages = min(page_count, self.config.max_pages) if self.config.max_pages else page_count

            for page_num in range(1, max_pages + 1):
                task = PageTask(
                    task_id=task_id,
                    pdf_path=pdf_path,
                    pdf_name=pdf_name,
                    page_num=page_num,
                    total_pages=page_count,
                )
                all_tasks.append(task)
                task_id += 1

        # Filter tasks for this rank
        my_tasks = [t for t in all_tasks if t.task_id % self.world_size == self.rank]
        self.logger.info(f"Total tasks: {len(all_tasks)}, my tasks: {len(my_tasks)}")
        return my_tasks

    def process_task(self, task: PageTask) -> PageResult:
        """Process a single page task with retry logic."""
        pdf_name = task.pdf_name
        page_num = task.page_num

        # Check if already completed
        if self.config.resume and self.checkpoint.is_completed(pdf_name, page_num):
            return PageResult(
                task_id=task.task_id,
                pdf_name=pdf_name,
                page_num=page_num,
                text="",
                success=True,
                error_message="skipped (already completed)",
            )

        last_error = None

        for attempt in range(self.config.max_retries):
            try:
                # Render page
                pil_image = self.renderer.render_page(task.pdf_path, page_num)
                if pil_image is None:
                    last_error = "Failed to render page"
                    continue

                # Run OCR
                success, text, error = self.model.run_ocr(pil_image)
                pil_image.close()

                if success:
                    cleaned_text = clean_ocr_output(text)
                    return PageResult(
                        task_id=task.task_id,
                        pdf_name=pdf_name,
                        page_num=page_num,
                        text=cleaned_text,
                        success=True,
                    )
                else:
                    last_error = error
                    self.logger.warning(f"OCR failed for {pdf_name} p{page_num} (attempt {attempt+1}): {error}")

            except Exception as e:
                last_error = str(e)
                self.logger.warning(f"Exception for {pdf_name} p{page_num} (attempt {attempt+1}): {e}")

            # Wait before retry
            if attempt < self.config.max_retries - 1:
                time.sleep(self.config.retry_delay * (attempt + 1))
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        return PageResult(
            task_id=task.task_id,
            pdf_name=pdf_name,
            page_num=page_num,
            text="",
            success=False,
            error_message=last_error,
        )

    def save_temp_result(self, result: PageResult):
        """Save result to temporary markdown file (per-page streaming)."""
        if not result.success and result.error_message == "skipped (already completed)":
            return

        # Save as markdown snippet for easier aggregation
        temp_file = self.temp_dir / f"{result.pdf_name}_page{result.page_num:04d}_rank{self.rank}.md"
        temp_file.parent.mkdir(parents=True, exist_ok=True)

        # Write page content as markdown
        # Use ---PAGE:X--- delimiter when skip_page_headers is True (for Phase 1 training)
        # Otherwise use ## Page X for human-readable output
        if self.config.skip_page_headers:
            if result.success:
                content = f"---PAGE:{result.page_num}---\n{result.text}\n"
            else:
                content = f"---PAGE:{result.page_num}---\n<!-- OCR Failed: {result.error_message} -->\n"
        else:
            if result.success:
                content = f"## Page {result.page_num}\n\n{result.text}\n"
            else:
                content = f"## Page {result.page_num}\n\n<!-- OCR Failed: {result.error_message} -->\n"

        temp_file.write_text(content, encoding="utf-8")
        self.logger.info(f"Page {result.page_num} of {result.pdf_name} written to temp markdown")

        # Also save metadata as JSON for checkpoint tracking
        meta_file = self.temp_dir / f"{result.pdf_name}_page{result.page_num:04d}_rank{self.rank}.json"
        data = {
            "pdf_name": result.pdf_name,
            "page_num": result.page_num,
            "success": result.success,
            "error": result.error_message,
            "rank": self.rank,
        }
        meta_file.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    def aggregate_results(self, pdfs: List[Tuple[Path, int]]):
        """Aggregate per-page markdown files into final MD files (rank 0 only)."""
        if self.rank != 0:
            return

        self.logger.info("Aggregating per-page markdown files into final documents...")

        for pdf_path, page_count in pdfs:
            pdf_name = pdf_path.name
            pdf_stem = pdf_path.stem
            output_file = self.output_dir / f"{pdf_stem}.md"

            pages = {}
            failed_pages = []

            for page_num in range(1, page_count + 1):
                # Look for markdown temp files first (new format)
                md_temp_files = list(self.temp_dir.glob(f"{pdf_name}_page{page_num:04d}_rank*.md"))

                if md_temp_files:
                    try:
                        # Read the markdown snippet directly
                        page_content = md_temp_files[0].read_text(encoding="utf-8")
                        # Extract just the text (skip the page delimiter header)
                        lines = page_content.split("\n")
                        # Find content after the header (supports both ## Page X and ---PAGE:X---)
                        content_lines = []
                        found_header = False
                        for line in lines:
                            if line.startswith("## Page") or line.startswith("---PAGE:"):
                                found_header = True
                                continue
                            if found_header:
                                content_lines.append(line)
                        pages[page_num] = "\n".join(content_lines).strip()

                        # Check metadata for failure status
                        meta_files = list(self.temp_dir.glob(f"{pdf_name}_page{page_num:04d}_rank*.json"))
                        if meta_files:
                            meta = json.loads(meta_files[0].read_text(encoding="utf-8"))
                            if not meta.get("success"):
                                failed_pages.append((page_num, meta.get("error")))
                    except Exception as e:
                        self.logger.error(f"Failed to read temp file {md_temp_files[0]}: {e}")
                        pages[page_num] = f"<!-- Read Error: {e} -->"
                else:
                    # Fallback to JSON format (backward compatibility)
                    json_temp_files = list(self.temp_dir.glob(f"{pdf_name}_page{page_num:04d}_rank*.json"))
                    if json_temp_files:
                        try:
                            data = json.loads(json_temp_files[0].read_text(encoding="utf-8"))
                            if data.get("success"):
                                pages[page_num] = data.get("text", "")
                            else:
                                failed_pages.append((page_num, data.get("error")))
                                pages[page_num] = f"<!-- OCR Failed: {data.get('error')} -->"
                        except Exception as e:
                            self.logger.error(f"Failed to read temp file {json_temp_files[0]}: {e}")
                            pages[page_num] = f"<!-- Read Error: {e} -->"
                    elif self.checkpoint.is_completed(pdf_name, page_num):
                        pages[page_num] = "<!-- (from previous run) -->"
                    else:
                        pages[page_num] = "<!-- Page not processed -->"

            self.write_final_md(output_file, pdf_path, page_count, pages)

            if failed_pages:
                self.logger.warning(f"{pdf_name}: {len(failed_pages)} pages failed")

        self.logger.info("Aggregation complete")

    def write_final_md(self, output_file: Path, pdf_path: Path, total_pages: int, pages: dict):
        """Write final Markdown file with metadata and page contents."""
        lines = [
            "---",
            f"source_pdf: {pdf_path.name}",
            f"total_pages: {total_pages}",
            f"generated_at: {datetime.now().isoformat()}",
            f"model: {self.config.model_name}",
            f"dpi: {self.config.dpi}",
            "---",
            "",
            f"# {pdf_path.stem}",
            "",
        ]

        for page_num in sorted(pages.keys()):
            # Use ---PAGE:X--- delimiter when skip_page_headers is True
            if self.config.skip_page_headers:
                lines.append(f"---PAGE:{page_num}---")
            else:
                lines.append(f"## Page {page_num}")
                lines.append("")
            lines.append(pages[page_num])
            lines.append("")

        output_file.write_text("\n".join(lines), encoding="utf-8")
        self.logger.info(f"Written: {output_file}")

    def run(self):
        """Execute the pipeline."""
        start_time = time.time()

        self.logger.info("=" * 70)
        self.logger.info("Starting Distributed OCR Pipeline")
        self.logger.info("=" * 70)
        self.logger.info(f"Rank: {self.rank}/{self.world_size}")
        self.logger.info(f"Input directories: {[str(d) for d in self.config.input_dirs]}")
        self.logger.info(f"Output directory: {self.output_dir}")
        self.logger.info(f"Model: {self.config.model_name}")
        self.logger.info(f"DPI: {self.config.dpi}")
        self.logger.info(f"Resume: {self.config.resume}")
        self.logger.info(f"Using PyMuPDF: {USE_PYMUPDF}")
        self.logger.info("=" * 70)

        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.temp_dir.mkdir(parents=True, exist_ok=True)

        pdfs = self.discover_pdfs()
        if not pdfs:
            self.logger.warning("No PDF files found. Exiting.")
            return

        my_tasks = self.build_task_list(pdfs)

        self.logger.info("Initializing model...")
        self.model = TransformersVLModel(self.config, self.local_rank)
        self.model.initialize()

        processed = 0
        success_count = 0
        fail_count = 0
        checkpoint_counter = 0

        for task in my_tasks:
            result = self.process_task(task)

            if result.error_message != "skipped (already completed)":
                self.save_temp_result(result)
                self.checkpoint.mark_completed(
                    result.pdf_name, result.page_num, result.success, result.error_message
                )

                if result.success:
                    success_count += 1
                else:
                    fail_count += 1

            processed += 1
            checkpoint_counter += 1

            if processed % 10 == 0:
                self.logger.info(f"Progress: {processed}/{len(my_tasks)} tasks ({success_count} OK, {fail_count} failed)")

            if checkpoint_counter >= self.config.checkpoint_interval:
                self.checkpoint.save()
                checkpoint_counter = 0

        self.checkpoint.save()
        self.logger.info(f"Rank {self.rank} completed: {processed} tasks ({success_count} OK, {fail_count} failed)")

        barrier()

        if self.rank == 0:
            self.aggregate_results(pdfs)

        elapsed = time.time() - start_time
        elapsed_str = time.strftime("%H:%M:%S", time.gmtime(elapsed))

        self.logger.info("=" * 70)
        self.logger.info("OCR Pipeline Complete")
        self.logger.info("=" * 70)
        self.logger.info(f"Elapsed time: {elapsed_str}")
        self.logger.info(f"Tasks processed: {processed}")
        self.logger.info(f"Success: {success_count}")
        self.logger.info(f"Failed: {fail_count}")
        self.logger.info("=" * 70)


def main():
    parser = argparse.ArgumentParser(
        description="Distributed Batch OCR Pipeline using Transformers + Qwen3-VL"
    )
    parser.add_argument(
        "--input_dir",
        type=str,
        nargs="*",
        default=[],
        help="Input directory(ies) containing PDFs (can specify multiple)",
    )
    parser.add_argument(
        "--manifest_file",
        type=str,
        default=None,
        help="JSON manifest file specifying PDFs to process (alternative to --input_dir)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Output directory for Markdown files",
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="Qwen/Qwen3-VL-32B-Instruct",
        help="Model name (default: Qwen/Qwen3-VL-32B-Instruct)",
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
        help="Maximum retry attempts for failed pages (default: 3)",
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=8192,
        help="Maximum new tokens to generate (default: 8192)",
    )
    parser.add_argument(
        "--checkpoint_interval",
        type=int,
        default=10,
        help="Save checkpoint every N pages (default: 10)",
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
        "--no_resume",
        action="store_true",
        help="Disable resume from checkpoint (reprocess everything)",
    )
    parser.add_argument(
        "--max_pages",
        type=int,
        default=None,
        help="Debug: process only first N pages per PDF",
    )
    parser.add_argument(
        "--skip_page_headers",
        action="store_true",
        help="Use ---PAGE:X--- delimiter instead of ## Page X (for Phase 1 training)",
    )

    args = parser.parse_args()

    rank, world_size, local_rank = setup_distributed()

    output_dir = Path(args.output_dir)
    logger = setup_logging(output_dir, rank)

    # Validate inputs: either input_dir or manifest_file must be provided
    manifest_file = Path(args.manifest_file) if args.manifest_file else None
    input_dirs = [Path(d) for d in args.input_dir] if args.input_dir else []

    if not input_dirs and not manifest_file:
        logger.error("Either --input_dir or --manifest_file must be provided")
        sys.exit(1)

    if manifest_file and not manifest_file.exists():
        logger.error(f"Manifest file does not exist: {manifest_file}")
        sys.exit(1)

    for d in input_dirs:
        if not d.exists():
            logger.error(f"Input directory does not exist: {d}")
            sys.exit(1)

    config = OCRConfig(
        input_dirs=input_dirs,
        output_dir=output_dir,
        model_name=args.model_name,
        dpi=args.dpi,
        max_retries=args.max_retries,
        max_new_tokens=args.max_new_tokens,
        checkpoint_interval=args.checkpoint_interval,
        torch_dtype=args.torch_dtype,
        attn_implementation=args.attn_implementation,
        resume=not args.no_resume,
        max_pages=args.max_pages,
        skip_page_headers=args.skip_page_headers,
        manifest_file=manifest_file,
    )

    try:
        pipeline = DistributedOCRPipeline(config, rank, world_size, local_rank)
        pipeline.run()
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
