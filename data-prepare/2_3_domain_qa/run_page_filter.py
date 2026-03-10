#!/usr/bin/env python
"""
Stage 1: Distributed Page Filtering for Financial Domain QA Pipeline

Fast relevance scoring of PDF pages using Qwen/Qwen3-VL-8B-Instruct.
Filters pages based on financial/economic content relevance before expensive QA generation.

Features:
- Fast 8B model for quick page classification
- 8 GPU parallel processing (model fits on single GPU)
- Outputs filtered_pages.json manifest for Stage 2
- Checkpoint/resume support
- Per-PDF page relevance tracking

Output: filtered_pages.json manifest containing:
- List of PDFs with their relevant pages (score >= threshold)
- Statistics on filtering effectiveness
- Ready for Stage 2 (run_qa_from_filtered.py)

Usage (8 GPU distributed):
    torchrun --nproc_per_node=8 run_page_filter.py --input_dir /path/to/pdfs --output_dir /path/to/output

Usage (single GPU):
    python run_page_filter.py --input_dir /path/to/pdfs --output_dir /path/to/output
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

    log_file = log_dir / f"page_filter_rank{rank}.log"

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
# Data Classes
# =============================================================================

@dataclass
class PageFilterConfig:
    """Configuration for page filtering pipeline."""
    input_dirs: List[Path]
    output_dir: Path
    model_name: str = "Qwen/Qwen3-VL-8B-Instruct"
    dpi: int = 150
    max_retries: int = 3
    retry_delay: float = 1.0
    max_new_tokens: int = 256
    checkpoint_interval: int = 50
    torch_dtype: str = "bfloat16"
    device_map: str = "auto"
    attn_implementation: str = "eager"
    low_cpu_mem_usage: bool = True
    resume: bool = True
    max_pages: Optional[int] = None
    relevance_threshold: int = 3  # Pages scoring >= this are included


@dataclass
class PageTask:
    """Represents a single page task to be processed."""
    task_id: int
    pdf_path: Path
    pdf_name: str
    unique_name: str
    page_num: int
    total_pages: int


@dataclass
class PageFilterResult:
    """Result of page filtering."""
    task_id: int
    pdf_name: str
    unique_name: str
    page_num: int
    relevance_score: int
    passes_threshold: bool
    success: bool
    error_message: Optional[str] = None


# =============================================================================
# Checkpoint Manager
# =============================================================================

class FilterCheckpointManager:
    """Manages checkpoint for page filtering pipeline."""

    def __init__(self, checkpoint_path: Path, rank: int):
        self.checkpoint_path = checkpoint_path
        self.rank = rank
        self._completed: set = set()
        self._results: Dict[str, Dict[int, int]] = {}  # pdf_name -> {page_num: score}
        self._load_checkpoint()

    def _load_checkpoint(self):
        """Load existing checkpoint if available."""
        if self.checkpoint_path.exists():
            try:
                data = json.loads(self.checkpoint_path.read_text(encoding="utf-8"))
                self._completed = set(tuple(x) for x in data.get("completed_pages", []))
                self._results = data.get("results", {})
                if self.rank == 0:
                    logging.info(f"Loaded checkpoint: {len(self._completed)} completed pages")
            except Exception as e:
                if self.rank == 0:
                    logging.warning(f"Failed to load checkpoint: {e}")

    def is_completed(self, unique_name: str, page_num: int) -> bool:
        """Check if a page was already processed."""
        return (unique_name, page_num) in self._completed

    def get_cached_score(self, unique_name: str, page_num: int) -> Optional[int]:
        """Get cached relevance score if available."""
        if unique_name in self._results:
            return self._results[unique_name].get(page_num)
        return None

    def mark_completed(self, unique_name: str, page_num: int, score: int):
        """Mark a page as completed with its score."""
        self._completed.add((unique_name, page_num))
        if unique_name not in self._results:
            self._results[unique_name] = {}
        self._results[unique_name][page_num] = score

    def save(self):
        """Save checkpoint to disk (only rank 0 should call this)."""
        if self.rank != 0:
            return
        self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "completed_pages": [list(x) for x in self._completed],
            "results": self._results,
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
    """Memory-efficient PDF renderer."""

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

            page = doc.load_page(page_num - 1)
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
# Model Wrapper
# =============================================================================

class PageFilterModel:
    """Wrapper for Qwen3-VL-8B for fast page filtering."""

    def __init__(self, config: PageFilterConfig, local_rank: int):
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

        # In distributed mode, assign specific GPU (8B model fits on single GPU)
        if is_distributed():
            device_map = {"": f"cuda:{self.local_rank}"}
        else:
            device_map = self.config.device_map

        model_name_lower = self.config.model_name.lower()
        is_qwen3 = "qwen3" in model_name_lower
        model_loaded = False

        # Try Qwen3-VL first
        if is_qwen3:
            try:
                from transformers import AutoModelForImageTextToText
                logger.info(f"Loading Qwen3-VL model with AutoModelForImageTextToText")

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
                logger.warning(f"AutoModelForImageTextToText failed: {e}")
                # Try AutoModelForVision2Seq as fallback
                try:
                    from transformers import AutoModelForVision2Seq
                    logger.info(f"Trying AutoModelForVision2Seq for Qwen3-VL")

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
                    logger.warning(f"AutoModelForVision2Seq also failed: {e2}")

        # Try Qwen2-VL as fallback
        if not model_loaded:
            try:
                from transformers import Qwen2VLForConditionalGeneration
                logger.info(f"Loading Qwen2-VL model")

                self.model = Qwen2VLForConditionalGeneration.from_pretrained(
                    self.config.model_name,
                    torch_dtype=torch_dtype,
                    device_map=device_map,
                    low_cpu_mem_usage=self.config.low_cpu_mem_usage,
                    trust_remote_code=True,
                    attn_implementation=self.config.attn_implementation,
                )
                model_loaded = True
            except Exception as e:
                logger.warning(f"Qwen2VLForConditionalGeneration failed: {e}")

        if not model_loaded:
            raise RuntimeError(f"Failed to load model {self.config.model_name}")

        self.processor = AutoProcessor.from_pretrained(
            self.config.model_name,
            trust_remote_code=True,
        )

        logger.info(f"Model loaded, dtype: {self.model.dtype}")
        self._initialized = True

    def validate_domain(self, pil_image: Image.Image) -> Tuple[bool, int, Optional[str]]:
        """Validate if page contains financial/economic content.

        Returns:
            (success, relevance_score, error)
            relevance_score: int (1-5), default 1 on error
        """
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
                    do_sample=False,  # Deterministic for consistent scoring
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
            torch.cuda.empty_cache()
            return False, 1, f"OOM: {e}"
        except Exception as e:
            return False, 1, str(e)


def parse_validation_score(text: str) -> int:
    """Parse domain validation score from model output.

    Handles Thinking models that wrap reasoning in <think>...</think> tags.

    Returns:
        int: Score 1-5, defaults to 1 if parsing fails
    """
    text = text.strip()

    # Handle Thinking model format: extract content after </think>
    if '</think>' in text:
        after_think = text.split('</think>')[-1].strip()
        if after_think:
            match = re.search(r'[1-5]', after_think)
            if match:
                return int(match.group())

    # Fallback: find the LAST digit 1-5 (more robust for reasoning models)
    matches = re.findall(r'[1-5]', text)
    if matches:
        return int(matches[-1])

    return 1  # Default to 1 (non-financial) on parse failure


# =============================================================================
# Main Pipeline
# =============================================================================

class DistributedPageFilterPipeline:
    """Main distributed page filtering pipeline."""

    def __init__(self, config: PageFilterConfig, rank: int, world_size: int, local_rank: int):
        self.config = config
        self.rank = rank
        self.world_size = world_size
        self.local_rank = local_rank
        self.logger = logging.getLogger(__name__)

        # Setup paths
        self.output_dir = config.output_dir
        self.checkpoint_path = self.output_dir / ".checkpoint_stage1.json"
        self.manifest_path = self.output_dir / "filtered_pages.json"

        # Components
        self.renderer = StreamingPDFRenderer(config.dpi)
        self.checkpoint = FilterCheckpointManager(self.checkpoint_path, rank)
        self.model: Optional[PageFilterModel] = None

        # Results collection
        self.all_results: List[PageFilterResult] = []

    def discover_pdfs(self) -> List[Tuple[Path, int, str]]:
        """Discover all PDFs and their page counts."""
        pdfs = []
        seen_names = {}

        for input_dir in self.config.input_dirs:
            if not input_dir.exists():
                self.logger.warning(f"Input directory does not exist: {input_dir}")
                continue
            for pdf_path in input_dir.rglob("*.pdf"):
                if pdf_path.is_file():
                    page_count = self.renderer.get_page_count(pdf_path)
                    if page_count > 0:
                        base_name = pdf_path.stem

                        if base_name in seen_names:
                            parent_name = pdf_path.parent.name
                            unique_name = f"{parent_name}_{base_name}"
                            counter = 1
                            while unique_name in seen_names:
                                unique_name = f"{parent_name}_{base_name}_{counter}"
                                counter += 1
                        else:
                            unique_name = base_name

                        seen_names[unique_name] = pdf_path
                        pdfs.append((pdf_path, page_count, unique_name))
                    else:
                        self.logger.warning(f"Could not read page count for: {pdf_path}")

        self.logger.info(f"Discovered {len(pdfs)} PDF files")
        return pdfs

    def build_task_list(self, pdfs: List[Tuple[Path, int, str]]) -> List[PageTask]:
        """Build list of page tasks and assign to this rank."""
        all_tasks = []
        task_id = 0

        for pdf_path, page_count, unique_name in pdfs:
            pdf_name = pdf_path.name
            max_pages = min(page_count, self.config.max_pages) if self.config.max_pages else page_count

            for page_num in range(1, max_pages + 1):
                task = PageTask(
                    task_id=task_id,
                    pdf_path=pdf_path,
                    pdf_name=pdf_name,
                    unique_name=unique_name,
                    page_num=page_num,
                    total_pages=page_count,
                )
                all_tasks.append(task)
                task_id += 1

        # Filter tasks for this rank
        my_tasks = [t for t in all_tasks if t.task_id % self.world_size == self.rank]
        self.logger.info(f"Total tasks: {len(all_tasks)}, my tasks: {len(my_tasks)}")
        return my_tasks

    def process_task(self, task: PageTask) -> PageFilterResult:
        """Process a single page task."""
        unique_name = task.unique_name
        page_num = task.page_num

        # Check if already completed
        if self.config.resume and self.checkpoint.is_completed(unique_name, page_num):
            cached_score = self.checkpoint.get_cached_score(unique_name, page_num)
            if cached_score is not None:
                return PageFilterResult(
                    task_id=task.task_id,
                    pdf_name=task.pdf_name,
                    unique_name=unique_name,
                    page_num=page_num,
                    relevance_score=cached_score,
                    passes_threshold=cached_score >= self.config.relevance_threshold,
                    success=True,
                    error_message="cached",
                )

        last_error = None

        for attempt in range(self.config.max_retries):
            try:
                # Render page
                pil_image = self.renderer.render_page(task.pdf_path, page_num)
                if pil_image is None:
                    last_error = "Failed to render page"
                    continue

                # Domain validation
                v_success, relevance_score, v_error = self.model.validate_domain(pil_image)
                pil_image.close()

                if not v_success:
                    last_error = v_error
                    continue

                passes_threshold = relevance_score >= self.config.relevance_threshold

                return PageFilterResult(
                    task_id=task.task_id,
                    pdf_name=task.pdf_name,
                    unique_name=unique_name,
                    page_num=page_num,
                    relevance_score=relevance_score,
                    passes_threshold=passes_threshold,
                    success=True,
                )

            except Exception as e:
                last_error = str(e)
                self.logger.warning(f"Exception for {unique_name} p{page_num} (attempt {attempt+1}): {e}")

            # Wait before retry
            if attempt < self.config.max_retries - 1:
                time.sleep(self.config.retry_delay * (attempt + 1))
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        return PageFilterResult(
            task_id=task.task_id,
            pdf_name=task.pdf_name,
            unique_name=unique_name,
            page_num=page_num,
            relevance_score=1,
            passes_threshold=False,
            success=False,
            error_message=last_error,
        )

    def gather_all_results(self, pdfs: List[Tuple[Path, int, str]]) -> Dict:
        """Gather results from all ranks and build manifest."""
        if self.rank != 0:
            return {}

        self.logger.info("Gathering results and building manifest...")

        # Build PDF info dict
        pdf_info = {}
        for pdf_path, page_count, unique_name in pdfs:
            pdf_info[unique_name] = {
                "pdf_path": str(pdf_path),
                "pdf_name": pdf_path.name,
                "unique_name": unique_name,
                "total_pages": page_count,
                "relevant_pages": [],
            }

        # Collect all results from checkpoint
        for unique_name, pages in self.checkpoint._results.items():
            if unique_name in pdf_info:
                for page_num, score in pages.items():
                    if score >= self.config.relevance_threshold:
                        pdf_info[unique_name]["relevant_pages"].append({
                            "page_num": int(page_num),
                            "relevance_score": score,
                        })

        # Sort relevant pages by page number
        for info in pdf_info.values():
            info["relevant_pages"].sort(key=lambda x: x["page_num"])

        # Calculate statistics
        total_pages_scanned = sum(len(self.checkpoint._results.get(unique_name, {})) for unique_name in pdf_info.keys())
        pages_passed = sum(len(info["relevant_pages"]) for info in pdf_info.values())
        pages_filtered = total_pages_scanned - pages_passed

        # Build manifest
        manifest = {
            "version": "1.0",
            "stage": "page_filter",
            "model": self.config.model_name,
            "threshold": self.config.relevance_threshold,
            "generated_at": datetime.now().isoformat(),
            "statistics": {
                "total_pdfs": len(pdfs),
                "total_pages_scanned": total_pages_scanned,
                "pages_passed": pages_passed,
                "pages_filtered": pages_filtered,
            },
            "pdfs": [info for info in pdf_info.values() if info["relevant_pages"]],
        }

        return manifest

    def save_manifest(self, manifest: Dict):
        """Save the filtered pages manifest."""
        if self.rank != 0:
            return

        self.manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2),
            encoding="utf-8"
        )
        self.logger.info(f"Manifest written to {self.manifest_path}")

    def run(self):
        """Execute the pipeline."""
        start_time = time.time()

        self.logger.info("=" * 70)
        self.logger.info("Stage 1: Distributed Page Filtering Pipeline")
        self.logger.info("=" * 70)
        self.logger.info(f"Rank: {self.rank}/{self.world_size}")
        self.logger.info(f"Input directories: {[str(d) for d in self.config.input_dirs]}")
        self.logger.info(f"Output directory: {self.output_dir}")
        self.logger.info(f"Model: {self.config.model_name}")
        self.logger.info(f"Relevance Threshold: {self.config.relevance_threshold}")
        self.logger.info(f"Resume: {self.config.resume}")
        self.logger.info(f"Using PyMuPDF: {USE_PYMUPDF}")
        self.logger.info("=" * 70)

        self.output_dir.mkdir(parents=True, exist_ok=True)

        pdfs = self.discover_pdfs()
        if not pdfs:
            self.logger.warning("No PDF files found. Exiting.")
            return

        my_tasks = self.build_task_list(pdfs)

        self.logger.info("Initializing model...")
        self.model = PageFilterModel(self.config, self.local_rank)
        self.model.initialize()

        processed = 0
        success_count = 0
        fail_count = 0
        passed_count = 0
        checkpoint_counter = 0

        for task in my_tasks:
            result = self.process_task(task)

            if result.error_message != "cached":
                self.checkpoint.mark_completed(
                    result.unique_name, result.page_num, result.relevance_score
                )

            if result.success:
                success_count += 1
                if result.passes_threshold:
                    passed_count += 1
            else:
                fail_count += 1

            processed += 1
            checkpoint_counter += 1

            if processed % 50 == 0:
                self.logger.info(
                    f"Progress: {processed}/{len(my_tasks)} tasks "
                    f"({success_count} OK, {fail_count} failed, {passed_count} passed threshold)"
                )

            if checkpoint_counter >= self.config.checkpoint_interval:
                self.checkpoint.save()
                checkpoint_counter = 0

        self.checkpoint.save()
        self.logger.info(
            f"Rank {self.rank} completed: {processed} tasks "
            f"({success_count} OK, {fail_count} failed, {passed_count} passed)"
        )

        barrier()

        if self.rank == 0:
            manifest = self.gather_all_results(pdfs)
            self.save_manifest(manifest)

        elapsed = time.time() - start_time
        elapsed_str = time.strftime("%H:%M:%S", time.gmtime(elapsed))

        self.logger.info("=" * 70)
        self.logger.info("Stage 1: Page Filtering Complete")
        self.logger.info("=" * 70)
        self.logger.info(f"Elapsed time: {elapsed_str}")
        self.logger.info(f"Tasks processed: {processed}")
        self.logger.info(f"Success: {success_count}")
        self.logger.info(f"Failed: {fail_count}")
        self.logger.info(f"Passed threshold: {passed_count}")
        self.logger.info("=" * 70)


def main():
    parser = argparse.ArgumentParser(
        description="Stage 1: Distributed Page Filtering for Financial QA Pipeline"
    )
    parser.add_argument(
        "--input_dir",
        type=str,
        nargs="+",
        required=True,
        help="Input directory(ies) containing PDFs",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Output directory for filtered_pages.json",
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
        "--checkpoint_interval",
        type=int,
        default=50,
        help="Save checkpoint every N pages (default: 50)",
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
        "--no_resume",
        action="store_true",
        help="Disable resume from checkpoint",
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
        help="Debug: process only first N pages per PDF",
    )

    args = parser.parse_args()

    rank, world_size, local_rank = setup_distributed()

    output_dir = Path(args.output_dir)
    logger = setup_logging(output_dir, rank)

    input_dirs = [Path(d) for d in args.input_dir]
    for d in input_dirs:
        if not d.exists():
            logger.error(f"Input directory does not exist: {d}")
            sys.exit(1)

    config = PageFilterConfig(
        input_dirs=input_dirs,
        output_dir=output_dir,
        model_name=args.model_name,
        dpi=args.dpi,
        max_retries=args.max_retries,
        checkpoint_interval=args.checkpoint_interval,
        torch_dtype=args.torch_dtype,
        attn_implementation=args.attn_implementation,
        resume=not args.no_resume,
        relevance_threshold=args.threshold,
        max_pages=args.max_pages,
    )

    try:
        pipeline = DistributedPageFilterPipeline(config, rank, world_size, local_rank)
        pipeline.run()
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
