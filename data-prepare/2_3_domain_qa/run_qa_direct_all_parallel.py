#!/usr/bin/env python
"""
Stage 2 (Direct): Parallel QA Generation for All Subfolders - 8 GPU Full Utilization

Processes pages in parallel using all 8 GPUs simultaneously.
Each GPU runs an independent model copy and processes different pages.

Features:
- 8 GPU parallel processing (8 pages at a time)
- Each GPU has its own model copy
- True 8x speedup compared to sequential processing
- Checkpoint/resume support

Usage:
    python run_qa_direct_all_parallel.py \
        --stage1_output_dir /path/to/stage1_output \
        --output_dir /path/to/final_output \
        --num_gpus 8

For ABCI:
    bash script/run_qa_direct_all_parallel.sh /stage1_output /final_output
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
from multiprocessing import Process, Queue, Manager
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

def setup_logger(rank: int = 0):
    """Setup logger for each process."""
    logging.basicConfig(
        level=logging.INFO,
        format=f"%(asctime)s - GPU{rank} - %(levelname)s - %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
        ],
    )
    return logging.getLogger(__name__)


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
class QADirectParallelConfig:
    """Configuration for parallel QA generation."""
    stage1_output_dir: Path
    output_dir: Path
    model_name: str = "Qwen/Qwen3-VL-32B-Thinking"
    dpi: int = 150
    max_retries: int = 1
    max_new_tokens: int = 8192
    torch_dtype: str = "bfloat16"
    attn_implementation: str = "flash_attention_2"
    num_gpus: int = 8
    gpus_per_worker: int = 2  # 32B model needs 2 GPUs per worker
    skip_empty: bool = True
    checkpoint_interval: int = 10
    min_relevance_score: int = 3  # Minimum relevance score to process (1-5)
    exclude_subfolders: Optional[List[str]] = None  # Subfolders to exclude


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
            return None


# =============================================================================
# JSON Parsing
# =============================================================================

def parse_qa_pairs_json(text: str) -> List[Dict]:
    """Parse QA pairs from model output."""
    if '</think>' in text:
        text = text.split('</think>')[-1].strip()

    json_match = re.search(r'```(?:json)?\s*([\s\S]*?)\s*```', text)
    if json_match:
        json_str = json_match.group(1)
    else:
        json_match = re.search(r'\{[\s\S]*"qa_pairs"[\s\S]*\}', text)
        if json_match:
            json_str = json_match.group(0)
        else:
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
    except json.JSONDecodeError:
        return []


# =============================================================================
# GPU Worker Process
# =============================================================================

def gpu_worker(
    worker_id: int,
    gpu_ids: List[int],
    task_queue: Queue,
    result_queue: Queue,
    config_dict: dict,
):
    """Worker process that runs on specific GPU(s)."""
    logger = setup_logger(worker_id)

    # Set GPUs for this worker
    gpu_str = ",".join(str(g) for g in gpu_ids)
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu_str

    logger.info(f"Worker {worker_id} started on GPU(s) {gpu_ids}")

    # Initialize model on this GPU
    from transformers import AutoProcessor, AutoModelForVision2Seq

    model_name = config_dict["model_name"]
    torch_dtype = getattr(torch, config_dict["torch_dtype"])

    logger.info(f"Loading model {model_name}...")

    try:
        # Use device_map="auto" to distribute across available GPUs for this worker
        model = AutoModelForVision2Seq.from_pretrained(
            model_name,
            trust_remote_code=True,
            torch_dtype=torch_dtype,
            device_map="auto",
            attn_implementation=config_dict["attn_implementation"],
        )
        processor = AutoProcessor.from_pretrained(
            model_name,
            trust_remote_code=True,
        )
        logger.info(f"Model loaded successfully on worker {worker_id} (GPUs: {gpu_ids})")
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        result_queue.put({"worker_id": worker_id, "status": "init_failed", "error": str(e)})
        return

    # Signal ready
    result_queue.put({"worker_id": worker_id, "status": "ready"})

    renderer = StreamingPDFRenderer(config_dict["dpi"])

    # Process tasks
    while True:
        try:
            task = task_queue.get(timeout=60)
        except:
            # Timeout - check if we should exit
            continue

        if task is None:  # Poison pill
            logger.info(f"Worker {worker_id} shutting down")
            break

        pdf_path = Path(task["pdf_path"])
        page_num = task["page_num"]
        pdf_name = task["pdf_name"]
        unique_name = task["unique_name"]
        total_pages = task["total_pages"]
        relevance_score = task["relevance_score"]
        subfolder_name = task["subfolder_name"]
        output_dir = Path(task["output_dir"])

        logger.info(f"Processing {pdf_name} page {page_num}")

        # Render page
        pil_image = renderer.render_page(pdf_path, page_num)
        if pil_image is None:
            result_queue.put({
                "worker_id": worker_id,
                "status": "failed",
                "pdf_name": pdf_name,
                "page_num": page_num,
                "error": "Render Error",
            })
            continue

        # Generate QA pairs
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

            text_prompt = processor.apply_chat_template(
                conversation,
                add_generation_prompt=True,
            )

            inputs = processor(
                text=[text_prompt],
                images=[pil_image],
                padding=True,
                return_tensors="pt",
            )
            inputs = inputs.to("cuda:0")

            with torch.inference_mode():
                output_ids = model.generate(
                    **inputs,
                    max_new_tokens=config_dict["max_new_tokens"],
                    do_sample=True,
                    temperature=0.3,
                    top_p=0.95,
                )

            generated_ids = output_ids[0][inputs["input_ids"].shape[1]:]
            output_text = processor.decode(
                generated_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=True,
            )

            del inputs, output_ids, generated_ids
            torch.cuda.empty_cache()

            qa_pairs = parse_qa_pairs_json(output_text)

            pil_image.close()

            if not qa_pairs:
                result_queue.put({
                    "worker_id": worker_id,
                    "status": "failed",
                    "pdf_name": pdf_name,
                    "page_num": page_num,
                    "error": "No QA pairs generated",
                })
                continue

            # Write output
            pdf_output_dir = output_dir / subfolder_name / unique_name
            pdf_output_dir.mkdir(parents=True, exist_ok=True)

            output_file = pdf_output_dir / f"page_{page_num:04d}.json"
            data = {
                "source_pdf": pdf_name,
                "unique_name": unique_name,
                "page_num": page_num,
                "total_pages": total_pages,
                "relevance_score": relevance_score,
                "qa_pairs": qa_pairs,
                "metadata": {
                    "model": config_dict["model_name"],
                    "generated_at": datetime.now().isoformat(),
                    "success": True,
                    "pipeline": "qa-direct-parallel",
                    "method": "direct_qa_generation",
                    "worker_id": worker_id,
                    "subfolder": subfolder_name,
                }
            }
            output_file.write_text(
                json.dumps(data, ensure_ascii=False, indent=2),
                encoding="utf-8"
            )

            result_queue.put({
                "worker_id": worker_id,
                "status": "success",
                "pdf_name": pdf_name,
                "page_num": page_num,
                "num_qa_pairs": len(qa_pairs),
            })

            logger.info(f"Completed {pdf_name} page {page_num}: {len(qa_pairs)} QA pairs")

        except torch.cuda.OutOfMemoryError as e:
            pil_image.close()
            gc.collect()
            torch.cuda.empty_cache()
            result_queue.put({
                "worker_id": worker_id,
                "status": "failed",
                "pdf_name": pdf_name,
                "page_num": page_num,
                "error": f"OOM: {e}",
            })
        except Exception as e:
            pil_image.close()
            result_queue.put({
                "worker_id": worker_id,
                "status": "failed",
                "pdf_name": pdf_name,
                "page_num": page_num,
                "error": str(e),
            })


# =============================================================================
# Subfolder Discovery
# =============================================================================

def find_manifests(
    stage1_output_dir: Path,
    skip_empty: bool = True,
    exclude_subfolders: Optional[List[str]] = None,
) -> List[Tuple[str, Path, int]]:
    """Find all filtered_pages.json manifests."""
    manifests = []
    exclude_set = set(exclude_subfolders or [])

    for manifest_path in sorted(stage1_output_dir.glob("*/filtered_pages.json")):
        subfolder_name = manifest_path.parent.name

        # Skip excluded subfolders
        if subfolder_name in exclude_set:
            logging.getLogger(__name__).info(f"Excluding subfolder: {subfolder_name}")
            continue

        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            pages_passed = manifest.get("statistics", {}).get("pages_passed", 0)

            if skip_empty and pages_passed == 0:
                continue

            manifests.append((subfolder_name, manifest_path, pages_passed))

        except Exception:
            continue

    return manifests


def collect_all_tasks(
    manifests: List[Tuple[str, Path, int]],
    output_dir: Path,
    min_relevance_score: int = 3,
) -> List[dict]:
    """Collect all tasks from all manifests, filtering by relevance score."""
    all_tasks = []

    for subfolder_name, manifest_path, _ in manifests:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        pdfs = manifest.get("pdfs", [])

        for pdf_info in pdfs:
            pdf_name = pdf_info["pdf_name"]
            unique_name = pdf_info["unique_name"]
            pdf_path = pdf_info["pdf_path"]
            total_pages = pdf_info["total_pages"]
            relevant_pages = pdf_info.get("relevant_pages", [])

            for page_data in relevant_pages:
                score = page_data.get("relevance_score", 3)
                # Filter by minimum relevance score
                if score < min_relevance_score:
                    continue

                all_tasks.append({
                    "subfolder_name": subfolder_name,
                    "pdf_name": pdf_name,
                    "unique_name": unique_name,
                    "pdf_path": pdf_path,
                    "total_pages": total_pages,
                    "page_num": page_data["page_num"],
                    "relevance_score": score,
                    "output_dir": str(output_dir),
                })

    return all_tasks


# =============================================================================
# Checkpoint Manager
# =============================================================================

class CheckpointManager:
    """Manages checkpoint for parallel processing."""

    def __init__(self, checkpoint_path: Path):
        self.checkpoint_path = checkpoint_path
        self._completed: set = set()
        self._failed: dict = {}
        self._load()

    def _load(self):
        if self.checkpoint_path.exists():
            try:
                data = json.loads(self.checkpoint_path.read_text(encoding="utf-8"))
                self._completed = set(tuple(x) for x in data.get("completed_pages", []))
                self._failed = data.get("failed_pages", {})
            except Exception:
                self._completed = set()
                self._failed = {}

    def save(self):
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
        return (pdf_name, page_num) in self._completed

    def mark_completed(self, pdf_name: str, page_num: int):
        self._completed.add((pdf_name, page_num))

    def mark_failed(self, pdf_name: str, page_num: int, error: str):
        self._failed[f"{pdf_name}:{page_num}"] = error


# =============================================================================
# Main Pipeline
# =============================================================================

def run_parallel_processing(config: QADirectParallelConfig):
    """Run parallel QA generation using all GPUs."""
    logger = setup_logger(0)
    start_time = time.time()

    num_workers = config.num_gpus // config.gpus_per_worker

    logger.info("=" * 70)
    logger.info("Stage 2 (Direct): Parallel QA Generation - Full GPU Utilization")
    logger.info("=" * 70)
    logger.info(f"Stage 1 Output Dir: {config.stage1_output_dir}")
    logger.info(f"Output Dir: {config.output_dir}")
    logger.info(f"Model: {config.model_name}")
    logger.info(f"Num GPUs: {config.num_gpus}")
    logger.info(f"GPUs per worker: {config.gpus_per_worker}")
    logger.info(f"Num workers: {num_workers} (parallel pages)")
    logger.info(f"Pipeline: Direct Q+A (parallel, no voting)")
    if config.exclude_subfolders:
        logger.info(f"Exclude subfolders: {', '.join(config.exclude_subfolders)}")
    logger.info("=" * 70)

    # Find all manifests
    manifests = find_manifests(
        config.stage1_output_dir,
        config.skip_empty,
        config.exclude_subfolders,
    )

    if not manifests:
        logger.error("No manifests found to process")
        sys.exit(1)

    logger.info(f"Found {len(manifests)} subfolders to process")

    # Collect all tasks with relevance score filter
    all_tasks = collect_all_tasks(manifests, config.output_dir, config.min_relevance_score)
    logger.info(f"Total tasks: {len(all_tasks)} (min_relevance_score >= {config.min_relevance_score})")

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

    # Create queues
    task_queue = Queue()
    result_queue = Queue()

    # Config dict for workers
    config_dict = {
        "model_name": config.model_name,
        "torch_dtype": config.torch_dtype,
        "attn_implementation": config.attn_implementation,
        "max_new_tokens": config.max_new_tokens,
        "dpi": config.dpi,
    }

    # Start worker processes - each worker gets gpus_per_worker GPUs
    workers = []
    for worker_id in range(num_workers):
        # Assign GPUs to this worker
        start_gpu = worker_id * config.gpus_per_worker
        gpu_ids = list(range(start_gpu, start_gpu + config.gpus_per_worker))

        p = Process(
            target=gpu_worker,
            args=(worker_id, gpu_ids, task_queue, result_queue, config_dict),
        )
        p.start()
        workers.append(p)

    # Wait for all workers to initialize
    ready_count = 0
    failed_workers = []
    logger.info("Waiting for workers to initialize...")

    while ready_count < num_workers:
        result = result_queue.get()
        if result["status"] == "ready":
            ready_count += 1
            logger.info(f"Worker {result['worker_id']} ready ({ready_count}/{num_workers})")
        elif result["status"] == "init_failed":
            failed_workers.append(result["worker_id"])
            ready_count += 1
            logger.error(f"Worker {result['worker_id']} failed to initialize: {result['error']}")

    if len(failed_workers) == num_workers:
        logger.error("All workers failed to initialize!")
        for p in workers:
            p.terminate()
        sys.exit(1)

    active_workers = num_workers - len(failed_workers)
    logger.info(f"All workers ready. Active workers: {active_workers} ({active_workers * config.gpus_per_worker} GPUs)")

    # Add tasks to queue
    for task in pending_tasks:
        task_queue.put(task)

    # Add poison pills (one per worker)
    for _ in range(num_workers):
        task_queue.put(None)

    # Process results
    success_count = 0
    fail_count = 0
    total_questions = 0
    processed = 0

    while processed < len(pending_tasks):
        result = result_queue.get()

        if result["status"] == "success":
            checkpoint.mark_completed(result["pdf_name"], result["page_num"])
            success_count += 1
            total_questions += result["num_qa_pairs"]
        elif result["status"] == "failed":
            checkpoint.mark_failed(result["pdf_name"], result["page_num"], result["error"])
            fail_count += 1
        else:
            continue  # Skip init messages

        processed += 1

        if processed % config.checkpoint_interval == 0:
            checkpoint.save()
            elapsed = time.time() - start_time
            rate = processed / elapsed if elapsed > 0 else 0
            logger.info(f"Progress: {processed}/{len(pending_tasks)} ({rate:.2f} pages/sec)")

    # Wait for workers to finish
    for p in workers:
        p.join(timeout=30)
        if p.is_alive():
            p.terminate()

    # Final checkpoint save
    checkpoint.save()

    elapsed = time.time() - start_time
    elapsed_str = time.strftime("%H:%M:%S", time.gmtime(elapsed))
    rate = len(pending_tasks) / elapsed if elapsed > 0 else 0

    # Write summary
    summary_file = config.output_dir / "overall_summary.json"
    summary_data = {
        "stage1_output_dir": str(config.stage1_output_dir),
        "output_dir": str(config.output_dir),
        "model": config.model_name,
        "num_gpus": config.num_gpus,
        "generated_at": datetime.now().isoformat(),
        "pipeline": "qa-direct-parallel",
        "statistics": {
            "total_tasks": len(all_tasks),
            "processed": processed,
            "success": success_count,
            "failed": fail_count,
            "total_questions": total_questions,
            "elapsed_seconds": elapsed,
            "pages_per_second": rate,
        },
    }
    summary_file.write_text(
        json.dumps(summary_data, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    logger.info("")
    logger.info("=" * 70)
    logger.info("Stage 2 (Direct Parallel): Complete")
    logger.info("=" * 70)
    logger.info(f"Total elapsed time: {elapsed_str}")
    logger.info(f"Processed: {processed}")
    logger.info(f"Success: {success_count}")
    logger.info(f"Failed: {fail_count}")
    logger.info(f"Total QA pairs: {total_questions}")
    logger.info(f"Processing rate: {rate:.2f} pages/sec")
    logger.info(f"Output directory: {config.output_dir}")
    logger.info("=" * 70)


def main():
    parser = argparse.ArgumentParser(
        description="Stage 2 (Direct): Parallel QA Generation - 8 GPU Full Utilization"
    )
    parser.add_argument(
        "--stage1_output_dir",
        type=str,
        required=True,
        help="Path to Stage 1 output directory",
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
        help="Model name",
    )
    parser.add_argument(
        "--num_gpus",
        type=int,
        default=8,
        help="Number of GPUs to use (default: 8)",
    )
    parser.add_argument(
        "--gpus_per_worker",
        type=int,
        default=2,
        help="GPUs per worker - 32B model needs 2, smaller models can use 1 (default: 2)",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=150,
        help="DPI for PDF rendering",
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=8192,
        help="Maximum new tokens",
    )
    parser.add_argument(
        "--torch_dtype",
        type=str,
        default="bfloat16",
        choices=["float16", "bfloat16"],
        help="Torch dtype",
    )
    parser.add_argument(
        "--attn_implementation",
        type=str,
        default="flash_attention_2",
        choices=["eager", "flash_attention_2", "sdpa"],
        help="Attention implementation",
    )
    parser.add_argument(
        "--checkpoint_interval",
        type=int,
        default=10,
        help="Save checkpoint every N tasks",
    )
    parser.add_argument(
        "--no_skip_empty",
        action="store_true",
        help="Do not skip empty subfolders",
    )
    parser.add_argument(
        "--min_relevance_score",
        type=int,
        default=3,
        choices=[1, 2, 3, 4, 5],
        help="Minimum relevance score to process (1-5, default: 3). Use 5 for highest quality pages only.",
    )
    parser.add_argument(
        "--exclude_subfolders",
        type=str,
        default="",
        help="Pipe-separated list of subfolder names to exclude (use | not ,)",
    )

    args = parser.parse_args()

    # Parse exclude_subfolders (use | as separator to avoid qsub -v conflict)
    exclude_list = [
        s.strip() for s in args.exclude_subfolders.split("|") if s.strip()
    ] if args.exclude_subfolders else None

    config = QADirectParallelConfig(
        stage1_output_dir=Path(args.stage1_output_dir),
        output_dir=Path(args.output_dir),
        model_name=args.model_name,
        num_gpus=args.num_gpus,
        gpus_per_worker=args.gpus_per_worker,
        dpi=args.dpi,
        max_new_tokens=args.max_new_tokens,
        torch_dtype=args.torch_dtype,
        attn_implementation=args.attn_implementation,
        checkpoint_interval=args.checkpoint_interval,
        skip_empty=not args.no_skip_empty,
        min_relevance_score=args.min_relevance_score,
        exclude_subfolders=exclude_list,
    )

    run_parallel_processing(config)


if __name__ == "__main__":
    main()
