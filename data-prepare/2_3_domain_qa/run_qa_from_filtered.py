#!/usr/bin/env python
"""
Stage 2: QA Generation from Filtered Pages

Generates high-quality financial QA pairs using Qwen/Qwen3-VL-32B-Thinking
from pages pre-filtered by Stage 1 (run_page_filter.py).

Features:
- Reads filtered_pages.json manifest from Stage 1
- Skips domain validation (already done)
- Question generation with financial domain expertise
- 8-iteration answer generation with Jaccard voting
- Multi-process with 1 GPU per process (H200: 32B fits on 1 GPU)
- Checkpoint/resume support

Input: filtered_pages.json manifest from Stage 1
Output: Per-page JSON files with QA pairs

Usage:
    torchrun --nproc_per_node=8 run_qa_from_filtered.py \
        --input_manifest /path/to/filtered_pages.json \
        --output_dir /path/to/output

Note: Uses 8 processes (nproc_per_node=8) with H200 GPUs where
32B model fits on 1 GPU. Tasks are distributed across processes.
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
# Distributed utilities (minimal for single process)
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


def setup_distributed():
    """Initialize distributed processing if available."""
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))

        num_gpus = torch.cuda.device_count()
        if num_gpus == 0:
            raise RuntimeError("No CUDA devices available")

        actual_device = local_rank % num_gpus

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

    log_file = log_dir / f"qa_from_filtered_rank{rank}.log"

    root_logger = logging.getLogger()
    for handler in root_logger.handlers[:]:
        root_logger.removeHandler(handler)

    handlers = [
        logging.FileHandler(log_file, encoding="utf-8"),
    ]
    if rank == 0:
        handlers.append(logging.StreamHandler(sys.stdout))

    logging.basicConfig(
        level=logging.INFO,
        format=f"%(asctime)s - [Rank {rank}] - %(levelname)s - %(message)s",
        handlers=handlers,
    )
    return logging.getLogger(__name__)


# =============================================================================
# Jaccard Similarity Utilities
# =============================================================================

def tokenize(text: str) -> set:
    """Tokenize text into a set of words/tokens for Jaccard calculation."""
    text = text.lower()
    tokens = re.findall(r'\b\w+\b', text)
    return set(tokens)


def jaccard_similarity(text1: str, text2: str) -> float:
    """Calculate Jaccard similarity coefficient between two texts."""
    set1 = tokenize(text1)
    set2 = tokenize(text2)

    if not set1 and not set2:
        return 1.0
    if not set1 or not set2:
        return 0.0

    intersection = len(set1 & set2)
    union = len(set1 | set2)

    return intersection / union if union > 0 else 0.0


def calculate_jaccard_matrix(answers: List[str]) -> List[List[float]]:
    """Calculate pairwise Jaccard similarity matrix for all answers."""
    n = len(answers)
    matrix = [[0.0] * n for _ in range(n)]

    for i in range(n):
        for j in range(n):
            if i == j:
                matrix[i][j] = 1.0
            elif i < j:
                sim = jaccard_similarity(answers[i], answers[j])
                matrix[i][j] = sim
                matrix[j][i] = sim

    return matrix


def majority_vote_correct_answer(
    answers: List[str],
    jaccard_matrix: List[List[float]],
    similarity_threshold: float = 0.5
) -> Tuple[int, str, List[str], Dict]:
    """Determine the correct answer using majority voting based on Jaccard similarity."""
    n = len(answers)
    if n == 0:
        return -1, "", [], {}
    if n == 1:
        return 0, answers[0], [], {"method": "single_answer"}

    similarity_counts = []
    avg_similarities = []

    for i in range(n):
        similar_count = sum(
            1 for j in range(n)
            if i != j and jaccard_matrix[i][j] >= similarity_threshold
        )
        similarity_counts.append(similar_count)

        other_sims = [jaccard_matrix[i][j] for j in range(n) if i != j]
        avg_sim = sum(other_sims) / len(other_sims) if other_sims else 0.0
        avg_similarities.append(avg_sim)

    max_similar_count = max(similarity_counts)
    candidates = [i for i in range(n) if similarity_counts[i] == max_similar_count]

    if len(candidates) > 1:
        best_idx = max(candidates, key=lambda i: avg_similarities[i])
    else:
        best_idx = candidates[0]

    correct_answer = answers[best_idx]

    incorrect_answers = []
    seen_incorrect = set()

    for i, ans in enumerate(answers):
        if i != best_idx:
            if jaccard_matrix[best_idx][i] < similarity_threshold:
                ans_normalized = " ".join(ans.split())
                if ans_normalized not in seen_incorrect:
                    incorrect_answers.append(ans)
                    seen_incorrect.add(ans_normalized)

    voting_details = {
        "method": "majority_voting",
        "correct_index": best_idx,
        "similarity_threshold": similarity_threshold,
        "similarity_counts": similarity_counts,
        "avg_similarities": [round(s, 4) for s in avg_similarities],
        "num_candidates": len(candidates),
        "total_iterations": n,
    }

    return best_idx, correct_answer, incorrect_answers, voting_details


# =============================================================================
# Financial Domain QA Prompts
# =============================================================================

QUESTION_GENERATION_SYSTEM_PROMPT = """You are an expert in financial and economic education.
Based on the attached document, create 3-5 questions that meet the following requirements.

**Document Types:**
Financial statements, earnings reports, economic reports, news articles, etc. (1 page)

**Question Design Principles:**

Purpose:
1. Document Comprehension: Ability to accurately extract necessary information from financial documents
2. Financial Knowledge Acquisition: Learn financial/economic concepts through problem-solving
3. Reasoning & Calculation: Ability to derive answers by combining multiple pieces of information

**Difficulty Distribution:**
- Easy: 1-2 questions (numeric extraction, ≤2 steps of reasoning)
- Medium: 1-2 questions (≥3 steps of calculation, basic financial formula application)
- Hard: 0-1 questions (~8 steps of reasoning, 10+ variables, complex financial concepts)

**Question Types:**

Type A: Numeric Extraction & Comprehension (Easy)
- Accurately read specific numbers or facts from the document
- Test understanding of financial terminology

Type B: Rate of Change & Comparison (Medium)
- Calculate year-over-year changes, growth rates, composition ratios
- Compare and analyze multiple values

Type C: Financial Formula Application (Medium-Hard)
- Calculate ROE, WACC, PER, dividend yield, etc.
- Analysis based on financial theory

Type D: Complex Reasoning (Hard)
- Multi-step calculations and reasoning
- Derive information not directly stated in the document

**Output Format:**
Output in the following JSON format only. No additional explanations needed.
IMPORTANT: Only generate questions. Do NOT generate answers.

```json
{
  "questions": [
    {
      "question": "Clear, unambiguous question text. Must specify answer format, units, and decimal places if applicable.",
      "question_type": "Type_A/Type_B/Type_C/Type_D",
      "difficulty": "easy/medium/hard"
    }
  ]
}
```

**Critical Rules:**
- Do NOT generate answers - only questions
- Do not generate questions that cannot be answered from the document
- Return an empty list if the image contains no financial/economic content
- All output must be in Japanese"""

QUESTION_GENERATION_USER_PROMPT = """Analyze the attached financial document and create 3-5 questions following the specified format.

Requirements:
1. Include a mix of difficulty levels (Easy, Medium, Hard)
2. Cover different question types (Type A, B, C, D) as appropriate
3. All questions must be answerable from the document content only
4. Output in JSON format
5. Do NOT include answers - generate questions only

Generate questions now."""

ANSWER_GENERATION_SYSTEM_PROMPT = """You are an expert assistant specializing in finance and accounting.
You will be given a financial document image and a question.

Task:
Generate a precise, structured answer to the given question.

**CRITICAL - Answer Format Rules:**
- The "answer" field must be CONCISE and PRECISE
- Follow the exact format specified in the question (units, decimal places, etc.)
- For numerical answers: include the correct unit and decimal places as requested
- For non-numerical answers: use short, direct phrases

**Output Format:**
Output in the following JSON format only. No additional explanations needed.

```json
{
  "answer": "Concise answer with correct format/unit as specified in the question",
  "reasoning": "Step-by-step calculation or reasoning process showing how the answer was derived",
  "explanation": "Brief supplementary explanation or context for the answer"
}
```

**Mandatory Rules:**
- "answer" must match the format requested in the question (units, decimal places)
- Hallucination (fabricating information) is strictly prohibited
- Show detailed calculation steps in "reasoning" for numerical questions
- When citing numerical data, ensure accuracy
- All output must be in Japanese"""


# =============================================================================
# Data Classes
# =============================================================================

@dataclass
class QAFromFilteredConfig:
    """Configuration for QA generation from filtered pages."""
    input_manifest: Path
    output_dir: Path
    model_name: str = "Qwen/Qwen3-VL-32B-Thinking"
    dpi: int = 150
    max_retries: int = 3
    retry_delay: float = 2.0
    max_new_tokens: int = 4096
    checkpoint_interval: int = 10
    torch_dtype: str = "auto"
    device_map: str = "auto"
    attn_implementation: str = "eager"
    low_cpu_mem_usage: bool = True
    resume: bool = True
    num_answer_iterations: int = 6
    similarity_threshold: float = 0.5


@dataclass
class PageTask:
    """Represents a single page task from filtered manifest."""
    task_id: int
    pdf_path: Path
    pdf_name: str
    unique_name: str
    page_num: int
    total_pages: int
    relevance_score: int


@dataclass
class PageResult:
    """Result of QA generation for a single page."""
    task_id: int
    pdf_name: str
    unique_name: str
    page_num: int
    qa_pairs: List[Dict]
    success: bool
    question_count: int = 0
    error_message: Optional[str] = None
    relevance_score: int = 0


# =============================================================================
# Checkpoint Manager
# =============================================================================

class QACheckpointManager:
    """Manages checkpoint for QA generation pipeline."""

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

    def is_completed(self, unique_name: str, page_num: int) -> bool:
        """Check if a page was already processed."""
        return (unique_name, page_num) in self._completed

    def mark_completed(self, unique_name: str, page_num: int, success: bool, error: Optional[str] = None):
        """Mark a page as completed."""
        self._completed.add((unique_name, page_num))
        if not success:
            self._failed[f"{unique_name}:{page_num}"] = error or "Unknown error"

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

class QAGenerationModel:
    """Wrapper for Qwen3-VL-32B for QA generation."""

    def __init__(self, config: QAFromFilteredConfig, local_rank: int):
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

        num_gpus = torch.cuda.device_count()
        logger.info(f"Available GPUs: {num_gpus}")

        # Determine torch dtype
        if self.config.torch_dtype == "auto":
            torch_dtype = "auto"
        elif self.config.torch_dtype == "float16":
            torch_dtype = torch.float16
        elif self.config.torch_dtype == "bfloat16":
            torch_dtype = torch.bfloat16
        else:
            torch_dtype = torch.float32

        # H200: 32B model fits on 1 GPU, assign each process to its own GPU
        device_map = {"": f"cuda:{self.local_rank}"}
        logger.info(f"Using device_map for GPU {self.local_rank}")

        model_name_lower = self.config.model_name.lower()
        is_qwen3 = "qwen3" in model_name_lower
        model_loaded = False
        last_error = None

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
                last_error = e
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
                    last_error = e2

        # Fallback to Qwen2-VL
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
                last_error = e

        if not model_loaded:
            error_msg = f"Failed to load model {self.config.model_name}"
            if last_error:
                error_msg += f": {last_error}"
            raise RuntimeError(error_msg)

        self.processor = AutoProcessor.from_pretrained(
            self.config.model_name,
            trust_remote_code=True,
        )

        logger.info(f"Model loaded, dtype: {self.model.dtype}")
        self._initialized = True

    def generate_questions(self, pil_image: Image.Image) -> Tuple[bool, List[Dict], Optional[str]]:
        """Generate financial domain questions from document image."""
        if not self._initialized:
            self.initialize()

        try:
            conversation = [
                {
                    "role": "system",
                    "content": [{"type": "text", "text": QUESTION_GENERATION_SYSTEM_PROMPT}],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": pil_image},
                        {"type": "text", "text": QUESTION_GENERATION_USER_PROMPT},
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

            questions = parse_questions_json(output_text)
            return True, questions, None

        except torch.cuda.OutOfMemoryError as e:
            gc.collect()
            torch.cuda.empty_cache()
            return False, [], f"OOM: {e}"
        except Exception as e:
            return False, [], str(e)

    def generate_answer(
        self, pil_image: Image.Image, question: str, temperature: float = 0.7
    ) -> Tuple[bool, Dict[str, str], Optional[str]]:
        """Generate a structured answer for a question."""
        if not self._initialized:
            self.initialize()

        try:
            answer_user_prompt = f"""以下の質問に対して、文書に基づいた専門的な回答を生成してください。

質問: {question}

回答はJSON形式で出力してください。"""

            conversation = [
                {
                    "role": "system",
                    "content": [{"type": "text", "text": ANSWER_GENERATION_SYSTEM_PROMPT}],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": pil_image},
                        {"type": "text", "text": answer_user_prompt},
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
                    temperature=temperature,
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

            answer = parse_answer_json(output_text)
            return True, answer, None

        except torch.cuda.OutOfMemoryError as e:
            gc.collect()
            torch.cuda.empty_cache()
            return False, {}, f"OOM: {e}"
        except Exception as e:
            return False, {}, str(e)


# =============================================================================
# JSON Parsing
# =============================================================================

def parse_questions_json(text: str) -> List[Dict]:
    """Parse questions from model output."""
    # Handle Thinking model format
    if '</think>' in text:
        text = text.split('</think>')[-1].strip()

    json_match = re.search(r'```(?:json)?\s*([\s\S]*?)\s*```', text)
    if json_match:
        json_str = json_match.group(1)
    else:
        json_match = re.search(r'\{[\s\S]*"questions"[\s\S]*\}', text)
        if json_match:
            json_str = json_match.group(0)
        else:
            logging.warning("No JSON found in question output")
            return []

    try:
        data = json.loads(json_str)
        questions = data.get("questions", [])

        validated_questions = []
        for q in questions:
            if isinstance(q, dict) and "question" in q:
                validated_questions.append({
                    "question": str(q["question"]),
                    "question_type": q.get("question_type", "Type_A"),
                    "difficulty": q.get("difficulty", "medium"),
                })
        return validated_questions
    except json.JSONDecodeError as e:
        logging.warning(f"Failed to parse questions JSON: {e}")
        return []


def parse_answer_json(text: str) -> Dict[str, str]:
    """Parse structured answer from model output."""
    # Handle Thinking model format
    if '</think>' in text:
        text = text.split('</think>')[-1].strip()

    json_match = re.search(r'```(?:json)?\s*([\s\S]*?)\s*```', text)
    if json_match:
        json_str = json_match.group(1)
    else:
        json_match = re.search(r'\{[\s\S]*"answer"[\s\S]*\}', text)
        if json_match:
            json_str = json_match.group(0)
        else:
            logging.warning("No JSON found in answer output, using raw text")
            return {
                "answer": text.strip()[:100],
                "reasoning": "",
                "explanation": text.strip()
            }

    try:
        data = json.loads(json_str)
        return {
            "answer": str(data.get("answer", "")),
            "reasoning": str(data.get("reasoning", "")),
            "explanation": str(data.get("explanation", ""))
        }
    except json.JSONDecodeError as e:
        logging.warning(f"Failed to parse answer JSON: {e}")
        return {
            "answer": text.strip()[:100],
            "reasoning": "",
            "explanation": text.strip()
        }


# =============================================================================
# Main Pipeline
# =============================================================================

class QAFromFilteredPipeline:
    """Main pipeline for QA generation from filtered pages."""

    def __init__(self, config: QAFromFilteredConfig, rank: int, world_size: int, local_rank: int):
        self.config = config
        self.rank = rank
        self.world_size = world_size
        self.local_rank = local_rank
        self.logger = logging.getLogger(__name__)

        # Setup paths
        self.output_dir = config.output_dir
        self.temp_dir = self.output_dir / ".temp"
        self.checkpoint_path = self.output_dir / ".checkpoint_stage2.json"

        # Components
        self.renderer = StreamingPDFRenderer(config.dpi)
        self.checkpoint = QACheckpointManager(self.checkpoint_path, rank)
        self.model: Optional[QAGenerationModel] = None

    def load_manifest(self) -> List[PageTask]:
        """Load filtered pages manifest and build task list."""
        self.logger.info(f"Loading manifest from {self.config.input_manifest}")

        manifest = json.loads(self.config.input_manifest.read_text(encoding="utf-8"))

        self.logger.info(f"Manifest version: {manifest.get('version', 'unknown')}")
        self.logger.info(f"Stage 1 model: {manifest.get('model', 'unknown')}")
        self.logger.info(f"Stage 1 threshold: {manifest.get('threshold', 'unknown')}")
        stats = manifest.get("statistics", {})
        self.logger.info(f"Total PDFs: {stats.get('total_pdfs', 0)}")
        self.logger.info(f"Pages passed: {stats.get('pages_passed', 0)}")

        tasks = []
        task_id = 0

        for pdf_info in manifest.get("pdfs", []):
            pdf_path = Path(pdf_info["pdf_path"])
            pdf_name = pdf_info["pdf_name"]
            unique_name = pdf_info["unique_name"]
            total_pages = pdf_info["total_pages"]

            for page_data in pdf_info.get("relevant_pages", []):
                page_num = page_data["page_num"]
                relevance_score = page_data.get("relevance_score", 3)

                task = PageTask(
                    task_id=task_id,
                    pdf_path=pdf_path,
                    pdf_name=pdf_name,
                    unique_name=unique_name,
                    page_num=page_num,
                    total_pages=total_pages,
                    relevance_score=relevance_score,
                )
                tasks.append(task)
                task_id += 1

        self.logger.info(f"Loaded {len(tasks)} page tasks from manifest")

        # Filter tasks for this rank
        my_tasks = [t for t in tasks if t.task_id % self.world_size == self.rank]
        self.logger.info(f"Tasks for rank {self.rank}: {len(my_tasks)}")

        return my_tasks

    def process_task(self, task: PageTask) -> PageResult:
        """Process a single page task with question generation and voting."""
        unique_name = task.unique_name
        page_num = task.page_num

        # Check if already completed
        if self.config.resume and self.checkpoint.is_completed(unique_name, page_num):
            return PageResult(
                task_id=task.task_id,
                pdf_name=task.pdf_name,
                unique_name=unique_name,
                page_num=page_num,
                qa_pairs=[],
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

                # Generate questions (no domain validation - already filtered)
                q_success, questions, q_error = self.model.generate_questions(pil_image)
                if not q_success or not questions:
                    last_error = f"Question generation failed: {q_error}"
                    pil_image.close()
                    continue

                # Process each question with voting
                qa_pairs = []

                for q_idx, question_data in enumerate(questions):
                    question = question_data["question"]

                    # Generate N answer iterations
                    answer_iterations = []
                    short_answers = []
                    for iter_idx in range(self.config.num_answer_iterations):
                        temperature = 0.5 + (iter_idx * 0.1)
                        temperature = min(temperature, 1.0)

                        a_success, answer_data, _ = self.model.generate_answer(
                            pil_image, question, temperature=temperature
                        )

                        if a_success and answer_data.get("answer"):
                            answer_iterations.append(answer_data)
                            short_answers.append(answer_data["answer"])

                    if len(answer_iterations) < 2:
                        continue

                    # Calculate Jaccard matrix on short answers
                    jaccard_matrix = calculate_jaccard_matrix(short_answers)

                    # Majority voting
                    correct_idx, correct_short, incorrect_shorts, voting_details = majority_vote_correct_answer(
                        short_answers,
                        jaccard_matrix,
                        similarity_threshold=self.config.similarity_threshold
                    )

                    correct_answer_data = answer_iterations[correct_idx]

                    qa_pair = {
                        "question": question,
                        "question_type": question_data.get("question_type", "Type_A"),
                        "difficulty": question_data.get("difficulty", "medium"),
                        "answer": correct_answer_data["answer"],
                        "reasoning": correct_answer_data["reasoning"],
                        "explanation": correct_answer_data["explanation"],
                        "correct_short_answer": correct_short,
                        "incorrect_short_answers": incorrect_shorts,
                        "answer_iterations": [
                            {
                                "answer": a["answer"],
                                "reasoning": a["reasoning"],
                                "explanation": a["explanation"]
                            }
                            for a in answer_iterations
                        ],
                        "jaccard_matrix": [[round(v, 4) for v in row] for row in jaccard_matrix],
                        "voting_details": voting_details,
                    }
                    qa_pairs.append(qa_pair)

                pil_image.close()

                return PageResult(
                    task_id=task.task_id,
                    pdf_name=task.pdf_name,
                    unique_name=unique_name,
                    page_num=page_num,
                    qa_pairs=qa_pairs,
                    success=True,
                    question_count=len(qa_pairs),
                    relevance_score=task.relevance_score,
                )

            except Exception as e:
                last_error = str(e)
                self.logger.warning(f"Exception for {unique_name} p{page_num} (attempt {attempt+1}): {e}")

            if attempt < self.config.max_retries - 1:
                time.sleep(self.config.retry_delay * (attempt + 1))
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        return PageResult(
            task_id=task.task_id,
            pdf_name=task.pdf_name,
            unique_name=unique_name,
            page_num=page_num,
            qa_pairs=[],
            success=False,
            error_message=last_error,
        )

    def save_result(self, result: PageResult, total_pages: int):
        """Save result to JSON file."""
        if not result.success and result.error_message == "skipped (already completed)":
            return

        # Create output directory for this PDF
        pdf_output_dir = self.output_dir / result.unique_name
        pdf_output_dir.mkdir(parents=True, exist_ok=True)

        output_file = pdf_output_dir / f"page_{result.page_num:04d}.json"

        data = {
            "source_pdf": result.pdf_name,
            "unique_name": result.unique_name,
            "page_num": result.page_num,
            "total_pages": total_pages,
            "relevance_score": result.relevance_score,
            "qa_pairs": result.qa_pairs,
            "metadata": {
                "model": self.config.model_name,
                "generated_at": datetime.now().isoformat(),
                "success": result.success,
                "error": result.error_message if not result.success else None,
                "rank": self.rank,
                "pipeline": "qa-from-filtered",
                "num_answer_iterations": self.config.num_answer_iterations,
                "similarity_threshold": self.config.similarity_threshold,
            }
        }

        output_file.write_text(
            json.dumps(data, ensure_ascii=False, indent=2),
            encoding="utf-8"
        )

        self.logger.info(f"Page {result.page_num} of {result.unique_name} written ({result.question_count} QA pairs)")

    def run(self):
        """Execute the pipeline."""
        start_time = time.time()

        self.logger.info("=" * 70)
        self.logger.info("Stage 2: QA Generation from Filtered Pages")
        self.logger.info("=" * 70)
        self.logger.info(f"Rank: {self.rank}/{self.world_size}")
        self.logger.info(f"Input manifest: {self.config.input_manifest}")
        self.logger.info(f"Output directory: {self.output_dir}")
        self.logger.info(f"Model: {self.config.model_name}")
        self.logger.info(f"Answer Iterations: {self.config.num_answer_iterations}")
        self.logger.info(f"Similarity Threshold: {self.config.similarity_threshold}")
        self.logger.info(f"Resume: {self.config.resume}")
        self.logger.info(f"Using PyMuPDF: {USE_PYMUPDF}")
        self.logger.info("=" * 70)

        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.temp_dir.mkdir(parents=True, exist_ok=True)

        my_tasks = self.load_manifest()
        if not my_tasks:
            self.logger.warning("No tasks to process. Exiting.")
            return

        self.logger.info("Initializing model...")
        self.model = QAGenerationModel(self.config, self.local_rank)
        self.model.initialize()

        processed = 0
        success_count = 0
        fail_count = 0
        total_questions = 0
        checkpoint_counter = 0

        for task in my_tasks:
            result = self.process_task(task)

            if result.error_message != "skipped (already completed)":
                self.save_result(result, task.total_pages)
                self.checkpoint.mark_completed(
                    result.unique_name, result.page_num, result.success, result.error_message
                )

                if result.success:
                    success_count += 1
                    total_questions += result.question_count
                else:
                    fail_count += 1

            processed += 1
            checkpoint_counter += 1

            if processed % 10 == 0:
                self.logger.info(f"Progress: {processed}/{len(my_tasks)} tasks ({success_count} OK, {fail_count} failed, {total_questions} QA pairs)")

            if checkpoint_counter >= self.config.checkpoint_interval:
                self.checkpoint.save()
                checkpoint_counter = 0

        self.checkpoint.save()
        self.logger.info(f"Rank {self.rank} completed: {processed} tasks ({success_count} OK, {fail_count} failed, {total_questions} QA pairs)")

        barrier()

        elapsed = time.time() - start_time
        elapsed_str = time.strftime("%H:%M:%S", time.gmtime(elapsed))

        self.logger.info("=" * 70)
        self.logger.info("Stage 2: QA Generation Complete")
        self.logger.info("=" * 70)
        self.logger.info(f"Elapsed time: {elapsed_str}")
        self.logger.info(f"Tasks processed: {processed}")
        self.logger.info(f"Success: {success_count}")
        self.logger.info(f"Failed: {fail_count}")
        self.logger.info(f"Total QA pairs: {total_questions}")
        self.logger.info("=" * 70)


def main():
    parser = argparse.ArgumentParser(
        description="Stage 2: QA Generation from Filtered Pages"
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
        help="Output directory for QA JSON files",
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
        default=4096,
        help="Maximum new tokens to generate (default: 4096)",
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
        help="Disable resume from checkpoint",
    )
    parser.add_argument(
        "--num_answer_iterations",
        type=int,
        default=6,
        help="Number of answer iterations for voting (default: 6)",
    )
    parser.add_argument(
        "--similarity_threshold",
        type=float,
        default=0.5,
        help="Jaccard similarity threshold for voting (default: 0.5)",
    )

    args = parser.parse_args()

    rank, world_size, local_rank = setup_distributed()

    output_dir = Path(args.output_dir)
    logger = setup_logging(output_dir, rank)

    input_manifest = Path(args.input_manifest)
    if not input_manifest.exists():
        logger.error(f"Input manifest does not exist: {input_manifest}")
        sys.exit(1)

    config = QAFromFilteredConfig(
        input_manifest=input_manifest,
        output_dir=output_dir,
        model_name=args.model_name,
        dpi=args.dpi,
        max_retries=args.max_retries,
        max_new_tokens=args.max_new_tokens,
        checkpoint_interval=args.checkpoint_interval,
        torch_dtype=args.torch_dtype,
        attn_implementation=args.attn_implementation,
        resume=not args.no_resume,
        num_answer_iterations=args.num_answer_iterations,
        similarity_threshold=args.similarity_threshold,
    )

    try:
        pipeline = QAFromFilteredPipeline(config, rank, world_size, local_rank)
        pipeline.run()
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
