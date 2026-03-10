#!/usr/bin/env python
"""
Distributed Financial Domain QA Generation Pipeline with Multi-Iteration Voting

Processes all PDF files under specified directories with:
  1. Question Generation: Complex financial questions requiring domain expertise
  2. Answer Generation: 8 iterations of answer generation per question
  3. Jaccard Voting: Calculate Jaccard similarity and determine correct answer via majority voting
  4. Output: JSON with question, correct_answer, and incorrect_answers

Features:
- Financial domain focus: Questions require financial/accounting/economic knowledge
- Multi-iteration answers: Generate 8 answers per question for reliability
- Jaccard similarity voting: Determine correct answer through majority voting
- Single correct answer: Only one ground truth answer per question
- Multi-GPU distributed processing via torchrun
- Checkpoint/resume system for crash recovery
- Per-page JSON output with question/correct/incorrect structure

Processing Flow:
  1. Discover all PDFs and build page task list
  2. For each page (distributed across GPUs):
     - Load page image from PDF
     - Generate complex financial domain questions
     - For each question, generate 8 answer iterations
     - Calculate Jaccard similarity between all answer pairs
     - Determine correct answer via majority voting
     - Write to per-page JSON file immediately
  3. Aggregate all per-page JSON files into final output directories

Usage (8 GPU distributed):
    torchrun --nproc_per_node=8 run_financial_qa_dir.py --input_dir /path/to/pdfs --output_dir /path/to/output

Usage (single GPU):
    python run_financial_qa_dir.py --input_dir /path/to/pdfs --output_dir /path/to/output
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

    log_file = log_dir / f"financial_qa_rank{rank}.log"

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
    """
    Determine the correct answer using majority voting based on Jaccard similarity.

    Returns:
        (correct_index, correct_answer, incorrect_answers, voting_details)
    """
    n = len(answers)
    if n == 0:
        return -1, "", [], {}
    if n == 1:
        return 0, answers[0], [], {"method": "single_answer"}

    # Calculate similarity scores for each answer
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

**Example Questions:**

Example 1: Hard / Type D (Multi-step Calculation)
Context: A hedge fund has fee structure: 2% management fee, 20% incentive fee (net of management), 5% hurdle rate.
Question: The hedge fund with $120 million of initial investment, earned 35% return at year end. What is an investor's net return in $ terms? Answer in millions of dollars to two decimal places.

Example 2: Medium-Hard / Type C (Financial Formula - WACC)
Context: Market value of equity: 150 million, debt: 100 million. Cost of equity: 9%, cost of debt: 5%. Corporate tax rate: 25%.
Question: What is the company's Weighted Average Cost of Capital (WACC)? Answer as a percentage to two decimal places.

Example 3: Medium / Type B-C (Holding Period Return)
Context: Annual returns - 2008: 14%, 2009: -10%, 2010: -2%
Question: What is the holding period return for the three-year timeframe? Answer as a percentage to three decimal places.

Example 4: Easy / Type A (Numeric Extraction)
Context: Starbucks Balance Sheet (Sep 27, 2020) - Total Assets: $29,374.5 million
Question: What was the total assets of Starbucks as of 2020.09.27?

Example 5: Hard / Type D (Data Search & Analysis)
Context: S&P 500 Index Monthly Returns (January 2010 - April 2025)
Question: From January 2010 to April 2025, in which month did the S&P 500 index experience the largest single-month increase?

**Quality Checklist:**
- Question text is clear and unambiguous
- Answerable solely from the attached document
- Difficulty balance is maintained (Easy: 1-2, Medium: 1-2, Hard: 0-1)
- Generate 3-5 high-quality questions total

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

**Answer Examples by Question Type:**

Type A (Numeric Extraction):
Question: "What was the total assets of Starbucks as of 2020.09.27?"
✓ GOOD answer: "$29,374.5 million"

Type B (Rate of Change):
Question: "What is the year-over-year revenue growth rate? Answer as a percentage to two decimal places."
✓ GOOD answer: "12.35%"

Type C (Financial Formula):
Question: "What is the company's WACC? Answer as a percentage to two decimal places."
✓ GOOD answer: "6.90%"

Type D (Complex Calculation):
Question: "What is an investor's net return in $ terms? Answer in millions of dollars to two decimal places."
✓ GOOD answer: "32.21 million"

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
# Domain Validation Prompts (English)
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
class FinancialQAConfig:
    """Configuration for financial domain QA generation pipeline."""
    input_dirs: List[Path]
    output_dir: Path
    model_name: str = "Qwen/Qwen3-VL-235B-A22B-Thinking"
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
    max_pages: Optional[int] = None
    max_total_pages: Optional[int] = None  # Limit total pages across all PDFs
    num_answer_iterations: int = 8
    similarity_threshold: float = 0.5
    domain_relevance_threshold: int = 3  # Pages scoring >= this proceed to QA


@dataclass
class PageTask:
    """Represents a single page task to be processed."""
    task_id: int
    pdf_path: Path
    pdf_name: str
    unique_name: str  # Unique name for output directory (flat structure)
    page_num: int
    total_pages: int


@dataclass
class PageResult:
    """Result of QA generation for a single page."""
    task_id: int
    pdf_name: str
    unique_name: str  # Unique name for output directory (flat structure)
    page_num: int
    qa_pairs: List[Dict]
    success: bool
    question_count: int = 0
    error_message: Optional[str] = None
    relevance_score: int = 0  # Domain validation score (1-5)
    passes_threshold: bool = True  # Whether page passed domain validation


# =============================================================================
# Checkpoint Manager
# =============================================================================

class DistributedCheckpointManager:
    """Manages checkpoint for distributed QA pipeline."""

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
# Transformers Model Wrapper
# =============================================================================

class TransformersVLModel:
    """Wrapper for Qwen2-VL/Qwen3-VL for financial domain QA."""

    def __init__(self, config: FinancialQAConfig, local_rank: int):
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
        
        # Check if this is a large model that requires multiple GPUs
        model_name_lower = self.config.model_name.lower()
        is_large_model = any(size in model_name_lower for size in ["235b", "72b", "110b"])
        is_moe_model = "moe" in model_name_lower or ("a22b" in model_name_lower)  # A22B indicates MoE
        
        if is_large_model or is_moe_model:
            logger.info(f"Large/MoE model detected: {self.config.model_name}")
            if num_gpus < 4:
                error_msg = (
                    f"FATAL: Insufficient GPUs for 235B model!\n"
                    f"Available GPUs: {num_gpus}\n"
                    f"Required GPUs: 8 (minimum 4)\n\n"
                    f"This model ({self.config.model_name}) requires at least 4 GPUs.\n"
                    f"Please ensure:\n"
                    f"  1. You are using rt_HG queue with ngpus=8\n"
                    f"  2. PBS allocated all requested GPUs\n"
                    f"  3. CUDA_VISIBLE_DEVICES is set correctly\n\n"
                    f"Current CUDA_VISIBLE_DEVICES: {os.environ.get('CUDA_VISIBLE_DEVICES', 'not set')}"
                )
                logger.error(error_msg)
                raise RuntimeError(error_msg)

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

        model_name_lower = self.config.model_name.lower()
        is_qwen3 = "qwen3" in model_name_lower
        is_qwen2 = "qwen2" in model_name_lower and not is_qwen3
        is_vl_model = "vl" in model_name_lower
        model_loaded = False
        last_error = None

        # Try Qwen3-VL first (for Qwen3 models)
        if is_qwen3:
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
                                     f"This 235B model requires multiple GPUs with device_map='auto'. "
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

        # Try Qwen2-VL (only for Qwen2 models, NOT Qwen3)
        if not model_loaded and is_qwen2:
            try:
                from transformers import Qwen2VLForConditionalGeneration
                logger.info(f"Loading Qwen2-VL model: {self.config.model_name}")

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

        # Fallback for non-VL models only
        if not model_loaded and not is_vl_model:
            try:
                from transformers import AutoModelForCausalLM
                logger.info(f"Falling back to AutoModelForCausalLM: {self.config.model_name}")

                self.model = AutoModelForCausalLM.from_pretrained(
                    self.config.model_name,
                    torch_dtype=torch_dtype,
                    device_map=device_map,
                    low_cpu_mem_usage=self.config.low_cpu_mem_usage,
                    trust_remote_code=True,
                )
                model_loaded = True
            except Exception as e:
                last_error = e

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
        """Generate a structured answer for a question.

        Returns:
            (success, answer_dict, error)
            answer_dict contains: answer, reasoning, explanation
        """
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
                    max_new_tokens=1024,  # Only need single digit
                    do_sample=False,   # Deterministic for consistent scoring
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


# =============================================================================
# JSON Parsing
# =============================================================================

def parse_questions_json(text: str) -> List[Dict]:
    """Parse questions from model output."""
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
    """Parse structured answer from model output.

    Returns:
        dict with keys: answer, reasoning, explanation
    """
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


def parse_validation_score(text: str) -> int:
    """Parse domain validation score from model output.

    Handles Thinking models that wrap reasoning in <think>...</think> tags.
    Extracts score from content after </think> tag, or uses last digit 1-5.

    Returns:
        int: Score 1-5, defaults to 1 if parsing fails
    """
    text = text.strip()

    # Handle Thinking model format: extract content after </think>
    if '</think>' in text:
        # Get content after the closing think tag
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

class DistributedFinancialQAPipeline:
    """Main distributed financial QA pipeline with voting."""

    def __init__(self, config: FinancialQAConfig, rank: int, world_size: int, local_rank: int):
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

    def discover_pdfs(self) -> List[Tuple[Path, int, str]]:
        """Discover all PDFs and their page counts.

        Returns:
            List of (pdf_path, page_count, unique_name) tuples.
            unique_name is used for output directory naming to avoid collisions.
        """
        pdfs = []
        seen_names = {}  # Track seen names to handle collisions

        for input_dir in self.config.input_dirs:
            if not input_dir.exists():
                self.logger.warning(f"Input directory does not exist: {input_dir}")
                continue
            for pdf_path in input_dir.rglob("*.pdf"):
                if pdf_path.is_file():
                    page_count = self.renderer.get_page_count(pdf_path)
                    if page_count > 0:
                        # Create unique name for output directory
                        base_name = pdf_path.stem

                        # Handle name collisions by adding parent folder name
                        if base_name in seen_names:
                            # Add parent folder name to make unique
                            parent_name = pdf_path.parent.name
                            unique_name = f"{parent_name}_{base_name}"
                            # If still collision, add counter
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
        """Build list of (pdf, page) tasks and assign to this rank."""
        all_tasks = []
        task_id = 0
        max_total = self.config.max_total_pages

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

                # Stop if we've reached max_total_pages
                if max_total and len(all_tasks) >= max_total:
                    break

            # Stop if we've reached max_total_pages
            if max_total and len(all_tasks) >= max_total:
                self.logger.info(f"Reached max_total_pages limit: {max_total}")
                break

        # Filter tasks for this rank
        my_tasks = [t for t in all_tasks if t.task_id % self.world_size == self.rank]
        self.logger.info(f"Total tasks: {len(all_tasks)}, my tasks: {len(my_tasks)}")
        return my_tasks

    def process_task(self, task: PageTask) -> PageResult:
        """Process a single page task with question generation and voting."""
        pdf_name = task.pdf_name
        unique_name = task.unique_name
        page_num = task.page_num

        # Check if already completed
        if self.config.resume and self.checkpoint.is_completed(unique_name, page_num):
            return PageResult(
                task_id=task.task_id,
                pdf_name=pdf_name,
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

                # Domain validation - check if page has financial/economic content
                v_success, relevance_score, v_error = self.model.validate_domain(pil_image)
                if not v_success:
                    self.logger.warning(f"Domain validation failed for {unique_name} p{page_num}: {v_error}")
                    relevance_score = 1  # Default to non-financial on error

                passes_threshold = relevance_score >= self.config.domain_relevance_threshold

                # If page doesn't pass threshold, skip QA generation
                if not passes_threshold:
                    self.logger.info(f"Page {unique_name} p{page_num} filtered: score={relevance_score} < threshold={self.config.domain_relevance_threshold}")
                    pil_image.close()
                    return PageResult(
                        task_id=task.task_id,
                        pdf_name=pdf_name,
                        unique_name=unique_name,
                        page_num=page_num,
                        qa_pairs=[],
                        success=True,
                        question_count=0,
                        relevance_score=relevance_score,
                        passes_threshold=False,
                    )

                # Generate questions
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
                    answer_iterations = []  # List of full answer dicts
                    short_answers = []      # List of short answer strings for voting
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

                    # Calculate Jaccard matrix on SHORT ANSWERS ONLY
                    jaccard_matrix = calculate_jaccard_matrix(short_answers)

                    # Majority voting on short answers
                    correct_idx, correct_short, incorrect_shorts, voting_details = majority_vote_correct_answer(
                        short_answers,
                        jaccard_matrix,
                        similarity_threshold=self.config.similarity_threshold
                    )

                    # Get full answer data for the winning short answer
                    correct_answer_data = answer_iterations[correct_idx]

                    qa_pair = {
                        "question": question,
                        "question_type": question_data.get("question_type", "Type_A"),
                        "difficulty": question_data.get("difficulty", "medium"),
                        # Generated answer
                        "answer": correct_answer_data["answer"],
                        "reasoning": correct_answer_data["reasoning"],
                        "explanation": correct_answer_data["explanation"],
                        # Voting data (based on short answers)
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
                    pdf_name=pdf_name,
                    unique_name=unique_name,
                    page_num=page_num,
                    qa_pairs=qa_pairs,
                    success=True,
                    question_count=len(qa_pairs),
                    relevance_score=relevance_score,
                    passes_threshold=True,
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

        return PageResult(
            task_id=task.task_id,
            pdf_name=pdf_name,
            unique_name=unique_name,
            page_num=page_num,
            qa_pairs=[],
            success=False,
            error_message=last_error,
        )

    def save_temp_result(self, result: PageResult, total_pages: int):
        """Save result to temporary JSON file."""
        if not result.success and result.error_message == "skipped (already completed)":
            return

        # Use unique_name for temp file to ensure flat structure
        temp_file = self.temp_dir / f"{result.unique_name}_page{result.page_num:04d}_rank{self.rank}.json"
        temp_file.parent.mkdir(parents=True, exist_ok=True)

        data = {
            "source_pdf": result.pdf_name,
            "unique_name": result.unique_name,
            "page_num": result.page_num,
            "total_pages": total_pages,
            "relevance_score": result.relevance_score,
            "passes_threshold": result.passes_threshold,
            "qa_pairs": result.qa_pairs,
            "metadata": {
                "model": self.config.model_name,
                "generated_at": datetime.now().isoformat(),
                "success": result.success,
                "error": result.error_message if not result.success else None,
                "rank": self.rank,
                "pipeline": "financial-qa-voting",
                "num_answer_iterations": self.config.num_answer_iterations,
                "similarity_threshold": self.config.similarity_threshold,
                "domain_relevance_threshold": self.config.domain_relevance_threshold,
            }
        }

        temp_file.write_text(
            json.dumps(data, ensure_ascii=False, indent=2),
            encoding="utf-8"
        )

        status = "passed" if result.passes_threshold else "filtered"
        self.logger.info(f"Page {result.page_num} of {result.unique_name} written (score={result.relevance_score}, {status}, {result.question_count} QA pairs)")

    def aggregate_results(self, pdfs: List[Tuple[Path, int, str]]):
        """Aggregate per-page JSON files into final output (flat structure)."""
        if self.rank != 0:
            return

        self.logger.info("Aggregating per-page JSON files into final output (flat structure)...")

        for pdf_path, page_count, unique_name in pdfs:
            pdf_name = pdf_path.name

            # Create output directory using unique_name for FLAT structure
            # This ensures all PDFs are at the same level regardless of input directory structure
            pdf_output_dir = self.output_dir / unique_name
            pdf_output_dir.mkdir(parents=True, exist_ok=True)

            page_results = []
            total_questions = 0
            success_count = 0
            fail_count = 0

            for page_num in range(1, page_count + 1):
                # Use unique_name to find temp files
                temp_files = list(self.temp_dir.glob(f"{unique_name}_page{page_num:04d}_rank*.json"))

                if temp_files:
                    try:
                        data = json.loads(temp_files[0].read_text(encoding="utf-8"))

                        # Copy to final location
                        final_file = pdf_output_dir / f"page_{page_num:04d}.json"
                        final_file.write_text(
                            json.dumps(data, ensure_ascii=False, indent=2),
                            encoding="utf-8"
                        )

                        question_count = len(data.get("qa_pairs", []))
                        total_questions += question_count

                        if data.get("metadata", {}).get("success", False):
                            success_count += 1
                        else:
                            fail_count += 1

                        page_results.append({
                            "page_num": page_num,
                            "success": data.get("metadata", {}).get("success", False),
                            "question_count": question_count,
                            "file": f"page_{page_num:04d}.json",
                        })

                    except Exception as e:
                        self.logger.error(f"Failed to read temp file {temp_files[0]}: {e}")
                        fail_count += 1
                        page_results.append({
                            "page_num": page_num,
                            "success": False,
                            "error": str(e),
                            "question_count": 0,
                        })
                elif self.checkpoint.is_completed(unique_name, page_num):
                    page_results.append({
                        "page_num": page_num,
                        "success": True,
                        "note": "from previous run",
                        "question_count": 0,
                    })
                    success_count += 1
                else:
                    page_results.append({
                        "page_num": page_num,
                        "success": False,
                        "error": "Not processed",
                        "question_count": 0,
                    })
                    fail_count += 1

            # Write summary JSON
            summary_data = {
                "source_pdf": pdf_name,
                "unique_name": unique_name,
                "total_pages": page_count,
                "model": self.config.model_name,
                "dpi": self.config.dpi,
                "generated_at": datetime.now().isoformat(),
                "pipeline": "financial-qa-voting",
                "config": {
                    "num_answer_iterations": self.config.num_answer_iterations,
                    "similarity_threshold": self.config.similarity_threshold,
                },
                "statistics": {
                    "success_count": success_count,
                    "fail_count": fail_count,
                    "total_questions": total_questions,
                },
                "pages": page_results,
            }

            summary_file = pdf_output_dir / "summary.json"
            summary_file.write_text(
                json.dumps(summary_data, ensure_ascii=False, indent=2),
                encoding="utf-8"
            )

            self.logger.info(f"Written: {pdf_output_dir} ({success_count} success, {fail_count} failed, {total_questions} QA pairs)")

        self.logger.info("Aggregation complete")

    def run(self):
        """Execute the pipeline."""
        start_time = time.time()

        self.logger.info("=" * 70)
        self.logger.info("Starting Distributed Financial QA Pipeline with Voting")
        self.logger.info("=" * 70)
        self.logger.info(f"Rank: {self.rank}/{self.world_size}")
        self.logger.info(f"Input directories: {[str(d) for d in self.config.input_dirs]}")
        self.logger.info(f"Output directory: {self.output_dir}")
        self.logger.info(f"Model: {self.config.model_name}")
        self.logger.info(f"Answer Iterations: {self.config.num_answer_iterations}")
        self.logger.info(f"Similarity Threshold: {self.config.similarity_threshold}")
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
        total_questions = 0
        checkpoint_counter = 0

        for task in my_tasks:
            result = self.process_task(task)

            if result.error_message != "skipped (already completed)":
                self.save_temp_result(result, task.total_pages)
                self.checkpoint.mark_completed(
                    result.pdf_name, result.page_num, result.success, result.error_message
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

        if self.rank == 0:
            self.aggregate_results(pdfs)

        elapsed = time.time() - start_time
        elapsed_str = time.strftime("%H:%M:%S", time.gmtime(elapsed))

        self.logger.info("=" * 70)
        self.logger.info("Financial QA Pipeline with Voting Complete")
        self.logger.info("=" * 70)
        self.logger.info(f"Elapsed time: {elapsed_str}")
        self.logger.info(f"Tasks processed: {processed}")
        self.logger.info(f"Success: {success_count}")
        self.logger.info(f"Failed: {fail_count}")
        self.logger.info(f"Total QA pairs: {total_questions}")
        self.logger.info("=" * 70)


def main():
    parser = argparse.ArgumentParser(
        description="Distributed Financial Domain QA Pipeline with Multi-Iteration Voting"
    )
    parser.add_argument(
        "--input_dir",
        type=str,
        nargs="+",
        required=True,
        help="Input directory(ies) containing PDFs (can specify multiple)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Output directory for JSON files",
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="Qwen/Qwen3-VL-235B-A22B-Thinking",
        help="Model name (default: Qwen/Qwen3-VL-235B-A22B-Thinking)",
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
        "--num_answer_iterations",
        type=int,
        default=8,
        help="Number of answer iterations for voting (default: 8)",
    )
    parser.add_argument(
        "--similarity_threshold",
        type=float,
        default=0.5,
        help="Jaccard similarity threshold for voting (default: 0.5)",
    )
    parser.add_argument(
        "--max_pages",
        type=int,
        default=None,
        help="Debug: process only first N pages per PDF",
    )
    parser.add_argument(
        "--max_total_pages",
        type=int,
        default=None,
        help="Limit total pages across all PDFs (e.g., 10000 for ~100k QA pairs)",
    )
    parser.add_argument(
        "--domain_threshold",
        type=int,
        default=3,
        choices=[1, 2, 3, 4, 5],
        help="Minimum relevance score (1-5) for QA generation (default: 3)",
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

    config = FinancialQAConfig(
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
        num_answer_iterations=args.num_answer_iterations,
        similarity_threshold=args.similarity_threshold,
        max_pages=args.max_pages,
        max_total_pages=args.max_total_pages,
        domain_relevance_threshold=args.domain_threshold,
    )

    try:
        pipeline = DistributedFinancialQAPipeline(config, rank, world_size, local_rank)
        pipeline.run()
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
