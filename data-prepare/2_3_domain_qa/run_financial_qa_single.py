#!/usr/bin/env python
"""
Financial Domain QA Generation with Multi-Iteration Answer Voting

Processes a single PDF with financial domain-specific QA generation using:
  1. Question Generation: Complex financial questions requiring domain expertise
  2. Answer Generation: 8 iterations of answer generation
  3. Jaccard Voting: Calculate Jaccard similarity and determine correct answer via majority voting
  4. Output: JSON with question, correct_answer, and incorrect_answers

Purpose:
    Generate high-quality financial domain QA pairs with validated ground truth answers.
    Uses multiple answer iterations and Jaccard similarity to determine the most reliable answer.

Features:
- Financial domain focus: Questions require financial/accounting/economic knowledge
- Multi-iteration answers: Generate 8 answers per question for reliability
- Jaccard similarity voting: Determine correct answer through majority voting
- Single correct answer: Only one ground truth answer per question
- Per-page JSON output with question/correct/incorrect structure

Processing Flow:
  1. Create output directory
  2. For each page:
     - Load page image from PDF
     - Generate complex financial domain questions
     - For each question, generate 8 answer iterations
     - Calculate Jaccard similarity between all answer pairs
     - Determine correct answer via majority voting
     - Separate correct and incorrect answers
     - Write to per-page JSON file
  3. Write summary JSON
  4. Complete

Output Format (per page JSON):
  {
    "source_pdf": "document.pdf",
    "page_num": 1,
    "total_pages": 10,
    "qa_pairs": [
      {
        "question": "財務分析に基づいて、この企業の流動性比率は何を示していますか？",
        "correct_answer": "流動比率は150%であり、短期債務を十分にカバーできる...",
        "incorrect_answers": [
          "流動比率は120%で...",
          "流動比率は180%を示しており..."
        ],
        "answer_iterations": [...],
        "jaccard_matrix": [...],
        "voting_details": {...}
      }
    ],
    "metadata": {...}
  }

Usage:
    python run_financial_qa_single.py --input_pdf /path/to/document.pdf --output_dir /path/to/output

For low VRAM GPUs:
    python run_financial_qa_single.py --input_pdf doc.pdf --output_dir out --load_in_4bit
"""

import argparse
import gc
import json
import logging
import re
import sys
import time
from collections import Counter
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
# Jaccard Similarity Utilities
# =============================================================================

def tokenize(text: str) -> set:
    """Tokenize text into a set of words/tokens for Jaccard calculation."""
    # Normalize and tokenize
    text = text.lower()
    # Split by whitespace and punctuation
    tokens = re.findall(r'\b\w+\b', text)
    return set(tokens)


def jaccard_similarity(text1: str, text2: str) -> float:
    """Calculate Jaccard similarity coefficient between two texts."""
    set1 = tokenize(text1)
    set2 = tokenize(text2)

    if not set1 and not set2:
        return 1.0  # Both empty = identical
    if not set1 or not set2:
        return 0.0  # One empty = no similarity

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

    Strategy:
    1. For each answer, count how many other answers are "similar" (above threshold)
    2. The answer with the most similar answers wins (majority vote)
    3. If tie, choose the one with highest average similarity to others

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
        # Count answers similar to answer i (excluding self)
        similar_count = sum(
            1 for j in range(n)
            if i != j and jaccard_matrix[i][j] >= similarity_threshold
        )
        similarity_counts.append(similar_count)

        # Calculate average similarity to other answers
        other_sims = [jaccard_matrix[i][j] for j in range(n) if i != j]
        avg_sim = sum(other_sims) / len(other_sims) if other_sims else 0.0
        avg_similarities.append(avg_sim)

    # Find the answer with maximum similar answers
    max_similar_count = max(similarity_counts)
    candidates = [i for i in range(n) if similarity_counts[i] == max_similar_count]

    # Break ties using average similarity
    if len(candidates) > 1:
        best_idx = max(candidates, key=lambda i: avg_similarities[i])
    else:
        best_idx = candidates[0]

    correct_answer = answers[best_idx]

    # Collect unique incorrect answers (answers that are different from correct)
    incorrect_answers = []
    seen_incorrect = set()

    for i, ans in enumerate(answers):
        if i != best_idx:
            # Only add if meaningfully different (low Jaccard to correct answer)
            if jaccard_matrix[best_idx][i] < similarity_threshold:
                # Normalize for deduplication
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
- All output must be in English"""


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
# Configuration
# =============================================================================

@dataclass
class FinancialQAConfig:
    """Configuration for financial domain QA generation."""
    input_pdf: Path
    output_dir: Path
    model_name: str = "Qwen/Qwen3-VL-4B-Instruct"
    dpi: int = 150
    max_retries: int = 3
    retry_delay: float = 2.0
    max_new_tokens: int = 4096
    torch_dtype: str = "bfloat16"
    attn_implementation: str = "eager"
    load_in_4bit: bool = False
    load_in_8bit: bool = False
    max_pages: Optional[int] = None
    num_answer_iterations: int = 8  # Number of answer iterations for voting
    similarity_threshold: float = 0.5  # Jaccard threshold for "similar" answers
    domain_relevance_threshold: int = 3  # Pages scoring >= this proceed to QA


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
# Model Wrapper for Qwen3-VL
# =============================================================================

class FinancialQAModel:
    """
    Wrapper for Qwen3-VL for financial domain QA generation.

    Features:
    - Question generation for financial documents
    - Multi-iteration answer generation
    - Support for 4-bit/8-bit quantization
    """

    def __init__(self, config: FinancialQAConfig):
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

    def generate_questions(self, pil_image: Image.Image) -> Tuple[bool, List[Dict], Optional[str]]:
        """
        Generate financial domain questions from document image.

        Returns:
            (success, questions, error)
        """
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

            # Parse JSON from output
            questions = parse_questions_json(output_text)
            return True, questions, None

        except torch.cuda.OutOfMemoryError as e:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return False, [], f"OOM: {e}"
        except Exception as e:
            return False, [], str(e)

    def generate_answer(
        self, pil_image: Image.Image, question: str, temperature: float = 0.7
    ) -> Tuple[bool, Dict[str, str], Optional[str]]:
        """
        Generate a structured answer for a question.

        Uses higher temperature for diversity across iterations.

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

            # Parse JSON from output
            answer = parse_answer_json(output_text)
            return True, answer, None

        except torch.cuda.OutOfMemoryError as e:
            gc.collect()
            if torch.cuda.is_available():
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
                    max_new_tokens=8,  # Only need single digit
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
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return False, 1, f"OOM: {e}"
        except Exception as e:
            return False, 1, str(e)


# =============================================================================
# JSON Parsing
# =============================================================================

def parse_questions_json(text: str) -> List[Dict]:
    """Parse questions from model output."""
    # Try to extract JSON from markdown code blocks
    json_match = re.search(r'```(?:json)?\s*([\s\S]*?)\s*```', text)
    if json_match:
        json_str = json_match.group(1)
    else:
        # Try to find JSON object directly
        json_match = re.search(r'\{[\s\S]*"questions"[\s\S]*\}', text)
        if json_match:
            json_str = json_match.group(0)
        else:
            logger.warning("No JSON found in question output")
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
        logger.warning(f"Failed to parse questions JSON: {e}")
        return []


def parse_answer_json(text: str) -> Dict[str, str]:
    """Parse structured answer from model output.

    Returns:
        dict with keys: answer, reasoning, explanation
    """
    # Try to extract JSON from markdown code blocks
    json_match = re.search(r'```(?:json)?\s*([\s\S]*?)\s*```', text)
    if json_match:
        json_str = json_match.group(1)
    else:
        # Try to find JSON object directly
        json_match = re.search(r'\{[\s\S]*"answer"[\s\S]*\}', text)
        if json_match:
            json_str = json_match.group(0)
        else:
            # Fallback: return raw text if no JSON found
            logger.warning("No JSON found in answer output, using raw text")
            return {
                "answer": text.strip()[:100],  # Truncate for short answer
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
        logger.warning(f"Failed to parse answer JSON: {e}")
        return {
            "answer": text.strip()[:100],
            "reasoning": "",
            "explanation": text.strip()
        }


def parse_validation_score(text: str) -> int:
    """Parse domain validation score from model output.

    Returns:
        int: Score 1-5, defaults to 1 if parsing fails
    """
    match = re.search(r'[1-5]', text.strip())
    if match:
        return int(match.group())
    return 1  # Default to 1 (non-financial) on parse failure


# =============================================================================
# Main Pipeline
# =============================================================================

def write_page_json(
    output_dir: Path,
    pdf_name: str,
    page_num: int,
    total_pages: int,
    qa_pairs: List[Dict],
    model_name: str,
    config: FinancialQAConfig,
    success: bool,
    error: Optional[str] = None,
    relevance_score: int = 0,
    passes_threshold: bool = True,
):
    """Write a single page's Q&A result to JSON file."""
    output_file = output_dir / f"page_{page_num:04d}.json"

    data = {
        "source_pdf": pdf_name,
        "page_num": page_num,
        "total_pages": total_pages,
        "relevance_score": relevance_score,
        "passes_threshold": passes_threshold,
        "qa_pairs": qa_pairs,
        "metadata": {
            "model": model_name,
            "generated_at": datetime.now().isoformat(),
            "success": success,
            "error": error,
            "pipeline": "financial-qa-voting",
            "num_answer_iterations": config.num_answer_iterations,
            "similarity_threshold": config.similarity_threshold,
            "domain_relevance_threshold": config.domain_relevance_threshold,
        }
    }

    output_file.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )
    return output_file


def write_summary_json(
    output_dir: Path,
    pdf_name: str,
    total_pages: int,
    model_name: str,
    dpi: int,
    config: FinancialQAConfig,
    success_count: int,
    fail_count: int,
    page_results: List[dict],
):
    """Write summary JSON file."""
    summary_file = output_dir / "summary.json"

    total_questions = sum(r.get("question_count", 0) for r in page_results)

    data = {
        "source_pdf": pdf_name,
        "total_pages": total_pages,
        "model": model_name,
        "dpi": dpi,
        "generated_at": datetime.now().isoformat(),
        "pipeline": "financial-qa-voting",
        "config": {
            "num_answer_iterations": config.num_answer_iterations,
            "similarity_threshold": config.similarity_threshold,
        },
        "statistics": {
            "success_count": success_count,
            "fail_count": fail_count,
            "total_questions": total_questions,
        },
        "pages": page_results,
    }

    summary_file.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )
    return summary_file


def process_pdf(config: FinancialQAConfig):
    """Process a single PDF file with financial QA generation and voting."""
    start_time = time.time()

    logger.info("=" * 70)
    logger.info("Financial Domain QA Generation with Multi-Iteration Voting")
    logger.info("=" * 70)
    logger.info(f"Input PDF: {config.input_pdf}")
    logger.info(f"Output Dir: {config.output_dir}")
    logger.info(f"Model: {config.model_name}")
    logger.info(f"DPI: {config.dpi}")
    logger.info(f"Answer Iterations: {config.num_answer_iterations}")
    logger.info(f"Similarity Threshold: {config.similarity_threshold}")
    logger.info(f"Domain Threshold: {config.domain_relevance_threshold}")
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
    model = FinancialQAModel(config)
    model.initialize()

    success_count = 0
    fail_count = 0
    page_results = []

    for page_num in range(1, max_pages + 1):
        logger.info(f"Processing page {page_num}/{max_pages}...")

        # Step 1: Load page
        pil_image = renderer.render_page(config.input_pdf, page_num)
        if pil_image is None:
            logger.error(f"Failed to render page {page_num}")
            write_page_json(
                config.output_dir,
                config.input_pdf.name,
                page_num,
                total_pages,
                [],
                config.model_name,
                config,
                success=False,
                error="Render Error",
            )
            fail_count += 1
            page_results.append({
                "page_num": page_num,
                "success": False,
                "error": "Render Error",
                "question_count": 0,
                "relevance_score": 0,
                "passes_threshold": False,
            })
            continue

        # Step 2: Domain validation - check if page has financial/economic content
        v_success, relevance_score, v_error = model.validate_domain(pil_image)
        if not v_success:
            logger.warning(f"Page {page_num}: Domain validation failed: {v_error}")
            relevance_score = 1  # Default to non-financial on error

        passes_threshold = relevance_score >= config.domain_relevance_threshold

        # If page doesn't pass threshold, skip QA generation
        if not passes_threshold:
            logger.info(f"Page {page_num}: Filtered (score={relevance_score} < threshold={config.domain_relevance_threshold})")
            write_page_json(
                config.output_dir,
                config.input_pdf.name,
                page_num,
                total_pages,
                [],
                config.model_name,
                config,
                success=True,
                error=None,
                relevance_score=relevance_score,
                passes_threshold=False,
            )
            page_results.append({
                "page_num": page_num,
                "success": True,
                "error": None,
                "question_count": 0,
                "relevance_score": relevance_score,
                "passes_threshold": False,
            })
            pil_image.close()
            continue

        logger.info(f"Page {page_num}: Passed domain validation (score={relevance_score})")

        # Step 3: Generate questions
        last_error = None
        questions = []
        q_success = False

        for attempt in range(config.max_retries):
            q_success, questions, error = model.generate_questions(pil_image)
            if q_success and questions:
                logger.info(f"Page {page_num}: Generated {len(questions)} questions")
                break
            else:
                last_error = error
                logger.warning(f"Page {page_num} question generation attempt {attempt+1} failed: {error}")
                if attempt < config.max_retries - 1:
                    time.sleep(config.retry_delay * (attempt + 1))
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

        if not q_success or not questions:
            logger.error(f"Page {page_num}: Question generation FAILED")
            write_page_json(
                config.output_dir,
                config.input_pdf.name,
                page_num,
                total_pages,
                [],
                config.model_name,
                config,
                success=False,
                error=last_error or "No questions generated",
                relevance_score=relevance_score,
                passes_threshold=True,
            )
            fail_count += 1
            page_results.append({
                "page_num": page_num,
                "success": False,
                "error": last_error or "No questions generated",
                "question_count": 0,
                "relevance_score": relevance_score,
                "passes_threshold": True,
            })
            pil_image.close()
            continue

        # Step 3: For each question, generate multiple answer iterations
        qa_pairs = []

        for q_idx, question_data in enumerate(questions):
            question = question_data["question"]
            logger.info(f"  Question {q_idx+1}/{len(questions)}: Generating {config.num_answer_iterations} answer iterations...")

            # Generate N answer iterations with varying temperature
            answer_iterations = []  # List of full answer dicts
            short_answers = []      # List of short answer strings for voting
            for iter_idx in range(config.num_answer_iterations):
                # Vary temperature slightly for diversity
                temperature = 0.5 + (iter_idx * 0.1)  # 0.5, 0.6, 0.7, ...
                temperature = min(temperature, 1.0)

                a_success, answer_data, a_error = model.generate_answer(
                    pil_image, question, temperature=temperature
                )

                if a_success and answer_data.get("answer"):
                    answer_iterations.append(answer_data)
                    short_answers.append(answer_data["answer"])
                else:
                    logger.warning(f"    Iteration {iter_idx+1} failed: {a_error}")

            if len(answer_iterations) < 2:
                logger.warning(f"  Question {q_idx+1}: Not enough answer iterations ({len(answer_iterations)})")
                continue

            # Step 4: Calculate Jaccard matrix on SHORT ANSWERS ONLY
            jaccard_matrix = calculate_jaccard_matrix(short_answers)

            # Step 5: Determine correct answer via majority voting on short answers
            correct_idx, correct_short, incorrect_shorts, voting_details = majority_vote_correct_answer(
                short_answers,
                jaccard_matrix,
                similarity_threshold=config.similarity_threshold
            )

            # Get full answer data for the winning short answer
            correct_answer_data = answer_iterations[correct_idx]

            logger.info(f"  Question {q_idx+1}: Voting complete - correct_idx={correct_idx}, {len(incorrect_shorts)} incorrect answers")

            # Build QA pair with new structured format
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

        logger.info(f"Page {page_num}: {len(qa_pairs)} QA pairs generated with voting")

        # Step 6: Write to JSON
        output_file = write_page_json(
            config.output_dir,
            config.input_pdf.name,
            page_num,
            total_pages,
            qa_pairs,
            config.model_name,
            config,
            success=True,
            relevance_score=relevance_score,
            passes_threshold=True,
        )
        logger.info(f"Page {page_num} written to {output_file.name}")

        success_count += 1
        page_results.append({
            "page_num": page_num,
            "success": True,
            "question_count": len(qa_pairs),
            "file": output_file.name,
            "relevance_score": relevance_score,
            "passes_threshold": True,
        })

        pil_image.close()

    # Write summary
    summary_file = write_summary_json(
        config.output_dir,
        config.input_pdf.name,
        total_pages,
        config.model_name,
        config.dpi,
        config,
        success_count,
        fail_count,
        page_results,
    )
    logger.info(f"Summary written to {summary_file}")

    elapsed = time.time() - start_time
    elapsed_str = time.strftime("%H:%M:%S", time.gmtime(elapsed))

    total_questions = sum(r.get("question_count", 0) for r in page_results)

    logger.info("=" * 70)
    logger.info("Financial QA Generation with Voting Complete")
    logger.info("=" * 70)
    logger.info(f"Elapsed time: {elapsed_str}")
    logger.info(f"Pages processed: {max_pages}")
    logger.info(f"Success: {success_count}")
    logger.info(f"Failed: {fail_count}")
    logger.info(f"Total QA pairs: {total_questions}")
    logger.info(f"Output directory: {config.output_dir}")
    logger.info("=" * 70)


def main():
    parser = argparse.ArgumentParser(
        description="Financial Domain QA Generation with Multi-Iteration Voting"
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
        help="Path to output directory for JSON files",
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
        help="Debug: process only first N pages",
    )
    parser.add_argument(
        "--domain_threshold",
        type=int,
        default=3,
        choices=[1, 2, 3, 4, 5],
        help="Minimum relevance score (1-5) for QA generation (default: 3)",
    )

    args = parser.parse_args()

    input_pdf = Path(args.input_pdf)
    if not input_pdf.exists():
        logger.error(f"Input PDF does not exist: {input_pdf}")
        sys.exit(1)

    output_dir = Path(args.output_dir)

    config = FinancialQAConfig(
        input_pdf=input_pdf,
        output_dir=output_dir,
        model_name=args.model_name,
        dpi=args.dpi,
        max_retries=args.max_retries,
        max_new_tokens=args.max_new_tokens,
        torch_dtype=args.torch_dtype,
        attn_implementation=args.attn_implementation,
        load_in_4bit=args.load_in_4bit,
        load_in_8bit=args.load_in_8bit,
        num_answer_iterations=args.num_answer_iterations,
        similarity_threshold=args.similarity_threshold,
        max_pages=args.max_pages,
        domain_relevance_threshold=args.domain_threshold,
    )

    process_pdf(config)


if __name__ == "__main__":
    main()
