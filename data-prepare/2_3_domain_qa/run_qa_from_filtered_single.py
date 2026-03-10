#!/usr/bin/env python
"""
Stage 2: Single PDF QA Generation from Filtered Pages

Generates QA pairs for a single PDF from Stage 1 filtered manifest.
Use this for testing before running the full distributed pipeline.

Features:
- Reads filtered_pages.json manifest from Stage 1
- Processes specific PDF or first PDF in manifest
- Question generation + 8-iteration answer voting
- Support for 4-bit/8-bit quantization for testing

Usage:
    # Process first PDF in manifest
    python run_qa_from_filtered_single.py \
        --input_manifest /path/to/filtered_pages.json \
        --output_dir /path/to/output

    # Process specific PDF by name
    python run_qa_from_filtered_single.py \
        --input_manifest /path/to/filtered_pages.json \
        --output_dir /path/to/output \
        --pdf_name document.pdf

For low VRAM (use smaller model for testing):
    python run_qa_from_filtered_single.py \
        --input_manifest ./test/filtered_pages.json \
        --output_dir ./test_output \
        --model_name Qwen/Qwen3-VL-4B-Instruct \
        --load_in_4bit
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

**Output Format:**
Output in the following JSON format only. No additional explanations needed.
IMPORTANT: Only generate questions. Do NOT generate answers.

```json
{
  "questions": [
    {
      "question": "Clear, unambiguous question text.",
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
Generate questions now."""

ANSWER_GENERATION_SYSTEM_PROMPT = """You are an expert assistant specializing in finance and accounting.
You will be given a financial document image and a question.

Task:
Generate a precise, structured answer to the given question.

**Output Format:**
Output in the following JSON format only.

```json
{
  "answer": "Concise answer with correct format/unit",
  "reasoning": "Step-by-step reasoning process",
  "explanation": "Brief explanation"
}
```

**Rules:**
- "answer" must be concise and precise
- Hallucination is strictly prohibited
- All output must be in Japanese"""


# =============================================================================
# Configuration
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
    max_new_tokens: int = 8192
    torch_dtype: str = "bfloat16"
    attn_implementation: str = "eager"
    load_in_4bit: bool = False
    load_in_8bit: bool = False
    num_answer_iterations: int = 8
    similarity_threshold: float = 0.5
    pdf_name: Optional[str] = None  # Specific PDF to process
    max_pages: Optional[int] = None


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

class QAGenerationModel:
    """Wrapper for Qwen VL for QA generation."""

    def __init__(self, config: QAFromFilteredConfig):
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
        """Generate questions from document image."""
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
            if torch.cuda.is_available():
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
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return False, {}, f"OOM: {e}"
        except Exception as e:
            return False, {}, str(e)


# =============================================================================
# JSON Parsing
# =============================================================================

def parse_questions_json(text: str) -> List[Dict]:
    """Parse questions from model output."""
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
    """Parse structured answer from model output."""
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
    except json.JSONDecodeError:
        return {
            "answer": text.strip()[:100],
            "reasoning": "",
            "explanation": text.strip()
        }


# =============================================================================
# Main Pipeline
# =============================================================================

def process_manifest(config: QAFromFilteredConfig):
    """Process PDF(s) from filtered manifest."""
    start_time = time.time()

    logger.info("=" * 70)
    logger.info("Stage 2: Single PDF QA Generation from Filtered Pages")
    logger.info("=" * 70)
    logger.info(f"Input manifest: {config.input_manifest}")
    logger.info(f"Output Dir: {config.output_dir}")
    logger.info(f"Model: {config.model_name}")
    logger.info(f"Answer Iterations: {config.num_answer_iterations}")
    logger.info(f"Similarity Threshold: {config.similarity_threshold}")
    logger.info(f"Dtype: {config.torch_dtype}")
    logger.info(f"4-bit: {config.load_in_4bit}, 8-bit: {config.load_in_8bit}")
    logger.info(f"Using PyMuPDF: {USE_PYMUPDF}")
    if config.pdf_name:
        logger.info(f"Target PDF: {config.pdf_name}")
    logger.info("=" * 70)

    # Load manifest
    manifest = json.loads(config.input_manifest.read_text(encoding="utf-8"))

    logger.info(f"Manifest version: {manifest.get('version', 'unknown')}")
    logger.info(f"Stage 1 model: {manifest.get('model', 'unknown')}")

    pdfs = manifest.get("pdfs", [])
    if not pdfs:
        logger.error("No PDFs found in manifest")
        sys.exit(1)

    # Select PDF to process
    if config.pdf_name:
        target_pdf = None
        for pdf_info in pdfs:
            if pdf_info["pdf_name"] == config.pdf_name or pdf_info["unique_name"] == config.pdf_name:
                target_pdf = pdf_info
                break
        if not target_pdf:
            logger.error(f"PDF not found in manifest: {config.pdf_name}")
            logger.info(f"Available PDFs: {[p['pdf_name'] for p in pdfs]}")
            sys.exit(1)
    else:
        target_pdf = pdfs[0]
        logger.info(f"No --pdf_name specified, using first PDF: {target_pdf['pdf_name']}")

    pdf_path = Path(target_pdf["pdf_path"])
    pdf_name = target_pdf["pdf_name"]
    unique_name = target_pdf["unique_name"]
    total_pages = target_pdf["total_pages"]
    relevant_pages = target_pdf.get("relevant_pages", [])

    if not relevant_pages:
        logger.error(f"No relevant pages for PDF: {pdf_name}")
        sys.exit(1)

    logger.info(f"PDF: {pdf_name}")
    logger.info(f"Total pages: {total_pages}")
    logger.info(f"Relevant pages: {len(relevant_pages)}")

    # Limit pages if specified
    if config.max_pages:
        relevant_pages = relevant_pages[:config.max_pages]
        logger.info(f"Processing first {len(relevant_pages)} pages only")

    # Create output directory
    config.output_dir.mkdir(parents=True, exist_ok=True)
    pdf_output_dir = config.output_dir / unique_name
    pdf_output_dir.mkdir(parents=True, exist_ok=True)

    renderer = StreamingPDFRenderer(config.dpi)

    logger.info("Initializing model...")
    model = QAGenerationModel(config)
    model.initialize()

    # Process pages
    page_results = []
    success_count = 0
    fail_count = 0
    total_questions = 0

    for page_data in relevant_pages:
        page_num = page_data["page_num"]
        relevance_score = page_data.get("relevance_score", 3)

        logger.info(f"Processing page {page_num} (score={relevance_score})...")

        pil_image = renderer.render_page(pdf_path, page_num)
        if pil_image is None:
            logger.error(f"Failed to render page {page_num}")
            page_results.append({
                "page_num": page_num,
                "success": False,
                "error": "Render Error",
                "question_count": 0,
            })
            fail_count += 1
            continue

        # Generate questions
        last_error = None
        questions = []
        for attempt in range(config.max_retries):
            q_success, questions, q_error = model.generate_questions(pil_image)
            if q_success and questions:
                logger.info(f"  Generated {len(questions)} questions")
                break
            last_error = q_error
            logger.warning(f"  Question generation attempt {attempt+1} failed: {q_error}")
            if attempt < config.max_retries - 1:
                time.sleep(config.retry_delay * (attempt + 1))
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        if not questions:
            logger.error(f"  Question generation FAILED for page {page_num}")
            pil_image.close()
            page_results.append({
                "page_num": page_num,
                "success": False,
                "error": last_error or "No questions generated",
                "question_count": 0,
            })
            fail_count += 1
            continue

        # Process each question with voting
        qa_pairs = []

        for q_idx, question_data in enumerate(questions):
            question = question_data["question"]
            logger.info(f"  Question {q_idx+1}/{len(questions)}: Generating {config.num_answer_iterations} answer iterations...")

            answer_iterations = []
            short_answers = []
            for iter_idx in range(config.num_answer_iterations):
                temperature = 0.5 + (iter_idx * 0.1)
                temperature = min(temperature, 1.0)

                a_success, answer_data, _ = model.generate_answer(
                    pil_image, question, temperature=temperature
                )

                if a_success and answer_data.get("answer"):
                    answer_iterations.append(answer_data)
                    short_answers.append(answer_data["answer"])

            if len(answer_iterations) < 2:
                logger.warning(f"  Question {q_idx+1}: Not enough answer iterations")
                continue

            # Jaccard voting
            jaccard_matrix = calculate_jaccard_matrix(short_answers)
            correct_idx, correct_short, incorrect_shorts, voting_details = majority_vote_correct_answer(
                short_answers,
                jaccard_matrix,
                similarity_threshold=config.similarity_threshold
            )

            correct_answer_data = answer_iterations[correct_idx]

            logger.info(f"  Question {q_idx+1}: Voting complete - {len(incorrect_shorts)} incorrect answers")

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
                "pipeline": "qa-from-filtered-single",
                "num_answer_iterations": config.num_answer_iterations,
                "similarity_threshold": config.similarity_threshold,
            }
        }
        output_file.write_text(
            json.dumps(data, ensure_ascii=False, indent=2),
            encoding="utf-8"
        )
        logger.info(f"  Page {page_num} written: {len(qa_pairs)} QA pairs")

        success_count += 1
        total_questions += len(qa_pairs)
        page_results.append({
            "page_num": page_num,
            "success": True,
            "question_count": len(qa_pairs),
            "file": output_file.name,
        })

    # Write summary
    summary_file = pdf_output_dir / "summary.json"
    summary_data = {
        "source_pdf": pdf_name,
        "unique_name": unique_name,
        "total_pages": total_pages,
        "processed_pages": len(relevant_pages),
        "model": config.model_name,
        "dpi": config.dpi,
        "generated_at": datetime.now().isoformat(),
        "pipeline": "qa-from-filtered-single",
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
        json.dumps(summary_data, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    elapsed = time.time() - start_time
    elapsed_str = time.strftime("%H:%M:%S", time.gmtime(elapsed))

    logger.info("=" * 70)
    logger.info("Stage 2: QA Generation Complete")
    logger.info("=" * 70)
    logger.info(f"Elapsed time: {elapsed_str}")
    logger.info(f"Pages processed: {len(relevant_pages)}")
    logger.info(f"Success: {success_count}")
    logger.info(f"Failed: {fail_count}")
    logger.info(f"Total QA pairs: {total_questions}")
    logger.info(f"Output directory: {pdf_output_dir}")
    logger.info("=" * 70)


def main():
    parser = argparse.ArgumentParser(
        description="Stage 2: Single PDF QA Generation from Filtered Pages"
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
        "--pdf_name",
        type=str,
        default=None,
        help="Specific PDF name to process (default: first PDF in manifest)",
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
        help="Debug: process only first N relevant pages",
    )

    args = parser.parse_args()

    input_manifest = Path(args.input_manifest)
    if not input_manifest.exists():
        logger.error(f"Input manifest does not exist: {input_manifest}")
        sys.exit(1)

    output_dir = Path(args.output_dir)

    config = QAFromFilteredConfig(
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
        num_answer_iterations=args.num_answer_iterations,
        similarity_threshold=args.similarity_threshold,
        pdf_name=args.pdf_name,
        max_pages=args.max_pages,
    )

    process_manifest(config)


if __name__ == "__main__":
    main()
