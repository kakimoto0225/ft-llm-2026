#!/usr/bin/env python
"""
Two-Stage QA Generation Script with Per-Page JSON Output

Processes a single PDF with two-stage per-page streaming QA generation:
  Stage 1: De (Extractive QA) - Extract multiple QA pairs from different components
  Stage 2: Dr (Self-explain QA) - Generate reasoning QA for each De pair

Purpose:
    Generate Extractive QA (De) and Self-explain QA (Dr) pairs from a single PDF.
    Each page produces a separate JSON file with De-Dr paired Q&A.
    Designed to run on a single GPU (e.g., RTX-3060 with 12GB VRAM).

Features:
- Two-stage QA generation: De (extraction) -> Dr (reasoning)
- Per-page streaming: Each page's Q&A is written to JSON immediately after generation
- Uses Qwen/Qwen3-VL models (2B/4B for single GPU)
- Single GPU operation (no distributed processing)
- Memory-efficient: processes one page at a time
- Optional 4-bit/8-bit quantization for low VRAM GPUs
- Image-only input (no OCR required)

Processing Flow:
  1. Create output directory
  2. For each page:
     - Load page image from PDF
     - Stage 1: Generate De (Extractive QA) pairs
     - Stage 2: For each De, generate Dr (Self-explain QA) pairs
     - Write De-Dr paired Q&A to per-page JSON file
  3. Write summary JSON with all page metadata
  4. Complete

Output Format (per page JSON):
  {
    "source_pdf": "document.pdf",
    "page_num": 1,
    "total_pages": 10,
    "qa_pairs": [
      {
        "de": {"question": "抽出質問", "answer": "抽出回答"},
        "dr": {"question": "理由質問", "answer": "理由回答"}
      },
      ...
    ],
    "metadata": {
      "model": "Qwen/Qwen3-VL-4B-Instruct",
      "generated_at": "2025-12-20T...",
      "success": true
    }
  }

Usage:
    python run_qa_single.py --input_pdf /path/to/document.pdf --output_dir /path/to/output

For low VRAM GPUs (RTX-3060):
    python run_qa_single.py --input_pdf doc.pdf --output_dir out --load_in_4bit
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
from typing import List, Optional, Tuple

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
# QA Generation Prompts
# =============================================================================

# Stage 1: De (Extractive QA) - Extraction-based QA
DE_SYSTEM_PROMPT = """あなたはAIビジュアルアシスタントです。1枚の画像を見ています。

タスク:
与えられた文書画像から、複数の単発QA（single-turn）を生成してください。
各QAは画像内の異なるコンポーネント（テキスト、図表、数値など）にフォーカスし、互いに重複しないようにしてください。

生成するQAの要件:
1. 画像内に見えるコンテンツについて質問し、確信を持って回答できるものに限る
2. 画像内に存在しないことが明確に判断できる場合も回答可能
3. 確信を持って回答できない質問は含めない
4. 視覚的なコンテンツ（テキスト、図、表、グラフ、レイアウトなど）について質問する

質問の多様性:
- テキスト/タイトル/見出しの読み取り
- 数値/日付/時間の抽出
- 図表/グラフの値の読み取り
- レイアウト/構造の理解
- 表内のデータ抽出

出力形式:
以下のJSON形式で出力してください。他の説明文は不要です。

```json
{
  "de_pairs": [
    {"question": "質問1", "answer": "回答1"},
    {"question": "質問2", "answer": "回答2"},
    {"question": "質問3", "answer": "回答3"}
  ]
}
```

注意事項:
- 回答は必ず画像内の情報に基づいてください
- 不確実な詳細については質問しないでください
- 各QAは画像内の異なる部分にフォーカスし、重複を避けてください
- 5〜10個程度のQAペアを生成してください"""

DE_USER_PROMPT = "この文書画像から、画像内の異なるコンポーネントにフォーカスした複数の抽出型QAペアをJSON形式で生成してください。"

# Stage 2: Dr (Self-explain QA) - Explanation-based QA (reason/location/connection)
DR_SYSTEM_PROMPT = """あなたはAIビジュアルアシスタントです。1枚の画像を見ています。

タスク:
与えられた参照QA（抽出型QA）に対して、対応する推論QA（理由/場所/つながりQA）を生成してください。
推論QAは「なぜ/どこから/どのようにしてその抽出回答が得られるか」を問うものです。

推論QAの生成ルール:

1. 参照QAの回答の理由を問う質問、または参照QAの回答を得る方法を問う質問を生成する

2. 参照QAの推論過程が非常に明示的な場合（単純な抽出QAなど）:
   - 推論QAは回答の出所にフォーカスする
   - 例: 「この情報は画像のどの部分から抽出されましたか？」
   - 「その値は画像内のどこに記載されていますか？」

3. 参照QAの推論過程が複雑な場合:
   - 推論QAは画像内の関連オブジェクト間の関係/つながりを推論する
   - 例: 「この結論に至るために、どのような視覚的要素を関連付けましたか？」

4. 生成する質問のスタイルを多様化する（単一のフォーマットに限定しない）

5. 画像から得られる根拠情報を使って推論質問に回答するが、画像のみを見ているという前提で回答する

6. 推論QAは参照QAおよび画像と密接に関連していること。新しい概念だけを拡張するのは避ける

出力形式:
以下のJSON形式で出力してください。他の説明文は不要です。

```json
{
  "dr": {"question": "推論質問", "answer": "推論回答"}
}
```

注意事項:
- 推論QAは参照QAと密接に関連していなければなりません
- 画像から確認できる情報に基づいて回答してください
- 質問スタイルを多様化してください"""


# =============================================================================
# Configuration
# =============================================================================

@dataclass
class SingleQAConfig:
    """Configuration for single-PDF QA generation."""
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

class QwenVLModel:
    """
    Wrapper for Qwen3-VL using HuggingFace Transformers.

    Optimized for low VRAM GPUs:
    - Supports 4-bit and 8-bit quantization via bitsandbytes
    - Uses bf16/fp16 for efficient inference
    - Single-page processing (no batching)
    """

    def __init__(self, config: SingleQAConfig):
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

    def generate_de(self, pil_image: Image.Image) -> Tuple[bool, List[dict], Optional[str]]:
        """
        Generate De (Extractive QA) pairs from a single image.
        Returns (success, de_pairs, error).
        """
        if not self._initialized:
            self.initialize()

        try:
            conversation = [
                {
                    "role": "system",
                    "content": [{"type": "text", "text": DE_SYSTEM_PROMPT}],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": pil_image},
                        {"type": "text", "text": DE_USER_PROMPT},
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

            # Parse JSON from output
            de_pairs = parse_de_json(output_text)
            return True, de_pairs, None

        except torch.cuda.OutOfMemoryError as e:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return False, [], f"OOM: {e}"
        except Exception as e:
            return False, [], str(e)

    def generate_dr(
        self, pil_image: Image.Image, de_pair: dict
    ) -> Tuple[bool, dict, Optional[str]]:
        """
        Generate Dr (Self-explain QA) for a single De pair.
        Returns (success, dr_pair, error).
        """
        if not self._initialized:
            self.initialize()

        try:
            # Build user prompt with reference De pair
            dr_user_prompt = f"""以下は参照QA（抽出型QA）です：

参照質問: {de_pair['question']}
参照回答: {de_pair['answer']}

この参照QAに対して、「なぜ/どこから/どのようにしてこの回答が得られるか」を問う推論QAを1つ生成してください。"""

            conversation = [
                {
                    "role": "system",
                    "content": [{"type": "text", "text": DR_SYSTEM_PROMPT}],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": pil_image},
                        {"type": "text", "text": dr_user_prompt},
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

            # Parse JSON from output
            dr_pair = parse_dr_json(output_text)
            return True, dr_pair, None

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

def parse_de_json(text: str) -> List[dict]:
    """Parse De (Extractive QA) pairs from model output."""
    # Try to extract JSON from markdown code blocks
    json_match = re.search(r'```(?:json)?\s*([\s\S]*?)\s*```', text)
    if json_match:
        json_str = json_match.group(1)
    else:
        # Try to find JSON object directly
        json_match = re.search(r'\{[\s\S]*"de_pairs"[\s\S]*\}', text)
        if json_match:
            json_str = json_match.group(0)
        else:
            # Fallback: try qa_pairs key for backward compatibility
            json_match = re.search(r'\{[\s\S]*"qa_pairs"[\s\S]*\}', text)
            if json_match:
                json_str = json_match.group(0)
            else:
                logger.warning("No JSON found in De output")
                return []

    try:
        data = json.loads(json_str)
        # Support both "de_pairs" and "qa_pairs" keys
        de_pairs = data.get("de_pairs", data.get("qa_pairs", []))
        # Validate structure
        validated_pairs = []
        for pair in de_pairs:
            if isinstance(pair, dict) and "question" in pair and "answer" in pair:
                validated_pairs.append({
                    "question": str(pair["question"]),
                    "answer": str(pair["answer"]),
                })
        return validated_pairs
    except json.JSONDecodeError as e:
        logger.warning(f"Failed to parse De JSON: {e}")
        return []


def parse_dr_json(text: str) -> dict:
    """Parse Dr (Self-explain QA) pair from model output."""
    # Try to extract JSON from markdown code blocks
    json_match = re.search(r'```(?:json)?\s*([\s\S]*?)\s*```', text)
    if json_match:
        json_str = json_match.group(1)
    else:
        # Try to find JSON object directly
        json_match = re.search(r'\{[\s\S]*"dr"[\s\S]*\}', text)
        if json_match:
            json_str = json_match.group(0)
        else:
            # Try simpler pattern
            json_match = re.search(r'\{[\s\S]*"question"[\s\S]*"answer"[\s\S]*\}', text)
            if json_match:
                json_str = json_match.group(0)
            else:
                logger.warning("No JSON found in Dr output")
                return {}

    try:
        data = json.loads(json_str)
        # Extract dr pair
        if "dr" in data:
            dr = data["dr"]
        else:
            # Direct question/answer format
            dr = data

        if isinstance(dr, dict) and "question" in dr and "answer" in dr:
            return {
                "question": str(dr["question"]),
                "answer": str(dr["answer"]),
            }
        return {}
    except json.JSONDecodeError as e:
        logger.warning(f"Failed to parse Dr JSON: {e}")
        return {}


# =============================================================================
# Main Pipeline
# =============================================================================

def write_page_json(
    output_dir: Path,
    pdf_name: str,
    page_num: int,
    total_pages: int,
    qa_pairs: List[dict],
    model_name: str,
    success: bool,
    error: Optional[str] = None,
):
    """Write a single page's Q&A result to JSON file."""
    output_file = output_dir / f"page_{page_num:04d}.json"

    data = {
        "source_pdf": pdf_name,
        "page_num": page_num,
        "total_pages": total_pages,
        "qa_pairs": qa_pairs,
        "metadata": {
            "model": model_name,
            "generated_at": datetime.now().isoformat(),
            "success": success,
            "error": error,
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
    success_count: int,
    fail_count: int,
    page_results: List[dict],
):
    """Write summary JSON file with all page metadata."""
    summary_file = output_dir / "summary.json"

    total_de_pairs = sum(r.get("de_count", 0) for r in page_results)
    total_dr_pairs = sum(r.get("dr_count", 0) for r in page_results)

    data = {
        "source_pdf": pdf_name,
        "total_pages": total_pages,
        "model": model_name,
        "dpi": dpi,
        "generated_at": datetime.now().isoformat(),
        "statistics": {
            "success_count": success_count,
            "fail_count": fail_count,
            "total_de_pairs": total_de_pairs,
            "total_dr_pairs": total_dr_pairs,
        },
        "pages": page_results,
    }

    summary_file.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )
    return summary_file


def process_pdf(config: SingleQAConfig):
    """Process a single PDF file with two-stage per-page streaming JSON output."""
    start_time = time.time()

    logger.info("=" * 70)
    logger.info("Two-Stage QA Generation (De + Dr)")
    logger.info("=" * 70)
    logger.info(f"Input PDF: {config.input_pdf}")
    logger.info(f"Output Dir: {config.output_dir}")
    logger.info(f"Model: {config.model_name}")
    logger.info(f"DPI: {config.dpi}")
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
    model = QwenVLModel(config)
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
                success=False,
                error="Render Error",
            )
            fail_count += 1
            page_results.append({
                "page_num": page_num,
                "success": False,
                "error": "Render Error",
                "de_count": 0,
                "dr_count": 0,
            })
            continue

        # Step 2: Generate De (Extractive QA) pairs
        last_error = None
        de_pairs = []
        de_success = False

        for attempt in range(config.max_retries):
            de_success, de_pairs, error = model.generate_de(pil_image)
            if de_success:
                logger.info(f"Page {page_num}: De OK ({len(de_pairs)} pairs)")
                break
            else:
                last_error = error
                logger.warning(f"Page {page_num} De attempt {attempt+1} failed: {error}")
                if attempt < config.max_retries - 1:
                    time.sleep(config.retry_delay * (attempt + 1))
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

        if not de_success:
            logger.error(f"Page {page_num}: De FAILED after {config.max_retries} attempts")
            fail_count += 1
            write_page_json(
                config.output_dir,
                config.input_pdf.name,
                page_num,
                total_pages,
                [],
                config.model_name,
                success=False,
                error=last_error,
            )
            page_results.append({
                "page_num": page_num,
                "success": False,
                "error": last_error,
                "de_count": 0,
                "dr_count": 0,
            })
            pil_image.close()
            continue

        # Step 3: For each De pair, generate Dr (Self-explain QA)
        qa_pairs = []
        dr_success_count = 0

        for idx, de_pair in enumerate(de_pairs):
            logger.info(f"  Generating Dr for De #{idx+1}...")
            dr_success = False
            dr_pair = {}

            for attempt in range(config.max_retries):
                dr_success, dr_pair, dr_error = model.generate_dr(pil_image, de_pair)
                if dr_success and dr_pair:
                    dr_success_count += 1
                    break
                else:
                    if attempt < config.max_retries - 1:
                        time.sleep(config.retry_delay * (attempt + 1))
                        gc.collect()
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()

            # Store De-Dr pair
            qa_pairs.append({
                "de": de_pair,
                "dr": dr_pair if dr_pair else {"question": "", "answer": ""},
            })

        logger.info(f"Page {page_num}: {len(de_pairs)} De, {dr_success_count} Dr generated")

        # Step 4: Write to JSON
        output_file = write_page_json(
            config.output_dir,
            config.input_pdf.name,
            page_num,
            total_pages,
            qa_pairs,
            config.model_name,
            success=True,
        )
        logger.info(f"Page {page_num} written to {output_file.name}")

        success_count += 1
        page_results.append({
            "page_num": page_num,
            "success": True,
            "de_count": len(de_pairs),
            "dr_count": dr_success_count,
            "file": output_file.name,
        })

        pil_image.close()

    # Write summary
    summary_file = write_summary_json(
        config.output_dir,
        config.input_pdf.name,
        total_pages,
        config.model_name,
        config.dpi,
        success_count,
        fail_count,
        page_results,
    )
    logger.info(f"Summary written to {summary_file}")

    elapsed = time.time() - start_time
    elapsed_str = time.strftime("%H:%M:%S", time.gmtime(elapsed))

    total_de = sum(r.get("de_count", 0) for r in page_results)
    total_dr = sum(r.get("dr_count", 0) for r in page_results)

    logger.info("=" * 70)
    logger.info("Two-Stage QA Generation Complete")
    logger.info("=" * 70)
    logger.info(f"Elapsed time: {elapsed_str}")
    logger.info(f"Pages processed: {max_pages}")
    logger.info(f"Success: {success_count}")
    logger.info(f"Failed: {fail_count}")
    logger.info(f"Total De pairs: {total_de}")
    logger.info(f"Total Dr pairs: {total_dr}")
    logger.info(f"Output directory: {config.output_dir}")
    logger.info("=" * 70)


def main():
    parser = argparse.ArgumentParser(
        description="Two-Stage QA Generation (De + Dr) using Qwen3-VL"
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

    output_dir = Path(args.output_dir)

    config = SingleQAConfig(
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
        max_pages=args.max_pages,
    )

    process_pdf(config)


if __name__ == "__main__":
    main()
