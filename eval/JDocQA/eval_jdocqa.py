#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
eval_jdocqa.py

NOTE:
- JDocQA の注釈は JSONL（1行=1問）を読みます。
- 中心ルートは「PDFの指定ページ→画像→VLM→4択(A/B/C/D)→accuracy」です。
- 出力先はユーザー指定の固定パス配下に正規化します。
"""

import argparse
import json
import re
import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from tqdm import tqdm
from transformers import AutoTokenizer

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

FIXED_OUTPUT_ROOT = Path("{REPO_ROOT}/eval/outputs/JDocQA")


def _render_pdf_page(pdf_path: Path, page_num_1idx: int, *, dpi: int = 150):
    """Render 1-indexed PDF page to PIL.Image.Image.

    Tries PyMuPDF (fitz) first, then pdf2image as fallback.
    """
    if page_num_1idx < 1:
        raise ValueError(f"page_num must be 1-indexed >=1, got: {page_num_1idx}")

    # PyMuPDF route
    try:
        import fitz  # PyMuPDF
        from PIL import Image

        doc = fitz.open(str(pdf_path))
        try:
            if page_num_1idx > len(doc):
                raise ValueError(f"page {page_num_1idx} out of range (1..{len(doc)})")
            page = doc.load_page(page_num_1idx - 1)  # 0-indexed
            zoom = dpi / 72.0
            mat = fitz.Matrix(zoom, zoom)
            pix = page.get_pixmap(matrix=mat)
            return Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        finally:
            doc.close()
    except ImportError:
        pass

    # pdf2image fallback
    try:
        from pdf2image import convert_from_path

        images = convert_from_path(
            str(pdf_path),
            dpi=dpi,
            fmt="png",
            first_page=page_num_1idx,
            last_page=page_num_1idx,
        )
        if not images:
            raise RuntimeError("pdf2image returned no images")
        return images[0]
    except ImportError as e:
        raise ImportError(
            "PDF rendering requires PyMuPDF (fitz) or pdf2image. "
            "Install one of: pip install PyMuPDF  or  pip install pdf2image"
        ) from e


def _parse_page_numbers(value: Any) -> List[int]:
    """Parse question_page_number which may be int, str ('5'), or str list-like ('5,6')."""
    if value is None:
        raise ValueError("question_page_number is missing")

    if isinstance(value, int):
        return [value]
    if isinstance(value, float) and value.is_integer():
        return [int(value)]

    s = str(value).strip()
    if s.isdigit():
        return [int(s)]

    # Extract all integers in the string (handles '5,6', '5 6', 'p5-6', etc.)
    nums = [int(x) for x in re.findall(r"\d+", s)]
    if not nums:
        raise ValueError(f"invalid question_page_number: {value!r}")
    return nums


def _stack_images_vertically(images):
    """Stack PIL images vertically into a single RGB image."""
    from PIL import Image

    if not images:
        raise ValueError("no images to stack")
    if len(images) == 1:
        return images[0]

    widths = [im.width for im in images]
    heights = [im.height for im in images]
    out_w = max(widths)
    out_h = sum(heights)

    out = Image.new("RGB", (out_w, out_h), color=(255, 255, 255))
    y = 0
    for im in images:
        if im.mode != "RGB":
            im = im.convert("RGB")
        out.paste(im, (0, y))
        y += im.height
    return out


def _load_jsonl(path: Path, max_samples: Optional[int]) -> List[Dict[str, Any]]:
    data: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data.append(json.loads(line))
            if max_samples is not None and len(data) >= max_samples:
                break
    return data


_FULLWIDTH_MAP = str.maketrans({"Ａ": "A", "Ｂ": "B", "Ｃ": "C", "Ｄ": "D"})


def _extract_choice_abcd(text: str) -> Optional[str]:
    if text is None:
        return None
    s = str(text).strip().translate(_FULLWIDTH_MAP)

    # Prefer explicit patterns
    m = re.search(r"(?i)(?:answer|ans|答え|回答)\s*[:：]?\s*\(?\s*([ABCD])\s*\)?", s)
    if m:
        return m.group(1).upper()

    # Fallback: first standalone A/B/C/D
    m = re.search(r"(?i)\b([ABCD])\b", s)
    if m:
        return m.group(1).upper()

    # Fallback: first occurrence
    m = re.search(r"(?i)([ABCD])", s)
    if m:
        return m.group(1).upper()
    return None


def _build_multiple_choice_prompt(question: str) -> str:
    q = str(question).strip()
    return (
        "次の画像（PDFの1ページ）を読んで、設問に答えてください。\n"
        "選択肢は A/B/C/D の4択です。\n"
        "出力は必ず A/B/C/D の1文字だけにしてください（理由や説明は禁止）。\n\n"
        f"{q}\n\n"
        "答え:"
    )


@dataclass
class EvalConfig:
    model_path: str
    task: str = "jdocqa"
    max_samples: Optional[int] = None
    split: str = "test"
    output_dir: str = "outputs/JDocQA"  # NOTE: 保存先は内部で固定パス配下に正規化
    max_new_tokens: int = 256
    n_shots: int = 0
    use_cot: bool = False
    use_chat_template: bool = False
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    llm_name_or_path: Optional[str] = None
    vision_tower_name: str = "google/siglip2-giant-opt-patch16-384"
    dpi: int = 150


def load_data(task: str, split: str, max_samples: Optional[int] = None) -> List[Dict[str, Any]]:
    ann_path = Path(__file__).parent / "dataset" / "annotation_files" / f"{task}_{split}_all.json"
    if not ann_path.exists():
        raise FileNotFoundError(f"Annotation JSONL not found: {ann_path}")

    data = _load_jsonl(ann_path, max_samples)
    logger.info(f"Loaded {len(data)} samples from {ann_path}")
    return data


def load_vlm(model_path: str, device: str, *, vision_tower_name: str, llm_name_or_path: Optional[str] = None):
    """Load JapaneseVLM from a checkpoint directory.

    model_path is expected to contain LLM weights (HF format) + mm_projector.bin + tokenizer.
    """
    from phase1.models.vlm import JapaneseVLM
    from phase1.utils.constants import IMAGE_END_TOKEN, IMAGE_TOKEN

    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True, trust_remote_code=True)

    # Ensure multimodal special tokens exist even when `model_path` is a plain LLM.
    # Without this, "<image>" may be split into multiple tokens and `image_token_id`
    # will never appear in `input_ids`, causing runtime errors.
    tokenizer.add_special_tokens({'additional_special_tokens': [IMAGE_TOKEN, IMAGE_END_TOKEN]})
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token

    # Fix: Use single device instead of "auto" to avoid device mismatch errors
    # in multi-GPU environments. Force all components to cuda:0.
    if device == "cuda":
        device_map = None  # Don't use auto device mapping
        target_device = torch.device("cuda:0")
    else:
        device_map = None
        target_device = torch.device(device)
    
    # Support adapter-only checkpoints by allowing a separate base LLM path.
    llm_name = llm_name_or_path or model_path
    model = JapaneseVLM.from_pretrained(
        model_path=model_path,
        llm_name_or_path=llm_name,
        vision_tower_name=vision_tower_name,
        tokenizer=tokenizer,
        device_map=device_map,
    )

    # Important: JapaneseVLM is a wrapper module.
    # Move all components to the target device to avoid device mismatch.
    if device == "cuda":
        # Move all components to cuda:0 explicitly
        model.vision_tower.to(target_device)
        model.vision_projector.to(target_device)
        model.llm.to(target_device)
        model.vision_projector.to(dtype=model.llm.dtype)
    else:
        model.to(device)

    model.eval()
    return model, tokenizer


@torch.inference_mode()
def generate_vlm_choice(model, prompt: str, pil_image, *, max_new_tokens: int) -> Tuple[str, Optional[str]]:
    from phase1.data.preprocessing import AnyResImageProcessor
    from phase1.utils.constants import IMAGE_TOKEN

    anyres = AnyResImageProcessor(
        processor=model.vision_tower.image_processor,
        patch_size=384,
        use_anyres_9=True,
    )

    pixel_values = anyres(pil_image, return_tensors="pt")  # [9, C, H, W]
    pixel_values = pixel_values.unsqueeze(0)  # [1, 9, C, H, W]

    # NOTE: Generation + regex extraction is fragile because the model may copy
    # option texts (including "(D)") into the output. Instead, score A/B/C/D by
    # next-token log-probability after the prompt.
    # Fix: Get device from model.llm to ensure consistency
    device = next(model.llm.parameters()).device
    prompt_with_image = f"{IMAGE_TOKEN}{prompt}"
    inputs = model.tokenizer(
        prompt_with_image,
        return_tensors="pt",
        padding=True,
    ).to(device)

    # Build multimodal embeddings (same idea as JapaneseVLM.generate)
    text_embeddings = model.llm.get_input_embeddings()(inputs.input_ids.to(device))
    dtype = text_embeddings.dtype
    image_features = model.encode_images(pixel_values.to(device)).to(dtype)
    num_image_tokens = image_features.shape[1]

    image_token_positions = (inputs.input_ids[0] == model.image_token_id).nonzero(as_tuple=True)[0]
    if len(image_token_positions) == 0:
        raise ValueError(
            "<image> token was not found in tokenized prompt. "
            "This usually means the tokenizer does not include the IMAGE_TOKEN as a special token."
        )
    image_pos = image_token_positions[0].item()
    before_image = text_embeddings[0, :image_pos]
    after_image = text_embeddings[0, image_pos + 1:]
    new_embeddings = torch.cat([before_image, image_features[0], after_image], dim=0).unsqueeze(0)

    before_mask = inputs.attention_mask[0, :image_pos]
    after_mask = inputs.attention_mask[0, image_pos + 1:]
    image_mask = torch.ones(num_image_tokens, dtype=inputs.attention_mask.dtype, device=device)
    new_attention_mask = torch.cat([before_mask, image_mask, after_mask], dim=0).unsqueeze(0)

    def score_candidate(candidate_text: str) -> float:
        cand_ids = model.tokenizer.encode(candidate_text, add_special_tokens=False)
        if not cand_ids:
            return float("-inf")

        cand_ids_t = torch.tensor(cand_ids, device=device, dtype=torch.long).unsqueeze(0)
        cand_emb = model.llm.get_input_embeddings()(cand_ids_t.to(device)).to(dtype)

        ext_emb = torch.cat([new_embeddings, cand_emb], dim=1)
        ext_mask = torch.cat(
            [new_attention_mask, torch.ones((1, len(cand_ids)), dtype=new_attention_mask.dtype, device=device)],
            dim=1,
        )

        out = model.llm(inputs_embeds=ext_emb, attention_mask=ext_mask, return_dict=True)
        logits = out.logits  # [1, L+k, V]

        base_len = new_embeddings.shape[1]
        start = base_len - 1
        end = start + len(cand_ids)
        step_logits = logits[0, start:end, :]
        log_probs = torch.log_softmax(step_logits, dim=-1)
        target = cand_ids_t[0]
        return float(log_probs.gather(1, target.unsqueeze(1)).sum().item())

    candidates = ["A", "B", "C", "D"]
    scores = {c: score_candidate(c) for c in candidates}
    best = max(scores.items(), key=lambda kv: kv[1])[0]

    # For compatibility with the existing result schema, use the selected letter
    # as raw_response.
    return best, best


def compute_metrics(predictions: List[str], labels: List[str]) -> Dict[str, float]:
    correct = sum(1 for p, l in zip(predictions, labels) if str(p).strip() == str(l).strip())
    accuracy = correct / len(predictions) if predictions else 0.0
    return {"accuracy": accuracy, "correct": correct, "total": len(predictions)}


def main() -> None:
    parser = argparse.ArgumentParser(description="JDocQA Evaluation (Generation-based)")
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--task", type=str, default="jdocqa")
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--output_dir", type=str, default="outputs/JDocQA")
    parser.add_argument("--n_shots", type=int, default=0)
    parser.add_argument("--use_cot", action="store_true")
    parser.add_argument("--use_chat_template", action="store_true")
    parser.add_argument("--vision_tower_name", type=str, default="google/siglip2-giant-opt-patch16-384")
    parser.add_argument("--dpi", type=int, default=150)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--llm_name_or_path", type=str, default=None,
                        help="(optional) base LLM name-or-path when using adapter-only checkpoints")
    args = parser.parse_args()

    config = EvalConfig(**vars(args))

    data = load_data(config.task, config.split, config.max_samples)
    model, _tokenizer = load_vlm(
        config.model_path,
        config.device,
        vision_tower_name=config.vision_tower_name,
        llm_name_or_path=config.llm_name_or_path,
    )

    predictions: List[str] = []
    labels: List[str] = []
    results: List[Dict[str, Any]] = []

    pdf_root = Path(__file__).parent / "dataset" / "pdf_files"

    for idx, item in enumerate(tqdm(data, desc=f"Evaluating {config.task}"), start=1):
        pdf_name = str(item.get("pdf_name", "")).strip()
        page_nums = _parse_page_numbers(item.get("question_page_number"))
        question = str(item.get("multiple_select_question", "")).strip()
        gold = str(item.get("multiple_select_answer", "")).strip().translate(_FULLWIDTH_MAP).upper()

        pdf_path = pdf_root / pdf_name
        prompt = _build_multiple_choice_prompt(question)

        raw_response = ""
        pred = None
        error = None
        try:
            if not pdf_path.exists():
                raise FileNotFoundError(f"PDF not found: {pdf_path}")

            pil_pages = [_render_pdf_page(pdf_path, p, dpi=config.dpi) for p in page_nums]
            pil_image = _stack_images_vertically(pil_pages)
            raw_response, pred = generate_vlm_choice(
                model,
                prompt,
                pil_image,
                max_new_tokens=config.max_new_tokens,
            )
        except Exception as e:
            error = f"{type(e).__name__}: {e}"

        predictions.append(pred or "")
        labels.append(gold)
        correct = (pred == gold)
        results.append(
            {
                "index": idx,
                "pdf_name": pdf_name,
                "question_page_number": item.get("question_page_number"),
                "question_page_numbers": page_nums,
                "multiple_select_question": question,
                "gold": gold,
                "pred": pred,
                "raw_response": raw_response,
                "correct": correct,
                "error": error,
            }
        )

    metrics = compute_metrics(predictions, labels)
    logger.info(f"Accuracy: {metrics['accuracy']:.2%} ({metrics['correct']}/{metrics['total']})")

    # Use the provided output_dir directly (already set to jdocqa by the script)
    output_root = Path(config.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = output_root / f"results_{timestamp}.json"

    output_data = {"config": vars(config), "metrics": metrics, "results": results}
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)

    logger.info(f"Results saved to {output_file}")


if __name__ == "__main__":
    main()
