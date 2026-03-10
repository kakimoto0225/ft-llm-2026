#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
eval_mgsm_ja.py

Evaluation script for MGSM Japanese (Multilingual Grade School Math).
Tests LLM mathematical reasoning capabilities in Japanese.

Dataset: juletxara/mgsm (config: ja)
- 8 training examples (with CoT reasoning, used as few-shot exemplars)
- 250 test problems

Evaluation Methodology:
- Few-shot Chain-of-Thought (CoT) prompting (default: 8-shot, using train split)
- Answer extraction from "答えは <number>" or last number
- Exact match accuracy metric

Reference:
- Paper: "Language Models are Multilingual Chain-of-Thought Reasoners"
  (Shi et al., 2022) - arXiv: https://arxiv.org/abs/2210.03057

Usage:
    python eval/gsm8k/eval_mgsm_ja.py \
        --model_path /path/to/model \
        --output_dir ./eval_results/mgsm_ja \
        --n_shots 8
"""

import argparse
import json
import logging
import os
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.generation.stopping_criteria import StoppingCriteria, StoppingCriteriaList

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


class StopOnTokenSequences(StoppingCriteria):
    def __init__(self, stop_token_seqs: List[List[int]]):
        self.stop_token_seqs = [seq for seq in stop_token_seqs if seq]

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        if not self.stop_token_seqs:
            return False
        for seq in self.stop_token_seqs:
            if input_ids.shape[1] >= len(seq):
                if input_ids[0, -len(seq):].tolist() == seq:
                    return True
        return False


SYSTEM_PROMPT_JA = (
    "あなたは数学の問題を段階的に解く親切なアシスタントです。"
    "推論を明確に示し、最後に「答えは <数字>」で終えてください。"
)


# ============================================================================
# Answer Extraction
# ============================================================================

def normalize_number(num_str: str) -> str:
    """Normalize number string for comparison."""
    if not num_str:
        return ""
    # Fullwidth -> ASCII
    fw_map = str.maketrans("０１２３４５６７８９", "0123456789")
    cleaned = num_str.strip().translate(fw_map)
    cleaned = cleaned.replace("$", "").replace(",", "").replace("、", "").replace("，", "")
    try:
        num = float(cleaned)
        if num == int(num):
            return str(int(num))
        return str(num)
    except ValueError:
        return cleaned


def extract_answer(text: str) -> Optional[str]:
    """Extract numerical answer from Japanese model output."""
    if not text:
        return None

    text = text.strip()

    # Japanese CoT format: 答えは <number>
    patterns_ja = [
        r"答え\s*[:：は]\s*([-+]?\d[\d,.]*)",
        r"答え\s*([-+]?\d[\d,.]*)",
        r"(?:したがって|よって|つまり|ゆえに|以上から)\s*[\s、,]*\s*([-+]?\d[\d,.]*)",
    ]
    for pat in patterns_ja:
        m = re.search(pat, text)
        if m:
            return normalize_number(m.group(1))

    # English fallbacks
    patterns_en = [
        r"####\s*([-+]?\d[\d,.]*)",
        r"[Tt]he answer is\s*([-+]?\$?\d[\d,.]*)",
    ]
    for pat in patterns_en:
        m = re.search(pat, text)
        if m:
            return normalize_number(m.group(1))

    # Last number
    matches = re.findall(r"([-+]?\d{1,3}(?:[,，]\d{3})*(?:\.\d+)?|\d+\.?\d*)", text)
    if matches:
        return normalize_number(matches[-1])

    return None


def is_correct(prediction: str, reference: int) -> bool:
    """Check if prediction matches reference."""
    if prediction is None:
        return False
    pred_norm = normalize_number(prediction)
    ref_norm = str(reference)
    if pred_norm == ref_norm:
        return True
    try:
        return abs(float(pred_norm) - float(ref_norm)) < 1e-6
    except ValueError:
        return False


# ============================================================================
# Dataset Loading
# ============================================================================

def load_mgsm_dataset(
    split: str = "test",
    max_samples: Optional[int] = None,
    cache_dir: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Load MGSM Japanese dataset from HuggingFace."""
    from datasets import load_dataset

    logger.info(f"Loading MGSM Japanese dataset (split={split}) ...")
    ds = load_dataset("juletxara/mgsm", "ja", split=split, cache_dir=cache_dir)

    samples = []
    for i, item in enumerate(ds):
        if max_samples and i >= max_samples:
            break
        samples.append({
            "id": i,
            "question": item["question"],
            "answer_text": item.get("answer"),  # CoT reasoning (train only)
            "answer_number": item["answer_number"],  # Ground truth integer
        })

    logger.info(f"Loaded {len(samples)} samples from MGSM-ja {split}")
    return samples


def get_few_shot_examples(
    n_shots: int = 8,
    cache_dir: Optional[str] = None,
) -> List[Dict[str, str]]:
    """Get few-shot examples from MGSM-ja train split (human-written CoT)."""
    from datasets import load_dataset

    ds = load_dataset("juletxara/mgsm", "ja", split="train", cache_dir=cache_dir)
    examples = []
    for i, item in enumerate(ds):
        if i >= n_shots:
            break
        answer_text = item.get("answer") or ""
        # Ensure answer ends with the numeric answer
        if answer_text and not re.search(r"答え\s*[:：は]", answer_text):
            answer_text = answer_text.rstrip() + f"\n答えは {item['answer_number']}"
        examples.append({
            "question": item["question"],
            "answer": answer_text,
            "answer_number": item["answer_number"],
        })
    return examples


# ============================================================================
# Prompt Construction
# ============================================================================

def build_chat_prompt(
    question: str,
    examples: List[Dict[str, str]],
    tokenizer,
) -> str:
    """Build chat-formatted prompt for instruction-tuned models."""
    instruction = "次の数学の問題を段階的に解いてください。"
    messages = [{"role": "system", "content": SYSTEM_PROMPT_JA}]

    for ex in examples:
        messages.append({"role": "user", "content": f"{instruction}\n\n{ex['question']}"})
        messages.append({"role": "assistant", "content": ex["answer"]})

    messages.append({"role": "user", "content": f"{instruction}\n\n{question}"})

    if hasattr(tokenizer, "apply_chat_template"):
        try:
            return tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
            )
        except Exception as e:
            logger.warning(f"Chat template failed: {e}, using plain format")

    return build_plain_prompt(question, examples)


def build_plain_prompt(
    question: str,
    examples: List[Dict[str, str]],
) -> str:
    """Build plain text prompt."""
    instruction = "次の数学の問題を段階的に解いてください。"
    parts = [SYSTEM_PROMPT_JA, ""]

    for ex in examples:
        parts.append(f"{instruction}\n\n{ex['question']}")
        parts.append(ex["answer"])
        parts.append("")

    parts.append(f"{instruction}\n\n{question}")
    parts.append("")
    return "\n".join(parts)


# ============================================================================
# Model Loading
# ============================================================================

def _is_valid_hf_repo_id(path: str) -> bool:
    """Check if a string looks like a valid HuggingFace repo id (namespace/name)."""
    if os.path.isabs(path) or path.startswith("."):
        return False
    parts = path.split("/")
    return len(parts) == 2 and all(p and not p.startswith(".") for p in parts)


def _detect_peft_adapter(model_path: str) -> Optional[dict]:
    """Detect if model_path is a PEFT adapter (local or remote). Returns adapter_config dict or None."""
    if os.path.isdir(model_path):
        cfg_path = os.path.join(model_path, "adapter_config.json")
        if os.path.exists(cfg_path):
            with open(cfg_path, "r") as f:
                return json.load(f)
        return None
    try:
        from huggingface_hub import hf_hub_download
        cfg_local = hf_hub_download(repo_id=model_path, filename="adapter_config.json")
        with open(cfg_local, "r") as f:
            return json.load(f)
    except Exception:
        pass
    return None


def load_model_and_tokenizer(
    model_path: str,
    torch_dtype: str = "auto",
    use_flash_attention: bool = False,
    base_model_path: Optional[str] = None,
) -> Tuple[Any, Any]:
    """Load model and tokenizer (with PEFT/LoRA support, local and remote)."""
    adapter_cfg = _detect_peft_adapter(model_path)
    is_peft = adapter_cfg is not None

    if torch_dtype == "auto":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    elif torch_dtype == "bf16":
        dtype = torch.bfloat16
    elif torch_dtype == "fp16":
        dtype = torch.float16
    else:
        dtype = torch.float32

    model_kwargs = {"trust_remote_code": True, "torch_dtype": dtype, "device_map": "auto"}

    if use_flash_attention:
        try:
            import flash_attn  # noqa: F401
            model_kwargs["attn_implementation"] = "flash_attention_2"
        except ImportError:
            pass

    if is_peft:
        from peft import PeftModel

        if base_model_path is None:
            base_model_path = adapter_cfg.get("base_model_name_or_path")

        # Validate base_model_path is usable
        if base_model_path and not os.path.isdir(base_model_path) and not _is_valid_hf_repo_id(base_model_path):
            logger.warning(
                f"base_model_name_or_path is not a valid HF repo ID or local directory: "
                f"'{base_model_path}'. Falling back to 'llm-jp/llm-jp-4-8b'."
            )
            base_model_path = "llm-jp/llm-jp-4-8b"

        if not base_model_path:
            raise ValueError("PEFT adapter detected but no base model path. Use --base_model_path.")

        logger.info(f"Loading base model: {base_model_path}")
        base_model = AutoModelForCausalLM.from_pretrained(base_model_path, **model_kwargs)
        model = PeftModel.from_pretrained(base_model, model_path)
        model = model.merge_and_unload()
        tokenizer_path = model_path
    else:
        model = AutoModelForCausalLM.from_pretrained(model_path, **model_kwargs)
        tokenizer_path = model_path

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model.eval()
    return model, tokenizer


# ============================================================================
# Generation
# ============================================================================

@torch.inference_mode()
def generate_answer(model, tokenizer, prompt: str, max_new_tokens: int = 512) -> str:
    """Generate answer from model."""
    # Left-truncate to preserve the question at the end of the prompt
    max_pos = getattr(getattr(model, "config", None), "max_position_embeddings", 4096)
    max_input_length = max(512, max_pos - max_new_tokens)
    saved_side = getattr(tokenizer, "truncation_side", "right")
    tokenizer.truncation_side = "left"
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=max_input_length)
    tokenizer.truncation_side = saved_side
    device = next(model.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items() if k != "token_type_ids"}

    stop_sequences = ["質問:", "問題:", "\n\n\n", "</s>", "<|im_end|>", "<|endoftext|>"]
    stop_token_seqs = []
    for seq in stop_sequences:
        tokens = tokenizer.encode(seq, add_special_tokens=False)
        if tokens:
            stop_token_seqs.append(tokens)

    outputs = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
        stopping_criteria=StoppingCriteriaList([StopOnTokenSequences(stop_token_seqs)]),
    )

    input_length = inputs["input_ids"].shape[1]
    generated_text = tokenizer.decode(outputs[0, input_length:], skip_special_tokens=True)

    for seq in stop_sequences:
        if seq in generated_text:
            generated_text = generated_text.split(seq)[0]

    return generated_text.strip()


# ============================================================================
# Evaluation
# ============================================================================

def evaluate_mgsm(
    model,
    tokenizer,
    samples: List[Dict[str, Any]],
    examples: List[Dict[str, str]],
    use_chat_template: bool = True,
    max_new_tokens: int = 512,
    output_dir: str = "./eval_results/mgsm_ja",
) -> Dict[str, Any]:
    """Evaluate model on MGSM-ja samples."""
    os.makedirs(output_dir, exist_ok=True)

    results = []
    correct_count = 0
    total_count = 0

    logger.info(f"Evaluating {len(samples)} samples with {len(examples)}-shot CoT")

    for sample in tqdm(samples, desc="Evaluating MGSM-ja"):
        try:
            if use_chat_template:
                prompt = build_chat_prompt(sample["question"], examples, tokenizer)
            else:
                prompt = build_plain_prompt(sample["question"], examples)

            generated = generate_answer(model, tokenizer, prompt, max_new_tokens)
            pred_answer = extract_answer(generated)
            ref = sample["answer_number"]
            correct = is_correct(pred_answer, ref)

            if correct:
                correct_count += 1
            total_count += 1

            results.append({
                "id": sample["id"],
                "question": sample["question"],
                "reference": ref,
                "generated": generated,
                "predicted": pred_answer,
                "correct": correct,
            })
        except Exception as e:
            logger.warning(f"Error on sample {sample.get('id', '?')}: {e}")
            results.append({
                "id": sample.get("id", -1),
                "question": sample.get("question", ""),
                "reference": sample.get("answer_number", ""),
                "generated": "",
                "predicted": None,
                "correct": False,
                "error": str(e),
            })
            total_count += 1

    accuracy = correct_count / total_count if total_count > 0 else 0.0
    metrics = {
        "accuracy": accuracy,
        "correct": correct_count,
        "total": total_count,
        "n_shots": len(examples),
        "use_chat_template": use_chat_template,
    }

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(output_dir, f"mgsm_ja_results_{timestamp}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"metrics": metrics, "results": results}, f, ensure_ascii=False, indent=2)

    logger.info("=" * 60)
    logger.info("MGSM Japanese Evaluation Results")
    logger.info("=" * 60)
    logger.info(f"Accuracy: {accuracy:.4f} ({correct_count}/{total_count})")
    logger.info(f"Results saved to {out_path}")
    logger.info("=" * 60)

    return {"metrics": metrics, "results": results}


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Evaluate LLM on MGSM Japanese math benchmark",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--base_model_path", type=str, default=None)
    parser.add_argument("--torch_dtype", type=str, default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    parser.add_argument("--use_flash_attention", action="store_true")
    parser.add_argument("--n_shots", type=int, default=8, help="Few-shot examples (0-8)")
    parser.add_argument("--use_chat_template", action="store_true", default=True)
    parser.add_argument("--no_chat_template", action="store_true")
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--output_dir", type=str, default="./eval_results/mgsm_ja")
    parser.add_argument("--cache_dir", type=str, default=None)
    args = parser.parse_args()

    use_chat_template = args.use_chat_template and not args.no_chat_template

    logger.info("=" * 60)
    logger.info("MGSM Japanese Evaluation")
    logger.info(f"Model: {args.model_path}")
    logger.info(f"Few-shot: {args.n_shots}")
    logger.info(f"Chat template: {use_chat_template}")
    logger.info("=" * 60)

    model, tokenizer = load_model_and_tokenizer(
        args.model_path,
        torch_dtype=args.torch_dtype,
        use_flash_attention=args.use_flash_attention,
        base_model_path=args.base_model_path,
    )

    samples = load_mgsm_dataset("test", args.max_samples, args.cache_dir)
    examples = get_few_shot_examples(args.n_shots, args.cache_dir)

    evaluate_mgsm(
        model, tokenizer, samples, examples,
        use_chat_template=use_chat_template,
        max_new_tokens=args.max_new_tokens,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
