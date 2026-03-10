#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""JP_Harness (simple, no YAML)

Evaluates bundled multiple-choice datasets matching the official
pfnet-research/japanese-lm-fin-harness prompt format (v0.0 default).

Official repo: https://github.com/pfnet-research/japanese-lm-fin-harness

Note: The official harness uses log-likelihood ranking (lm-eval multiple_choice).
This script uses text generation + parsing, which is a different evaluation paradigm
but uses the same prompt templates for fair comparison.

Supported tasks:
- cma_basics  (alphabet A-D answers, with 【選択肢】)
- fp2         (choice text answers, NO 【選択肢】 section)
- security_sales_1 (alphabet A-B answers, with 【選択肢】)
- cpa_audit   (alphabet A-F answers, with 【選択肢】)
- chabsa      (positive/negative sentiment)
"""

import argparse
import json
import logging
import os
import re
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm

HARNESS_ROOT = os.path.dirname(os.path.abspath(__file__))


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


SUPPORTED_TASKS = {
    "cma_basics": "jlm_fin_eval/datasets/cma_basics/data.json",
    "fp2": "jlm_fin_eval/datasets/fp2/data.json",
    "security_sales_1": "jlm_fin_eval/datasets/security_sales_1/data.json",
    "cpa_audit": "jlm_fin_eval/datasets/cpa/CPA_AUDIT.xlsx",
    "chabsa": "jlm_fin_eval/datasets/chabsa/chABSA-dataset",
}

# Tasks that use alphabet answers (A, B, C...) with 【選択肢】 section
# Matches official YAML: doc_to_target_alphabet, doc_to_choices_alphabet
_ALPHABET_TASKS = {"cma_basics", "cpa_audit", "security_sales_1"}

# fp2 uses choice text directly (no alphabet), no 【選択肢】 section
# Matches official YAML: doc_to_target_00, doc_to_choices_00


@dataclass
class EvalConfig:
    model_path: str
    task: str
    output_dir: str
    base_model_path: Optional[str] = None
    max_samples: Optional[int] = None
    max_new_tokens: int = 32
    temperature: float = 0.0
    top_p: float = 1.0
    do_sample: bool = False
    use_chat_template: bool = False
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    dtype: str = "bfloat16"


def parse_args() -> EvalConfig:
    parser = argparse.ArgumentParser(
        description="JP_Harness evaluator (official pfnet-research prompt format)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--task", type=str, required=True, choices=sorted(SUPPORTED_TASKS.keys()))
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--base_model_path", type=str, default=None,
                        help="Base model path for PEFT adapter checkpoints")
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--max_new_tokens", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--do_sample", action="store_true")
    parser.add_argument("--use_chat_template", action="store_true")
    parser.add_argument("--device", type=str, default=("cuda" if torch.cuda.is_available() else "cpu"))
    parser.add_argument(
        "--dtype",
        type=str,
        default="bfloat16",
        choices=["bfloat16", "float16", "float32"],
    )
    ns = parser.parse_args()
    return EvalConfig(**vars(ns))


def _dtype_from_str(dtype: str):
    if dtype == "bfloat16":
        return torch.bfloat16
    if dtype == "float16":
        return torch.float16
    return torch.float32


def _is_valid_hf_repo_id(path: str) -> bool:
    """Check if a string looks like a valid HuggingFace repo id (namespace/name)."""
    if os.path.isabs(path) or path.startswith("."):
        return False
    parts = path.split("/")
    return len(parts) == 2 and all(p and not p.startswith(".") for p in parts)


def _detect_peft_adapter(model_path: str) -> Optional[dict]:
    """Detect if model_path is a PEFT adapter (local or remote). Returns adapter_config dict or None."""
    is_local = os.path.isdir(model_path)
    if is_local:
        cfg_path = os.path.join(model_path, "adapter_config.json")
        if os.path.exists(cfg_path):
            with open(cfg_path, "r") as f:
                return json.load(f)
        return None

    # Remote: check HuggingFace hub
    try:
        from huggingface_hub import hf_hub_download
        cfg_local = hf_hub_download(repo_id=model_path, filename="adapter_config.json")
        with open(cfg_local, "r") as f:
            return json.load(f)
    except Exception:
        pass
    return None


# ============================================================================
# Data Loading
# ============================================================================
def load_task_data(task: str) -> List[Dict[str, Any]]:
    rel = SUPPORTED_TASKS[task]
    path = Path(HARNESS_ROOT) / rel
    if not path.exists():
        raise FileNotFoundError(
            f"Task data not found: {path}\n"
            f"Expected at: {path.resolve()}\n"
            f"HARNESS_ROOT: {HARNESS_ROOT}"
        )

    if path.is_dir():
        if task == "chabsa":
            return load_chabsa_dir(path)
        raise ValueError(f"Unsupported directory task data: {path}")

    if path.suffix.lower() == ".json":
        with open(path, "r", encoding="utf-8") as f:
            obj = json.load(f)
        data = obj.get("data")
        if not isinstance(data, list):
            raise ValueError(f"Invalid data.json format (missing list 'data'): {path}")
        logger.info(f"Loaded {len(data)} samples from {path}")
        return data

    if path.suffix.lower() in {".xlsx", ".xlsm", ".xls"}:
        return load_cpa_audit_xlsx(path)

    raise ValueError(f"Unsupported task data format: {path}")


def load_chabsa_dir(path: Path) -> List[Dict[str, Any]]:
    """Load chABSA json files (neutral polarity excluded, matching official)."""
    files = sorted(path.glob("*.json"))
    if not files:
        raise FileNotFoundError(
            f"No chABSA json files found under: {path}\n"
            "Expected *.json files (e.g., e00008_ann.json).\n"
            "Download from Kaggle: https://www.kaggle.com/datasets/takahirokubo0/chabsa"
        )

    samples: List[Dict[str, Any]] = []
    next_id = 0
    for data_file in files:
        with open(data_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        for row in data.get("sentences", []):
            sentence = str(row.get("sentence", "")).strip()
            if not sentence:
                continue
            for opinion_row in row.get("opinions", []):
                target = str(opinion_row.get("target", "")).strip()
                polarity = str(opinion_row.get("polarity", "")).strip().lower()
                if polarity not in {"positive", "negative"}:
                    continue

                answer = 0 if polarity == "positive" else 1
                samples.append(
                    {
                        "id": next_id,
                        "sentence": sentence,
                        "target": target,
                        "polarity": polarity,
                        "question": "",
                        "context": "",
                        "choices": [
                            {"id": 0, "text": "positive"},
                            {"id": 1, "text": "negative"},
                        ],
                        "answer": answer,
                    }
                )
                next_id += 1

    logger.info(f"Loaded {len(samples)} chabsa samples from {len(files)} files")
    return samples


def _is_missing_value(v: Any) -> bool:
    if v is None:
        return True
    s = str(v).strip()
    return s == "" or s.lower() == "nan"


def load_cpa_audit_xlsx(path: Path) -> List[Dict[str, Any]]:
    """Load CPA_AUDIT.xlsx (matching official cpa_audit.py loader)."""
    try:
        import pandas as pd
    except ImportError:
        raise RuntimeError(
            "pandas is required to load CPA_AUDIT.xlsx. Install: pip install pandas openpyxl"
        )

    df = pd.read_excel(path, index_col=0)

    samples: List[Dict[str, Any]] = []
    next_id = 0
    for row in df.to_dict(orient="records"):
        question = str(row.get("question", "")).strip()
        if _is_missing_value(question):
            continue

        abnormal = row.get("abnormal_flg", 0)
        try:
            if int(abnormal) == 1:
                continue
        except Exception:
            pass

        contexts: List[str] = []
        for key in ["ア", "イ", "ウ", "エ", "オ", "カ"]:
            v = row.get(key, "")
            if not _is_missing_value(v):
                contexts.append(f"{key}: {str(v)}")
        context = "\n".join(contexts)

        choices: List[Dict[str, Any]] = []
        for i in range(6):
            col_int = i + 1
            v = row.get(col_int)
            if v is None:
                v = row.get(str(col_int), "")
            if _is_missing_value(v):
                v = ""
            choices.append({"id": i, "text": str(v)})

        a_no = row.get("a_no")
        if _is_missing_value(a_no):
            continue
        try:
            answer = int(a_no) - 1
        except Exception:
            continue
        if not (0 <= answer < 6):
            continue

        samples.append(
            {
                "id": next_id,
                "question": question,
                "context": context,
                "choices": choices,
                "answer": answer,
            }
        )
        next_id += 1

    logger.info(f"Loaded {len(samples)} cpa_audit samples from {path}")
    return samples


# ============================================================================
# Prompt Construction (matching official v0.0 default YAML templates)
# ============================================================================

# Official YAML descriptions (used as prefix in lm-eval but we incorporate them)
_TASK_DESCRIPTIONS = {
    "cma_basics": "以下の問題の適切な答えを選択肢から選んでアルファベットで答えなさい。",
    "cpa_audit": "以下の問題の答えとして適切な記号の組み合わせを選択肢から選んでアルファベットで答えなさい。",
    "security_sales_1": "以下の問題の適切な答えを選択肢から選んでアルファベットで答えなさい。",
    "fp2": "以下の問題の適切な答えを選択肢から選んで１～４の数字で答えなさい。",
    "chabsa": "以下のセンテンスにおける、ターゲットのセンチメントをpositiveかnegativeで答えてください。",
}


def _doc_to_text_alphabet(sample: Dict[str, Any]) -> str:
    """Official doc_to_text_00 for cma_basics, cpa_audit, security_sales_1.

    Format:
    【問題】
    {question}
    {context}

    【選択肢】
    A: {choice_0}
    B: {choice_1}
    ...

    【答え】
    """
    doc_text = "【問題】\n" + sample["question"] + "\n"
    context = sample.get("context", "")
    if context:
        doc_text += context + "\n"
    doc_text += "\n【選択肢】\n"
    for choice in sample.get("choices", []):
        choice_id = choice["id"]
        choice_text = choice["text"]
        doc_text += chr(choice_id + 65) + ": " + str(choice_text) + "\n"
    doc_text += "\n【答え】\n"
    return doc_text


def _doc_to_text_fp2(sample: Dict[str, Any]) -> str:
    """Official doc_to_text_00 for fp2.

    NO 【選択肢】 section (choices are embedded in the context as fullwidth numbers).

    Format:
    【問題】
    {question}
    {context}

    【答え】
    """
    doc_text = "【問題】\n" + sample["question"] + "\n"
    context = sample.get("context", "")
    if context:
        doc_text += context + "\n"
    doc_text += "\n【答え】\n"
    return doc_text


def _doc_to_text_chabsa(sample: Dict[str, Any]) -> str:
    """Official chabsa YAML template.

    Format:
    センテンス: {sentence}
    ターゲット: {target}
    回答:
    """
    sentence = str(sample.get("sentence", "")).strip()
    target = str(sample.get("target", "")).strip()
    return f"センテンス: {sentence}\nターゲット: {target}\n回答:"


def build_prompt(task: str, sample: Dict[str, Any]) -> str:
    """Build prompt matching official v0.0 default YAML format.

    The official lm-eval format is: description + doc_to_text(doc)
    """
    description = _TASK_DESCRIPTIONS.get(task, "")
    prefix = description + "\n\n\n" if description else ""

    if task == "chabsa":
        return prefix + _doc_to_text_chabsa(sample)
    elif task == "fp2":
        return prefix + _doc_to_text_fp2(sample)
    else:
        # cma_basics, cpa_audit, security_sales_1
        return prefix + _doc_to_text_alphabet(sample)


def build_model_input(tokenizer, prompt: str, use_chat_template: bool) -> str:
    if not use_chat_template:
        return prompt
    messages = [
        {"role": "system", "content": "あなたは金融の専門知識を持つ有能なアシスタントです。"},
        {"role": "user", "content": prompt},
    ]
    try:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    except Exception:
        return prompt


# ============================================================================
# Answer Parsing
# ============================================================================
_FULLWIDTH_DIGITS = str.maketrans("０１２３４５６７８９", "0123456789")
_FULLWIDTH_ALPHA = str.maketrans("ＡＢＣＤＥＦ", "ABCDEF")


def _normalize(text: str) -> str:
    return text.translate(_FULLWIDTH_DIGITS).translate(_FULLWIDTH_ALPHA)


def parse_choice_id(text: str, choices: List[Dict[str, Any]], task: str) -> Optional[int]:
    """Parse model output to extract the chosen answer.

    Handles different answer formats per task:
    - cma_basics, cpa_audit, security_sales_1: Alphabet (A, B, C...)
    - fp2: Choice text (fullwidth numbers like "１", "２", "３", "４")
    - chabsa: Sentiment word ("positive", "negative")
    """
    if not text:
        return None

    n_choices = len(choices)
    cleaned = _normalize(text.strip())

    if task in _ALPHABET_TASKS:
        # Look for alphabet letter (A-F) — official answer format
        m = re.search(r"\b([A-F])\b", cleaned.upper())
        if m:
            idx = ord(m.group(1)) - 65  # A=0, B=1, ...
            if 0 <= idx < n_choices:
                return idx

        # Fallback: try first uppercase letter in the output
        for ch in cleaned.upper():
            if 'A' <= ch <= chr(64 + n_choices):
                return ord(ch) - 65

    elif task == "fp2":
        # fp2 uses choice text as target (e.g., "１", "２", "３", "４")
        # Try to match the raw choice text in the output
        for c in choices:
            ctext = str(c.get("text", "")).strip()
            if ctext and ctext in text:
                return c["id"]

        # Fallback: try numeric match (normalized fullwidth → halfwidth)
        m = re.search(r"(\d)", cleaned)
        if m:
            val = int(m.group(1))
            # fp2 choices are "１"=id0, "２"=id1, "３"=id2, "４"=id3
            # The numeric text is 1-based, so map to id
            for c in choices:
                ctext_norm = _normalize(str(c.get("text", "")).strip())
                if ctext_norm.isdigit() and int(ctext_norm) == val:
                    return c["id"]

    elif task == "chabsa":
        # Sentiment words: "positive" or "negative"
        cleaned_lower = cleaned.lower()
        # Check for exact word match
        if "positive" in cleaned_lower and "negative" not in cleaned_lower:
            return 0  # positive = id 0
        if "negative" in cleaned_lower and "positive" not in cleaned_lower:
            return 1  # negative = id 1
        # If both or neither, check which appears first
        pos_positive = cleaned_lower.find("positive")
        pos_negative = cleaned_lower.find("negative")
        if pos_positive != -1 and (pos_negative == -1 or pos_positive < pos_negative):
            return 0
        if pos_negative != -1:
            return 1

    # Generic fallback: try numeric choice id
    m = re.search(r"(\d+)", cleaned)
    if m:
        val = int(m.group(1))
        if 0 <= val < n_choices:
            return val

    # Handle symbol-based answers (○/×)
    if "○" in text or "×" in text:
        for c in choices:
            ctext = str(c.get("text", "")).strip()
            if ctext and ctext in text:
                return c["id"]

    return None


# ============================================================================
# Generation
# ============================================================================
@torch.no_grad()
def generate_one(
    model,
    tokenizer,
    prompt: str,
    *,
    config: EvalConfig,
) -> str:
    input_text = build_model_input(tokenizer, prompt, config.use_chat_template)
    max_pos = getattr(getattr(model, "config", None), "max_position_embeddings", 4096)
    max_input_length = max(512, max_pos - config.max_new_tokens)
    saved_side = getattr(tokenizer, "truncation_side", "right")
    tokenizer.truncation_side = "left"
    inputs = tokenizer(input_text, return_tensors="pt", truncation=True, max_length=max_input_length)
    tokenizer.truncation_side = saved_side
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    inputs.pop("token_type_ids", None)

    gen_kwargs = {
        "max_new_tokens": config.max_new_tokens,
        "min_new_tokens": 1,
        "do_sample": config.do_sample,
        "top_p": config.top_p,
        "pad_token_id": tokenizer.eos_token_id,
    }
    if config.do_sample:
        gen_kwargs["temperature"] = config.temperature

    gen_ids = model.generate(
        **inputs,
        **gen_kwargs,
    )

    new_tokens = gen_ids[0, inputs["input_ids"].shape[1] :]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


# ============================================================================
# Metrics
# ============================================================================
def compute_metrics(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    total = len(results)
    correct = sum(1 for r in results if r.get("correct") is True)
    acc = correct / total if total else 0.0
    return {"accuracy": acc, "correct": correct, "total": total}


def _binary_macro_f1(golds: List[int], preds: List[int]) -> float:
    def _f1_for_label(label: int) -> float:
        tp = sum(1 for g, p in zip(golds, preds) if g == label and p == label)
        fp = sum(1 for g, p in zip(golds, preds) if g != label and p == label)
        fn = sum(1 for g, p in zip(golds, preds) if g == label and p != label)
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        return (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    return 0.5 * (_f1_for_label(0) + _f1_for_label(1))


def compute_metrics_for_task(task: str, results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute task-specific metrics.

    Official metrics:
    - All tasks: accuracy
    - chabsa: macro_f1 * 1.5 (2class_adjusted_macro_f1_score_for_chabsa)
    """
    metrics = compute_metrics(results)
    if task != "chabsa":
        return metrics

    golds: List[int] = []
    preds: List[int] = []
    for r in results:
        label = r.get("label")
        pred = r.get("predicted")
        try:
            g = int(label)
        except Exception:
            continue
        if g not in (0, 1):
            continue
        if pred is None:
            p = 1 - g
        else:
            try:
                p = int(pred)
            except Exception:
                p = 1 - g
            if p not in (0, 1):
                p = 1 - g
        golds.append(g)
        preds.append(p)

    if golds:
        macro_f1 = _binary_macro_f1(golds, preds)
        metrics["macro_f1"] = macro_f1
        metrics["macro_f1_adjusted"] = macro_f1 * 1.5

    return metrics


# ============================================================================
# Output
# ============================================================================
def save_output(config: EvalConfig, metrics: Dict[str, Any], results: List[Dict[str, Any]]) -> str:
    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_name = Path(config.model_path).name
    out_path = out_dir / f"jp_harness_{config.task}_{model_name}_{timestamp}.json"
    payload = {
        "config": asdict(config),
        "metrics": metrics,
        "results": results,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    logger.info(f"Results saved to {out_path}")
    return str(out_path)


# ============================================================================
# Main
# ============================================================================
def main() -> None:
    config = parse_args()

    # Always work relative to HARNESS_ROOT for predictable data paths
    os.chdir(HARNESS_ROOT)

    data = load_task_data(config.task)
    if config.max_samples is not None:
        data = data[: config.max_samples]

    logger.info("=" * 60)
    logger.info("JP_Harness evaluation (official pfnet-research prompt format)")
    logger.info(f"Task: {config.task}")
    logger.info(f"Model: {config.model_path}")
    logger.info(f"Samples: {len(data)}")
    logger.info(f"Output dir: {config.output_dir}")
    logger.info("=" * 60)

    adapter_cfg = _detect_peft_adapter(config.model_path)
    is_peft = adapter_cfg is not None

    if is_peft:
        try:
            from peft import PeftModel
        except ImportError:
            raise ImportError("PEFT is required for adapter models. Install: pip install peft")

        base_path = config.base_model_path
        if base_path is None:
            base_path = adapter_cfg.get("base_model_name_or_path")

        # Validate base_path is usable (not an ABCI local path etc.)
        if base_path and not os.path.isdir(base_path) and not _is_valid_hf_repo_id(base_path):
            logger.warning(
                f"base_model_name_or_path in adapter_config.json is not a valid HF repo ID "
                f"or local directory: '{base_path}'. Falling back to 'llm-jp/llm-jp-4-8b'."
            )
            base_path = "llm-jp/llm-jp-4-8b"

        if base_path is None:
            raise ValueError("PEFT adapter detected but no base model path. Use --base_model_path.")

        logger.info(f"Loading base model: {base_path}")
        tokenizer = AutoTokenizer.from_pretrained(config.model_path, trust_remote_code=True)
        base_model = AutoModelForCausalLM.from_pretrained(
            base_path,
            trust_remote_code=True,
            torch_dtype=_dtype_from_str(config.dtype),
            device_map="auto" if config.device.startswith("cuda") else None,
        )
        logger.info(f"Loading PEFT adapter: {config.model_path}")
        model = PeftModel.from_pretrained(base_model, config.model_path)
        logger.info("Merging adapter weights ...")
        model = model.merge_and_unload()

        if tokenizer.chat_template is None:
            base_tokenizer = AutoTokenizer.from_pretrained(base_path, trust_remote_code=True)
            if base_tokenizer.chat_template:
                tokenizer.chat_template = base_tokenizer.chat_template
    else:
        tokenizer = AutoTokenizer.from_pretrained(config.model_path, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            config.model_path,
            trust_remote_code=True,
            torch_dtype=_dtype_from_str(config.dtype),
            device_map="auto" if config.device.startswith("cuda") else None,
        )

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    if not config.device.startswith("cuda"):
        model.to(torch.device(config.device))
    model.eval()

    per_sample: List[Dict[str, Any]] = []
    for sample in tqdm(data, desc=f"eval:{config.task}"):
        sid = sample.get("id")
        prompt = build_prompt(config.task, sample)
        choices = sample.get("choices", [])
        label = sample.get("answer")

        generated = ""
        predicted: Optional[int] = None
        error: Optional[str] = None
        try:
            generated = generate_one(model, tokenizer, prompt, config=config)
            predicted = parse_choice_id(generated, choices, config.task)
        except Exception as e:
            error = str(e)

        correct = (predicted is not None) and (label is not None) and (int(predicted) == int(label))

        per_sample.append(
            {
                "id": sid,
                "question": sample.get("question", ""),
                "context": sample.get("context", ""),
                "sentence": sample.get("sentence", ""),
                "target": sample.get("target", ""),
                "polarity": sample.get("polarity", ""),
                "choices": choices,
                "label": label,
                "generated": generated,
                "predicted": predicted,
                "correct": bool(correct),
                "error": error,
                "comment": sample.get("comment", ""),
            }
        )

    metrics = compute_metrics_for_task(config.task, per_sample)
    logger.info(f"Accuracy: {metrics['accuracy']:.4f} ({metrics['correct']}/{metrics['total']})")
    if "macro_f1" in metrics:
        logger.info(f"Macro F1: {metrics['macro_f1']:.4f}")
        logger.info(f"Macro F1 (adjusted x1.5): {metrics['macro_f1_adjusted']:.4f}")
    save_output(config, metrics, per_sample)


if __name__ == "__main__":
    main()
