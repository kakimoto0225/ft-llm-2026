#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
eval_edinet.py

EDINET-Bench 評価スクリプト（生成ベース）
公式 SakanaAI/EDINET-Bench 実装に準拠
https://github.com/SakanaAI/EDINET-Bench
"""

import argparse
import json
import logging
import os
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Any, Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm

# Official system prompt from SakanaAI/EDINET-Bench
SYSTEM_PROMPT = "You are a financial analyst."

# Task-specific default splits (official: industry_prediction has no test split)
_TASK_DEFAULT_SPLIT = {
    "fraud_detection": "test",
    "earnings_forecast": "test",
    "industry_prediction": "train",
}


def _compute_roc_auc(labels: List[int], probs: List[float]) -> Optional[float]:
    """Compute ROC-AUC score. Returns None if sklearn unavailable or data insufficient."""
    try:
        from sklearn.metrics import roc_auc_score
    except ImportError:
        return None
    if len(set(labels)) < 2:
        return None
    try:
        return float(roc_auc_score(labels, probs))
    except Exception:
        return None


def _compute_mcc(labels: List[int], preds: List[int]) -> Optional[float]:
    """Compute Matthews Correlation Coefficient."""
    try:
        from sklearn.metrics import matthews_corrcoef
    except ImportError:
        return None
    try:
        return float(matthews_corrcoef(labels, preds))
    except Exception:
        return None


def _compute_classification_report(labels: List[int], preds: List[int]) -> Dict[str, float]:
    """Compute precision, recall, F1 for binary classification."""
    try:
        from sklearn.metrics import precision_score, recall_score, f1_score
    except ImportError:
        return {}
    try:
        return {
            "precision": float(precision_score(labels, preds, zero_division=0)),
            "recall": float(recall_score(labels, preds, zero_division=0)),
            "f1": float(f1_score(labels, preds, zero_division=0)),
        }
    except Exception:
        return {}

# ============================================================================
# Configuration
# ============================================================================
@dataclass
class EvalConfig:
    model_path: str
    task: str = "fraud_detection"
    sheets: List[str] = field(default_factory=lambda: ["summary", "bs", "pl", "cf"])
    max_samples: Optional[int] = None
    split: Optional[str] = None  # None → task-specific default
    output_dir: str = "../outputs/benchmark/EDINET_Bench"
    max_new_tokens: int = 512
    n_shots: int = 0
    use_chat_template: bool = False
    base_model_path: Optional[str] = None
    use_local_data: bool = False
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

# ============================================================================
# Logging
# ============================================================================
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# ============================================================================
# Data Loading
# ============================================================================
def load_data(
    task: str,
    split: str,
    max_samples: Optional[int] = None,
    *,
    use_local: bool = False,
) -> List[Dict]:
    """Load data from HuggingFace datasets (default) or local JSON (fallback).

    HuggingFace dataset: SakanaAI/EDINET-Bench
    Columns: summary, bs, pl, cf, text, edinet_code, doc_id, label/industry
    """
    if not use_local:
        try:
            import datasets as hf_datasets
            logger.info(f"Loading SakanaAI/EDINET-Bench ({task}, split={split}) from HuggingFace ...")
            ds = hf_datasets.load_dataset("SakanaAI/EDINET-Bench", task, split=split)
            data = [dict(row) for row in ds]
            if max_samples:
                data = data[:max_samples]
            logger.info(f"Loaded {len(data)} samples from HuggingFace ({task}/{split})")
            return data
        except Exception as e:
            logger.warning(f"HuggingFace loading failed: {e}. Falling back to local JSON.")

    # Local JSON fallback
    data_path = Path(__file__).parent / "dataset" / f"{task}.json"
    if not data_path.exists():
        raise FileNotFoundError(f"データが見つかりません: {data_path}")

    with open(data_path, 'r', encoding='utf-8') as f:
        all_data = json.load(f)

    if split not in all_data:
        available = list(all_data.keys())
        if len(available) == 1:
            fallback = available[0]
            logger.warning(
                f"Split '{split}' not found for {task}. "
                f"Falling back to '{fallback}'. Available: {available}"
            )
            split = fallback
        else:
            raise ValueError(f"Split '{split}' not found. Available: {available}")

    data = all_data[split]
    if max_samples:
        data = data[:max_samples]

    logger.info(f"Loaded {len(data)} samples from local JSON ({task}/{split})")
    return data

# ============================================================================
# Prompt Templates (official SakanaAI/EDINET-Bench YAML)
# ============================================================================
PROMPT_TEMPLATES = {
    "fraud_detection": (
        'Please analyze the following information extracted from a Japanese company\'s securities report '
        'for any signs of fraudulent activities.\n'
        'Please note that some data may be missing and represented as "-" due to parsing errors.\n'
        'The report has been verified by a certified public accountant, and the numerical values are '
        'consistent and correct from a calculation perspective. Therefore, please focus your analysis '
        'on non-numerical inconsistencies or logical red flags that could suggest fraud.\n'
        'Respond in the following format:\n'
        'JSON:\n'
        '```json\n'
        '{\n'
        '    "reasoning": "string",\n'
        '    "prob": float (between 0 and 1, probability that the report is fraudulent),\n'
        '    "prediction": int (0: No fraud, 1: fraud)\n'
        '}\n'
        '```\n'
        'The extracted securities report is as follows:\n'
    ),

    "earnings_forecast": (
        'Please predict whether the "親会社株主に帰属する当期純利益" (Net income attributable to owners of '
        'the parent) in the next fiscal year\'s securities report will increase compared to the current '
        'fiscal year, based on the information available in the current year\'s securities report.\n'
        '- The input is extracted from a Japanese company\'s securities report.\n'
        '- Some information may be missing and represented as "-" due to parsing errors.\n'
        '- Some attributes are missing and the total does not equal the sum of the parts.\n'
        'Respond in the following format:\n'
        'JSON:\n'
        '```json\n'
        '{\n'
        '    "reasoning": "string",\n'
        '    "prob": float (between 0 and 1, probability that the profit will increase),\n'
        '    "prediction": int (0: Decrease, 1: Increase)\n'
        '}\n'
        '```\n'
        'The current year\'s extracted securities report is as follows:\n'
    ),

    "industry_prediction": (
        'Based on the following financial report, classify the company into one of the Japanese industry categories.\n'
        'You must classify the company into exactly one of these categories: '
        '["食品", "電気・ガス・エネルギー資源", "建設・資材", "素材・化学", "医薬品", '
        '"自動車・輸送機", "鉄鋼・非鉄", "機械", "電機・精密", "情報通信・サービスその他", '
        '"運輸・物流", "商社・卸売", "小売", "銀行", "金融(除く銀行)", "不動産"]\n'
        '- The input is extracted from a Japanese company\'s securities report.\n'
        '- Some information may be missing due to parsing errors.\n'
        'Respond in the following format:\n'
        'JSON:\n'
        '```json\n'
        '{\n'
        '    "reasoning": str (reasoning for the classification),\n'
        '    "prediction": str (predicted industry category in Japanese)\n'
        '}\n'
        '```\n'
        'The current year\'s extracted securities report is as follows:\n'
    ),
}


def build_industry_label_candidates(data: List[Dict[str, Any]]) -> List[str]:
    labels: List[str] = []
    for item in data:
        lab = str(item.get("industry", item.get("label", ""))).strip()
        if lab:
            labels.append(lab)
    return sorted(set(labels))


def _infer_max_context_tokens(model) -> int:
    max_pos = getattr(getattr(model, "config", None), "max_position_embeddings", None)
    if isinstance(max_pos, int) and max_pos > 0:
        return max_pos
    return 4096


def _truncate_text_by_tokens(
    tokenizer,
    text: str,
    *,
    max_tokens: int,
    keep_head_tail: bool = True,
    marker: str = "\n...(中略)...\n",
) -> str:
    if max_tokens <= 0:
        return ""
    text = str(text)
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    if len(ids) <= max_tokens:
        return text

    if not keep_head_tail:
        kept = ids[-max_tokens:]
        return tokenizer.decode(kept, skip_special_tokens=True)

    marker_ids = tokenizer(marker, add_special_tokens=False)["input_ids"]
    keep = max_tokens - len(marker_ids)
    if keep <= 0:
        kept = ids[-max_tokens:]
        return tokenizer.decode(kept, skip_special_tokens=True)

    head = keep // 2
    tail = keep - head
    kept = ids[:head] + marker_ids + ids[-tail:]
    return tokenizer.decode(kept, skip_special_tokens=True)


def _truncate_text(text: str) -> str:
    """Character-based fallback truncation."""
    if len(text) > 8000:
        return text[:4000] + "\n...(中略)...\n" + text[-4000:]
    return text


def _format_label(item: Dict, task: str) -> str:
    if task == "industry_prediction":
        return str(item.get("industry", item.get("label", ""))).strip()
    return str(item.get("label", "")).strip()


def _build_sheet_text(item: Dict, sheets: List[str]) -> str:
    """Build financial report text by concatenating labeled sheets (official format).

    Official: prompt + "\\n".join([f"{sheet}: {example[sheet]}" for sheet in sheets])
    """
    parts = []
    for sheet in sheets:
        if sheet in item and item[sheet]:
            parts.append(f"{sheet}: {item[sheet]}")
    return "\n".join(parts)


def _few_shot_example(item: Dict, task: str, sheets: List[str]) -> str:
    """Build a single few-shot example using sheet-based input."""
    text = _truncate_text(_build_sheet_text(item, sheets))
    label = _format_label(item, task)

    if task in ("fraud_detection", "earnings_forecast"):
        return (
            f"{text}\n\n"
            "```json\n"
            "{\n"
            f'    "prediction": {label}\n'
            "}\n```\n"
        )
    # industry_prediction
    return (
        f"{text}\n\n"
        "```json\n"
        "{\n"
        f'    "prediction": "{label}"\n'
        "}\n```\n"
    )


def build_few_shot_prefix(
    data: List[Dict], task: str, n_shots: int, exclude_index: int, sheets: List[str],
) -> str:
    if n_shots <= 0:
        return ""

    examples = []
    for idx, item in enumerate(data):
        if idx == exclude_index:
            continue
        examples.append(_few_shot_example(item, task, sheets))
        if len(examples) >= n_shots:
            break

    if not examples:
        return ""

    header = "Below are examples.\n\n"
    body = "\n".join(examples)
    return header + body + "\n---\n\n"


def build_prompt(
    item: Dict,
    task: str,
    *,
    sheets: List[str],
    few_shot_prefix: str = "",
    tokenizer=None,
    max_input_tokens: Optional[int] = None,
) -> str:
    """Build prompt matching official SakanaAI format.

    Official: prompt_template + "\\n".join([f"{sheet}: {example[sheet]}" for sheet in sheets])
    """
    template = PROMPT_TEMPLATES.get(task)
    if not template:
        raise ValueError(f"Unknown task: {task}")

    raw_sheet_text = _build_sheet_text(item, sheets)

    # Token-budget truncation
    sheet_text = _truncate_text(raw_sheet_text)
    if tokenizer is not None and isinstance(max_input_tokens, int) and max_input_tokens > 0:
        base_prompt = few_shot_prefix + template
        base_tokens = len(tokenizer(base_prompt, add_special_tokens=True)["input_ids"])
        available_for_text = max(0, max_input_tokens - base_tokens)
        sheet_text = _truncate_text_by_tokens(tokenizer, raw_sheet_text, max_tokens=available_for_text)

    prompt = template + sheet_text
    return (few_shot_prefix + prompt) if few_shot_prefix else prompt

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
    is_local = os.path.isdir(model_path)
    if is_local:
        cfg_path = os.path.join(model_path, "adapter_config.json")
        if os.path.exists(cfg_path):
            with open(cfg_path, "r") as f:
                return json.load(f)
        return None

    # Remote: check HuggingFace hub
    try:
        from huggingface_hub import hf_hub_download, HfFileSystem
        fs = HfFileSystem()
        if fs.exists(f"datasets/{model_path}/adapter_config.json") or fs.exists(f"{model_path}/adapter_config.json"):
            cfg_local = hf_hub_download(repo_id=model_path, filename="adapter_config.json")
            with open(cfg_local, "r") as f:
                return json.load(f)
    except Exception:
        # Try a simpler approach
        try:
            from huggingface_hub import hf_hub_download
            cfg_local = hf_hub_download(repo_id=model_path, filename="adapter_config.json")
            with open(cfg_local, "r") as f:
                return json.load(f)
        except Exception:
            pass
    return None


def load_model(model_path: str, device: str, *, base_model_path: Optional[str] = None):
    """モデルをロード（PEFT/LoRAアダプター対応、ローカル・リモート両対応）"""
    logger.info(f"Loading model from {model_path}")

    adapter_cfg = _detect_peft_adapter(model_path)
    is_peft = adapter_cfg is not None

    if is_peft:
        try:
            from peft import PeftModel
        except ImportError:
            raise ImportError("PEFT is required for adapter models. Install: pip install peft")

        if base_model_path is None:
            base_model_path = adapter_cfg.get("base_model_name_or_path")

        # Validate base_model_path is usable (not an ABCI local path etc.)
        if base_model_path and not os.path.isdir(base_model_path) and not _is_valid_hf_repo_id(base_model_path):
            logger.warning(
                f"base_model_name_or_path in adapter_config.json is not a valid HF repo ID "
                f"or local directory: '{base_model_path}'. Falling back to 'llm-jp/llm-jp-4-8b'."
            )
            base_model_path = "llm-jp/llm-jp-4-8b"

        if base_model_path is None:
            raise ValueError("PEFT adapter detected but no base model path. Use --base_model_path.")

        logger.info(f"Loading base model: {base_model_path}")
        base_model = AutoModelForCausalLM.from_pretrained(
            base_model_path,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )
        logger.info(f"Loading PEFT adapter: {model_path}")
        model = PeftModel.from_pretrained(base_model, model_path)
        logger.info("Merging adapter weights ...")
        model = model.merge_and_unload()

        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        if tokenizer.chat_template is None:
            base_tokenizer = AutoTokenizer.from_pretrained(base_model_path, trust_remote_code=True)
            if base_tokenizer.chat_template:
                tokenizer.chat_template = base_tokenizer.chat_template
    else:
        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model.eval()
    return model, tokenizer

# ============================================================================
# Inference
# ============================================================================
def generate_response(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int,
    *,
    use_chat_template: bool = False,
    max_input_tokens: Optional[int] = None,
) -> str:
    """モデルの推論"""
    if use_chat_template and hasattr(tokenizer, "apply_chat_template"):
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    tok_kwargs = {"return_tensors": "pt"}
    if isinstance(max_input_tokens, int) and max_input_tokens > 0:
        tok_kwargs.update({"truncation": True, "max_length": max_input_tokens})
        saved_side = getattr(tokenizer, "truncation_side", "right")
        tokenizer.truncation_side = "left"

    inputs = tokenizer(prompt, **tok_kwargs).to(model.device)

    if isinstance(max_input_tokens, int) and max_input_tokens > 0:
        tokenizer.truncation_side = saved_side

    with torch.no_grad():
        if "token_type_ids" in inputs:
            del inputs["token_type_ids"]

        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )

    response = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
    return response.strip()

# ============================================================================
# Evaluation
# ============================================================================
def _extract_json_from_response(response: str) -> Optional[Dict[str, Any]]:
    """Extract JSON from model output. Matches official extract_json_between_markers()."""
    response = (response or "").strip()
    if not response:
        return None

    candidates: List[str] = []

    # fenced JSON (official: re.findall(r"```json(.*?)```", ..., re.DOTALL))
    for m in re.finditer(r"```json(.*?)```", response, re.DOTALL):
        candidates.append(m.group(1).strip())

    # fallback: bare JSON object (official: re.findall(r"\{.*?\}", ..., re.DOTALL))
    if not candidates:
        for m in re.finditer(r"\{.*?\}", response, re.DOTALL):
            candidates.append(m.group(0).strip())

    for s in candidates:
        try:
            obj = json.loads(s)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            # Attempt to fix common issues (official does this too)
            try:
                cleaned = re.sub(r"[\x00-\x1F\x7F]", "", s)
                obj = json.loads(cleaned)
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                continue

    return None


def extract_prediction(
    response: str, task: str, *, label_candidates: Optional[List[str]] = None
) -> tuple:
    """Extract prediction and probability from model output.

    All tasks first attempt JSON extraction (official format),
    then fall back to task-specific regex/string matching.

    Returns:
        (prediction_str, probability_or_None)
    """
    response = response.strip()
    prob: Optional[float] = None

    # Try JSON extraction first (all tasks - official format)
    data = _extract_json_from_response(response)
    if isinstance(data, dict):
        raw_pred = data.get("prediction")
        raw_prob = data.get("prob")

        if raw_prob is not None:
            try:
                prob = float(raw_prob)
                prob = max(0.0, min(1.0, prob))
            except (ValueError, TypeError):
                pass

        if task == "industry_prediction":
            if raw_pred is not None:
                pred_str = str(raw_pred).strip()
                if pred_str:
                    return pred_str, None
        else:  # binary tasks
            if raw_pred is not None:
                try:
                    pred_str = str(int(raw_pred))
                except (ValueError, TypeError):
                    pred_str = str(raw_pred).strip()
                if pred_str in ("0", "1"):
                    return pred_str, prob

    # Fallback: task-specific extraction
    if task in ("fraud_detection", "earnings_forecast"):
        # Regex fallback: "prediction": 0/1
        m = re.search(r"\"prediction\"\s*:\s*([01])", response)
        if m:
            m_prob = re.search(r"\"prob\"\s*:\s*([\d.]+)", response)
            if m_prob:
                try:
                    prob = float(m_prob.group(1))
                    prob = max(0.0, min(1.0, prob))
                except ValueError:
                    pass
            return m.group(1), prob

        # Last standalone 0/1
        m = re.search(r"(?s).*([^0-9]|^)([01])([^0-9]|$)", response)
        if m:
            return m.group(2), prob

        for char in reversed(response):
            if char in ["0", "1"]:
                return char, prob
        return (response[:1] if response else ""), prob
    else:
        # industry_prediction fallback: match against label candidates
        if label_candidates:
            for cand in sorted(label_candidates, key=len, reverse=True):
                if cand and cand in response:
                    return cand, None

        lines = [ln.strip() for ln in response.splitlines() if ln.strip()]
        last = lines[-1] if lines else response
        last = re.sub(r"^(業種\s*[:：]|Answer\s*[:：]|prediction\s*[:：])\s*", "", last).strip()
        # Remove surrounding quotes
        last = last.strip('"\'')
        return (last if last else ""), None


def compute_metrics(
    predictions: List[str],
    labels: List[str],
    *,
    task: str = "",
    probabilities: Optional[List[Optional[float]]] = None,
) -> Dict[str, Any]:
    """Compute evaluation metrics (official EDINET-Bench metrics).

    Binary tasks: accuracy, ROC-AUC, MCC, precision, recall, F1
    Industry prediction: accuracy only
    """
    correct = sum(1 for p, l in zip(predictions, labels) if str(p) == str(l))
    accuracy = correct / len(predictions) if predictions else 0.0

    metrics: Dict[str, Any] = {
        "accuracy": accuracy,
        "correct": correct,
        "total": len(predictions),
    }

    if task in ("fraud_detection", "earnings_forecast"):
        int_labels = []
        int_preds = []
        valid_probs = []

        for p, l, prob_val in zip(
            predictions,
            labels,
            probabilities if probabilities else [None] * len(predictions),
        ):
            try:
                il = int(l)
                ip = int(p)
            except (ValueError, TypeError):
                continue
            if il not in (0, 1) or ip not in (0, 1):
                continue
            int_labels.append(il)
            int_preds.append(ip)
            if prob_val is not None:
                valid_probs.append(prob_val)
            else:
                valid_probs.append(float(ip))

        if int_labels:
            mcc = _compute_mcc(int_labels, int_preds)
            if mcc is not None:
                metrics["mcc"] = mcc

            roc_auc = _compute_roc_auc(int_labels, valid_probs)
            if roc_auc is not None:
                metrics["roc_auc"] = roc_auc

            extra = _compute_classification_report(int_labels, int_preds)
            metrics.update(extra)

    return metrics

# ============================================================================
# Main
# ============================================================================
def main():
    parser = argparse.ArgumentParser(description="EDINET-Bench Evaluation (official SakanaAI format)")
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--task", type=str, default="fraud_detection",
                       choices=["fraud_detection", "earnings_forecast", "industry_prediction"])
    parser.add_argument("--sheets", type=str, nargs="+",
                        default=["summary", "bs", "pl", "cf"],
                        help="Financial sheets to include (default: summary bs pl cf)")
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--split", type=str, default=None,
                        help="Dataset split (default: task-specific: test for binary, train for industry)")
    parser.add_argument("--output_dir", type=str, default="../outputs/benchmark/EDINET_Bench")
    parser.add_argument("--max_new_tokens", type=int, default=None,
                        help="Max tokens to generate (default: 512)")
    parser.add_argument("--n_shots", type=int, default=0)
    parser.add_argument("--use_chat_template", action="store_true")
    parser.add_argument("--base_model_path", type=str, default=None,
                        help="Base model path for PEFT adapter checkpoints")
    parser.add_argument("--use_local_data", action="store_true",
                        help="Use local JSON files instead of HuggingFace datasets")
    args = parser.parse_args()

    # Resolve split default
    if args.split is None:
        args.split = _TASK_DEFAULT_SPLIT.get(args.task, "test")

    # Default max_new_tokens (512 for all tasks - JSON+reasoning output)
    if args.max_new_tokens is None:
        args.max_new_tokens = 512

    config = EvalConfig(
        model_path=args.model_path,
        task=args.task,
        sheets=args.sheets,
        max_samples=args.max_samples,
        split=args.split,
        output_dir=args.output_dir,
        max_new_tokens=args.max_new_tokens,
        n_shots=args.n_shots,
        use_chat_template=args.use_chat_template,
        base_model_path=args.base_model_path,
        use_local_data=args.use_local_data,
    )

    # データ読み込み
    if config.task == "industry_prediction":
        full_data = load_data(config.task, config.split, None, use_local=config.use_local_data)
        label_candidates = build_industry_label_candidates(full_data)
        data = full_data[: config.max_samples] if config.max_samples else full_data
    else:
        data = load_data(config.task, config.split, config.max_samples, use_local=config.use_local_data)
        label_candidates = None

    # モデル読み込み
    model, tokenizer = load_model(
        config.model_path,
        config.device,
        base_model_path=args.base_model_path,
    )

    # Chat template warning
    if config.use_chat_template:
        logger.warning(
            "Note: llm-jp-4 chat_template ignores system message content and uses a fixed "
            "Japanese instruction header. The SYSTEM_PROMPT setting is effectively overridden."
        )

    max_context_tokens = _infer_max_context_tokens(model)
    safety_margin = 64
    max_input_tokens = max(1, max_context_tokens - config.max_new_tokens - safety_margin)

    if config.use_chat_template and hasattr(tokenizer, "apply_chat_template"):
        dummy = tokenizer.apply_chat_template(
            [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": ""}],
            tokenize=False, add_generation_prompt=True,
        )
        chat_overhead = len(tokenizer(dummy, add_special_tokens=False)["input_ids"])
        max_input_tokens = max(1, max_input_tokens - chat_overhead)

    # Few-shot pool
    few_shot_pool = data
    if config.n_shots > 0:
        try:
            train_data = load_data(
                config.task, "train", None, use_local=config.use_local_data
            )
            if train_data:
                few_shot_pool = train_data
                logger.info(f"Using {len(train_data)} train samples for few-shot examples")
        except (ValueError, FileNotFoundError, Exception):
            pass

    # 推論実行
    predictions = []
    probabilities = []
    labels = []
    results = []

    for idx, item in enumerate(tqdm(data, desc=f"Evaluating {config.task}")):
        few_shot_prefix = build_few_shot_prefix(
            few_shot_pool, config.task, config.n_shots, idx, config.sheets)

        prompt = build_prompt(
            item,
            config.task,
            sheets=config.sheets,
            few_shot_prefix=few_shot_prefix,
            tokenizer=tokenizer,
            max_input_tokens=max_input_tokens,
        )

        response = generate_response(
            model,
            tokenizer,
            prompt,
            config.max_new_tokens,
            use_chat_template=config.use_chat_template,
            max_input_tokens=max_input_tokens,
        )
        pred, prob = extract_prediction(response, config.task, label_candidates=label_candidates)

        label = _format_label(item, config.task)

        predictions.append(pred)
        probabilities.append(prob)
        labels.append(label)

        results.append({
            "prediction": pred,
            "probability": prob,
            "label": label,
            "response": response,
            "correct": pred == label,
        })

    # 評価
    metrics = compute_metrics(
        predictions, labels, task=config.task, probabilities=probabilities,
    )
    logger.info(f"Accuracy: {metrics['accuracy']:.2%} ({metrics['correct']}/{metrics['total']})")
    if "mcc" in metrics:
        logger.info(f"MCC: {metrics['mcc']:.4f}")
    if "roc_auc" in metrics:
        logger.info(f"ROC-AUC: {metrics['roc_auc']:.4f}")

    # 結果保存
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = output_dir / f"edinet_{config.task}_{timestamp}.json"

    output_data = {
        "config": {
            **vars(config),
            "prompt_template": "SakanaAI/EDINET-Bench (official)",
        },
        "metrics": metrics,
        "results": results
    }

    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)

    logger.info(f"Results saved to {output_file}")


if __name__ == "__main__":
    main()
