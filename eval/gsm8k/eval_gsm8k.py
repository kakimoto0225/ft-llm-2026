#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
evaluate_gsm8k.py

Evaluation script for GSM8K (Grade School Math 8K) benchmark.
Tests LLM mathematical reasoning capabilities using multi-step word problems.

Dataset: openai/gsm8k
- 7,473 training problems (used for few-shot examples)
- 1,319 test problems

Evaluation Methodology:
- Few-shot Chain-of-Thought (CoT) prompting (default: 8-shot)
- Answer extraction from "#### <number>" or "The answer is <number>"
- Exact match accuracy metric

Reference:
- Paper: "Training Verifiers to Solve Math Word Problems" (Cobbe et al., 2021)
- arXiv: https://arxiv.org/abs/2110.14168

Usage:
    python evaluate_gsm8k.py \
        --model_path /path/to/model \
        --output_dir ./eval_results/gsm8k \
        --n_shots 8 \
        --use_cot

Author: Generated for ABCI tuning competition 2026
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
from transformers.generation.stopping_criteria import StoppingCriteria, StoppingCriteriaList

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
)
logger = logging.getLogger(__name__)


class StopOnTokenSequences(StoppingCriteria):
    def __init__(self, stop_token_seqs: List[List[int]]):
        self.stop_token_seqs = [seq for seq in stop_token_seqs if seq]

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        if not self.stop_token_seqs:
            return False
        # input_ids: (batch, seq_len)
        for seq in self.stop_token_seqs:
            if input_ids.shape[1] >= len(seq):
                if input_ids[0, -len(seq):].tolist() == seq:
                    return True
        return False


# ============================================================================
# Chain-of-Thought Few-Shot Examples (from GSM8K paper)
# ============================================================================

# Chain-of-Thought examples that match the training format from data_gsm8k.py
# The training converts "#### <number>" to "The answer is <number>" format
# and prefixes each turn with the same instruction used during fine-tuning.
COT_EXAMPLES = [
    {
        "question": "There are 15 trees in the grove. Grove workers will plant trees in the grove today. After they are done, there will be 21 trees. How many trees did the grove workers plant today?",
        "answer": "There are 15 trees originally. Then there were 21 trees after some more were planted. So there must have been 21 - 15 = 6.\nThe answer is 6"
    },
    {
        "question": "If there are 3 cars in the parking lot and 2 more cars arrive, how many cars are in the parking lot?",
        "answer": "There are originally 3 cars. 2 more cars arrive. 3 + 2 = 5.\nThe answer is 5"
    },
    {
        "question": "Leah had 32 chocolates and her sister had 42. If they ate 35, how many pieces do they have left in total?",
        "answer": "Originally, Leah had 32 chocolates. Her sister had 42. So in total they had 32 + 42 = 74. After eating 35, they had 74 - 35 = 39.\nThe answer is 39"
    },
    {
        "question": "Jason had 20 lollipops. He gave Denny some lollipops. Now Jason has 12 lollipops. How many lollipops did Jason give to Denny?",
        "answer": "Jason started with 20 lollipops. Then he had 12 after giving some to Denny. So he gave Denny 20 - 12 = 8.\nThe answer is 8"
    },
    {
        "question": "Shawn has five toys. For Christmas, he got two toys each from his mom and dad. How many toys does he have now?",
        "answer": "Shawn started with 5 toys. If he got 2 toys each from his mom and dad, then that is 2 + 2 = 4 more toys. 5 + 4 = 9.\nThe answer is 9"
    },
    {
        "question": "There were nine computers in the server room. Five more computers were installed each day, from monday to thursday. How many computers are now in the server room?",
        "answer": "There were originally 9 computers. For each of 4 days, 5 more computers were added. So 5 * 4 = 20 computers were added. 9 + 20 = 29.\nThe answer is 29"
    },
    {
        "question": "Michael had 58 golf balls. On tuesday, he lost 23 golf balls. On wednesday, he lost 2 more. How many golf balls did he have at the end of wednesday?",
        "answer": "Michael started with 58 golf balls. After losing 23 on tuesday, he had 58 - 23 = 35. After losing 2 more, he had 35 - 2 = 33 golf balls.\nThe answer is 33"
    },
    {
        "question": "Olivia has $23. She bought five bagels for $3 each. How much money does she have left?",
        "answer": "Olivia had 23 dollars. 5 bagels for 3 dollars each will be 5 * 3 = 15 dollars. So she has 23 - 15 = 8 dollars left.\nThe answer is 8"
    },
]


SYSTEM_PROMPT = (
    "You are a helpful assistant that solves math word problems step by step. "
    "Show your reasoning clearly and end with \"The answer is <number>\"."
)


# ============================================================================
# Answer Extraction and Evaluation
# ============================================================================

def extract_answer(text: str) -> Optional[str]:
    """
    Extract the final numerical answer from model output.

    Supports multiple formats:
    1. "#### <number>" (GSM8K format)
    2. "The answer is <number>"
    3. Last number in the response

    Args:
        text: Model output text

    Returns:
        Extracted answer string (normalized) or None
    """
    if not text:
        return None

    text = text.strip()

    # Try GSM8K format: #### <number>
    pattern_hash = r'####\s*([-+]?\d*\.?\d+)'
    match = re.search(pattern_hash, text)
    if match:
        return normalize_number(match.group(1))

    # Try "The answer is <number>"
    pattern_answer = r'[Tt]he answer is\s*([-+]?\$?\d*\.?\d+)'
    match = re.search(pattern_answer, text)
    if match:
        return normalize_number(match.group(1))

    # Try to find last number in text
    pattern_last = r'([-+]?\$?\d{1,3}(?:,\d{3})*(?:\.\d+)?|\d+\.?\d*)'
    matches = re.findall(pattern_last, text)
    if matches:
        return normalize_number(matches[-1])

    return None


def normalize_number(num_str: str) -> str:
    """
    Normalize a number string for comparison.

    Removes:
    - Leading/trailing whitespace
    - Dollar signs
    - Commas (thousand separators)
    - Leading zeros (except for decimals)

    Args:
        num_str: Number string to normalize

    Returns:
        Normalized number string
    """
    if not num_str:
        return ""

    # Remove whitespace, dollar signs, commas
    cleaned = num_str.strip()
    cleaned = cleaned.replace('$', '').replace(',', '')

    # Try to convert to float and back to string for normalization
    try:
        num = float(cleaned)
        # Return integer if whole number, otherwise float
        if num == int(num):
            return str(int(num))
        return str(num)
    except ValueError:
        return cleaned


def is_correct(prediction: str, reference: str) -> bool:
    """
    Check if prediction matches reference answer.

    Args:
        prediction: Model's predicted answer (already extracted)
        reference: Ground truth answer

    Returns:
        True if answers match
    """
    if prediction is None or reference is None:
        return False

    pred_norm = normalize_number(prediction)
    ref_norm = normalize_number(reference)

    if not pred_norm or not ref_norm:
        return False

    # Direct string comparison
    if pred_norm == ref_norm:
        return True

    # Numeric comparison for floating point
    try:
        pred_float = float(pred_norm)
        ref_float = float(ref_norm)
        # Allow small tolerance for floating point
        return abs(pred_float - ref_float) < 1e-6
    except ValueError:
        return False


def extract_reference_answer(answer_text: str) -> str:
    """
    Extract the reference answer from GSM8K answer field.

    GSM8K format: "Step 1... Step 2... #### <final_answer>"

    Args:
        answer_text: Full answer text from dataset

    Returns:
        Extracted numerical answer
    """
    # GSM8K uses "#### <number>" format
    match = re.search(r'####\s*([-+]?\d*\.?\d+)', answer_text)
    if match:
        return match.group(1)

    # Fallback: last number
    matches = re.findall(r'([-+]?\d*\.?\d+)', answer_text)
    if matches:
        return matches[-1]

    return answer_text.strip()


# ============================================================================
# Dataset Loading
# ============================================================================

def load_gsm8k_dataset(
    split: str = "test",
    max_samples: Optional[int] = None,
    cache_dir: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Load GSM8K dataset from Hugging Face.

    Args:
        split: Dataset split ("train" or "test")
        max_samples: Maximum number of samples to load (None = all)
        cache_dir: Cache directory for dataset

    Returns:
        List of samples with 'question' and 'answer' fields
    """
    try:
        from datasets import load_dataset
    except ImportError:
        logger.error("Please install datasets: pip install datasets")
        raise

    logger.info(f"Loading GSM8K dataset (split={split})...")

    dataset = load_dataset(
        "openai/gsm8k",
        "main",
        split=split,
        cache_dir=cache_dir,
    )

    samples = []
    for i, item in enumerate(dataset):
        if max_samples and i >= max_samples:
            break

        samples.append({
            'id': i,
            'question': item['question'],
            'answer': item['answer'],
            'reference': extract_reference_answer(item['answer']),
        })

    logger.info(f"Loaded {len(samples)} samples from GSM8K {split}")
    return samples


def get_few_shot_examples(
    n_shots: int = 8,
    use_cot: bool = True,
) -> List[Dict[str, str]]:
    """
    Get few-shot examples for prompting.

    Args:
        n_shots: Number of examples (max 8)
        use_cot: Whether to use Chain-of-Thought examples

    Returns:
        List of example dicts with 'question' and 'answer'
    """
    if use_cot:
        return COT_EXAMPLES[:min(n_shots, len(COT_EXAMPLES))]
    else:
        # Non-CoT: just question and final answer
        return [
            {
                'question': ex['question'],
                'answer': re.search(r'The answer is (\d+)', ex['answer']).group(1)
            }
            for ex in COT_EXAMPLES[:min(n_shots, len(COT_EXAMPLES))]
        ]


# ============================================================================
# Prompt Construction
# ============================================================================

def build_prompt(
    question: str,
    examples: List[Dict[str, str]],
    use_cot: bool = True,
    instruction: Optional[str] = None,
) -> str:
    """
    Build the evaluation prompt with few-shot examples.

    Args:
        question: The test question
        examples: Few-shot examples
        use_cot: Whether to use CoT format
        instruction: Optional system instruction

    Returns:
        Complete prompt string
    """
    prompt_parts = []

    # Default instruction to match training format
    if instruction is None:
        instruction = "Solve this math problem step by step."

    # Add instruction
    prompt_parts.append(instruction)
    # Add system guidance and spacing similar to chat template format
    prompt_parts.append(SYSTEM_PROMPT)
    prompt_parts.append("")

    # Few-shot examples
    for ex in examples:
        prompt_parts.append(f"{instruction}\n\n{ex['question']}")
        prompt_parts.append(ex['answer'])
        prompt_parts.append("")

    # Test question
    prompt_parts.append(f"{instruction}\n\n{question}")
    prompt_parts.append("")

    return "\n".join(prompt_parts)


def build_chat_prompt(
    question: str,
    examples: List[Dict[str, str]],
    tokenizer,
    use_cot: bool = True,
) -> str:
    """
    Build chat-formatted prompt for instruction-tuned models.

    Args:
        question: The test question
        examples: Few-shot examples
        tokenizer: Model tokenizer
        use_cot: Whether to use CoT format

    Returns:
        Chat-formatted prompt
    """
    messages = []

    # Instruction prefix - MUST match training format in data_gsm8k.py
    instruction = "Solve this math problem step by step."

    # System message
    if hasattr(tokenizer, 'apply_chat_template'):
        # Use chat template
        messages.append({"role": "system", "content": SYSTEM_PROMPT})

        for ex in examples:
            # Use same format as training: instruction + question
            messages.append({"role": "user", "content": f"{instruction}\n\n{ex['question']}"})
            messages.append({"role": "assistant", "content": ex['answer']})


        # Use same format as training for the test question
        messages.append({"role": "user", "content": f"{instruction}\n\n{question}"})

        try:
            prompt = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            return prompt
        except Exception as e:
            logger.warning(f"Chat template failed: {e}, using plain format")

    # Fallback to plain format
    return build_prompt(question, examples, use_cot)


# ============================================================================
# Model Loading
# ============================================================================

def load_model_and_tokenizer(
    model_path: str,
    device: str = "auto",
    torch_dtype: str = "auto",
    use_flash_attention: bool = True,
    base_model_path: str = None,
) -> Tuple[Any, Any]:
    """
    Load model and tokenizer from path, with PEFT/LoRA adapter support.

    Args:
        model_path: Path to model directory (can be full model, merged model, or PEFT adapter)
        device: Device to load model on
        torch_dtype: Data type for model weights
        use_flash_attention: Whether to use Flash Attention 2
        base_model_path: Path to base model (required if model_path is a PEFT adapter)

    Returns:
        Tuple of (model, tokenizer)
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    # Check if model_path is a local directory
    is_local = os.path.isdir(model_path)
    is_peft_adapter = False
    adapter_cfg_data = None

    if is_local:
        logger.info(f"Loading from local directory: {model_path}")

        # Check if this is a PEFT adapter (has adapter_config.json)
        if os.path.exists(os.path.join(model_path, "adapter_config.json")):
            is_peft_adapter = True
            with open(os.path.join(model_path, "adapter_config.json"), "r") as f:
                adapter_cfg_data = json.load(f)
            logger.info("Detected PEFT adapter checkpoint")
        else:
            # Verify required files exist for full model
            required_files = ["config.json"]
            for f in required_files:
                if not os.path.exists(os.path.join(model_path, f)):
                    raise FileNotFoundError(f"Required file '{f}' not found in {model_path}")

            # Check for safetensors or pytorch model files
            safetensors_files = [f for f in os.listdir(model_path) if f.endswith('.safetensors')]
            pytorch_files = [f for f in os.listdir(model_path) if f.endswith('.bin')]
            if safetensors_files:
                logger.info(f"Found {len(safetensors_files)} safetensors file(s)")
            elif pytorch_files:
                logger.info(f"Found {len(pytorch_files)} pytorch bin file(s)")
            else:
                logger.warning("No model weight files (.safetensors or .bin) found in directory")
    else:
        # Remote: check if it's a PEFT adapter on HuggingFace
        try:
            from huggingface_hub import hf_hub_download
            cfg_local = hf_hub_download(repo_id=model_path, filename="adapter_config.json")
            with open(cfg_local, "r") as f:
                adapter_cfg_data = json.load(f)
            is_peft_adapter = True
            logger.info("Detected remote PEFT adapter on HuggingFace")
        except Exception:
            pass

    # Determine dtype
    if torch_dtype == "auto":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    elif torch_dtype == "bf16":
        dtype = torch.bfloat16
    elif torch_dtype == "fp16":
        dtype = torch.float16
    else:
        dtype = torch.float32

    # Model kwargs
    model_kwargs = {
        "trust_remote_code": True,
        "torch_dtype": dtype,
    }

    if device == "auto":
        model_kwargs["device_map"] = "auto"

    if use_flash_attention:
        try:
            import flash_attn  # noqa: F401
            model_kwargs["attn_implementation"] = "flash_attention_2"
            logger.info("Using Flash Attention 2")
        except ImportError:
            logger.warning("Flash Attention 2 not available (flash_attn not installed), using default attention")

    # Load model (handle PEFT adapters vs full models)
    if is_peft_adapter:
        # PEFT adapter loading requires the base model
        try:
            from peft import PeftModel
        except ImportError:
            raise ImportError("PEFT is required to load adapter models. Install with: pip install peft")

        if base_model_path is None and adapter_cfg_data is not None:
            base_model_path = adapter_cfg_data.get("base_model_name_or_path")

        # Validate base_model_path is usable (not an ABCI local path etc.)
        if base_model_path and not os.path.isdir(base_model_path):
            # Check if it looks like a valid HF repo id
            parts = base_model_path.split("/")
            is_valid_hf = (
                not os.path.isabs(base_model_path)
                and not base_model_path.startswith(".")
                and len(parts) == 2
                and all(p and not p.startswith(".") for p in parts)
            )
            if not is_valid_hf:
                logger.warning(
                    f"base_model_name_or_path is not a valid HF repo ID or local directory: "
                    f"'{base_model_path}'. Falling back to 'llm-jp/llm-jp-4-8b'."
                )
                base_model_path = "llm-jp/llm-jp-4-8b"

        if base_model_path is None:
            raise ValueError(
                "PEFT adapter detected but no base model path provided. "
                "Use --base_model_path to specify the base model."
            )

        logger.info(f"Loading base model from: {base_model_path}")
        model_kwargs["local_files_only"] = os.path.isdir(base_model_path)
        base_model = AutoModelForCausalLM.from_pretrained(
            base_model_path,
            **model_kwargs,
        )

        logger.info(f"Loading PEFT adapter from: {model_path}")
        model = PeftModel.from_pretrained(base_model, model_path)

        # Merge adapter weights for faster inference
        logger.info("Merging adapter weights for evaluation...")
        model = model.merge_and_unload()

        # Load tokenizer: prefer adapter repo (has tokenizer), fallback to base model
        tokenizer_path = model_path
    else:
        # Regular model loading
        model_kwargs["local_files_only"] = is_local
        logger.info(f"Loading model from {model_path}")
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            **model_kwargs,
        )
        tokenizer_path = model_path

    # Load tokenizer
    logger.info(f"Loading tokenizer from {tokenizer_path}")
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_path,
        trust_remote_code=True,
        local_files_only=os.path.isdir(tokenizer_path),
    )

    # Ensure pad token is set
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    if device != "auto" and device != "cpu":
        model = model.to(device)

    model.eval()

    logger.info(f"Model loaded: {model.config.model_type}, dtype={dtype}")
    return model, tokenizer


# ============================================================================
# Generation
# ============================================================================

@torch.inference_mode()
def generate_answer(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 512,
    temperature: float = 0.0,
    do_sample: bool = False,
    top_p: float = 1.0,
    stop_sequences: Optional[List[str]] = None,
) -> str:
    """
    Generate answer from model.

    Args:
        model: Language model
        tokenizer: Tokenizer
        prompt: Input prompt
        max_new_tokens: Maximum tokens to generate
        temperature: Sampling temperature (0.0 = greedy)
        do_sample: Whether to sample
        top_p: Nucleus sampling parameter
        stop_sequences: Sequences to stop generation

    Returns:
        Generated text (answer only, not prompt)
    """
    # Compute input budget from model context window
    max_pos = getattr(getattr(model, "config", None), "max_position_embeddings", 4096)
    max_input_length = max(512, max_pos - max_new_tokens)

    # Tokenize (left-truncate to preserve the question/instruction at the end)
    saved_side = getattr(tokenizer, "truncation_side", "right")
    tokenizer.truncation_side = "left"
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=max_input_length,
    )
    tokenizer.truncation_side = saved_side

    # Move to model device, excluding token_type_ids (not used by LLaMA/decoder-only models)
    device = next(model.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items() if k != "token_type_ids"}

    # Default stop sequences
    if stop_sequences is None:
        stop_sequences = ["Question:", "\n\n\n", "</s>", "<|im_end|>", "<|endoftext|>"]

    # Prepare stop token sequences (full sequences, not first token only)
    stop_token_seqs: List[List[int]] = []
    for seq in stop_sequences:
        tokens = tokenizer.encode(seq, add_special_tokens=False)
        if tokens:
            stop_token_seqs.append(tokens)

    # Generate
    gen_kwargs = {
        "max_new_tokens": max_new_tokens,
        "pad_token_id": tokenizer.pad_token_id,
        # Only use the true EOS token for eos_token_id.
        # Stop sequences are handled via StoppingCriteria to avoid premature stopping.
        "eos_token_id": tokenizer.eos_token_id,
        "stopping_criteria": StoppingCriteriaList([StopOnTokenSequences(stop_token_seqs)]),
    }

    if temperature > 0 and do_sample:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["do_sample"] = True
        gen_kwargs["top_p"] = top_p
    else:
        gen_kwargs["do_sample"] = False

    outputs = model.generate(**inputs, **gen_kwargs)

    # Decode output (excluding prompt)
    input_length = inputs["input_ids"].shape[1]
    generated_ids = outputs[0, input_length:]
    generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)

    # Clean up: remove any text after stop sequences
    for seq in stop_sequences:
        if seq in generated_text:
            generated_text = generated_text.split(seq)[0]

    return generated_text.strip()


# ============================================================================
# Evaluation
# ============================================================================

def evaluate_gsm8k(
    model,
    tokenizer,
    samples: List[Dict[str, Any]],
    n_shots: int = 8,
    use_cot: bool = True,
    use_chat_template: bool = True,
    max_new_tokens: int = 512,
    batch_size: int = 1,
    output_dir: str = "./eval_results",
    save_predictions: bool = True,
) -> Dict[str, Any]:
    """
    Evaluate model on GSM8K samples.

    Args:
        model: Language model
        tokenizer: Tokenizer
        samples: Test samples
        n_shots: Number of few-shot examples
        use_cot: Whether to use Chain-of-Thought
        use_chat_template: Whether to use chat template
        max_new_tokens: Max generation length
        batch_size: Batch size (currently only 1 supported)
        output_dir: Directory for results
        save_predictions: Whether to save detailed predictions

    Returns:
        Evaluation results dict
    """
    os.makedirs(output_dir, exist_ok=True)

    # Get few-shot examples
    examples = get_few_shot_examples(n_shots, use_cot)

    results = []
    correct_count = 0
    total_count = 0

    logger.info(f"Evaluating {len(samples)} samples with {n_shots}-shot {'CoT' if use_cot else 'direct'} prompting")

    for sample in tqdm(samples, desc="Evaluating"):
        try:
            # Build prompt
            if use_chat_template:
                prompt = build_chat_prompt(
                    sample['question'],
                    examples,
                    tokenizer,
                    use_cot,
                )
            else:
                prompt = build_prompt(
                    sample['question'],
                    examples,
                    use_cot,
                )

            # Generate
            generated = generate_answer(
                model,
                tokenizer,
                prompt,
                max_new_tokens=max_new_tokens,
            )

            # Extract answer
            pred_answer = extract_answer(generated)
            ref_answer = sample['reference']

            # Check correctness
            correct = is_correct(pred_answer, ref_answer)
            if correct:
                correct_count += 1
            total_count += 1

            # Store result
            result = {
                'id': sample['id'],
                'question': sample['question'],
                'reference': ref_answer,
                'generated': generated,
                'predicted': pred_answer,
                'correct': correct,
            }
            results.append(result)

        except Exception as e:
            logger.warning(f"Error evaluating sample {sample.get('id', 'unknown')}: {e}")
            results.append({
                'id': sample.get('id', -1),
                'question': sample.get('question', ''),
                'reference': sample.get('reference', ''),
                'generated': '',
                'predicted': None,
                'correct': False,
                'error': str(e),
            })
            total_count += 1

    # Calculate metrics
    accuracy = correct_count / total_count if total_count > 0 else 0.0

    metrics = {
        'accuracy': accuracy,
        'correct': correct_count,
        'total': total_count,
        'n_shots': n_shots,
        'use_cot': use_cot,
        'use_chat_template': use_chat_template,
    }

    # Save results
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

    # Save metrics
    metrics_path = os.path.join(output_dir, f'gsm8k_metrics_{timestamp}.json')
    with open(metrics_path, 'w', encoding='utf-8') as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    logger.info(f"Metrics saved to {metrics_path}")

    # Save predictions
    if save_predictions:
        predictions_path = os.path.join(output_dir, f'gsm8k_predictions_{timestamp}.json')
        with open(predictions_path, 'w', encoding='utf-8') as f:
            json.dump({
                'metrics': metrics,
                'results': results,
            }, f, ensure_ascii=False, indent=2)
        logger.info(f"Predictions saved to {predictions_path}")

    # Print summary
    logger.info("=" * 60)
    logger.info("GSM8K Evaluation Results")
    logger.info("=" * 60)
    logger.info(f"Accuracy: {accuracy:.4f} ({correct_count}/{total_count})")
    logger.info(f"Few-shot: {n_shots}-shot {'CoT' if use_cot else 'direct'}")
    logger.info("=" * 60)

    return {
        'metrics': metrics,
        'results': results,
    }


# ============================================================================
# Main
# ============================================================================

def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Evaluate LLM on GSM8K math benchmark (supports PEFT/LoRA adapters)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Model arguments
    parser.add_argument(
        '--model_path',
        type=str,
        required=True,
        help="Path to model directory (can be full model, merged model, or PEFT adapter)",
    )
    parser.add_argument(
        '--base_model_path',
        type=str,
        default=None,
        help="Path to base model (required if model_path is a PEFT adapter without embedded path)",
    )
    parser.add_argument(
        '--torch_dtype',
        type=str,
        default='auto',
        choices=['auto', 'bf16', 'fp16', 'fp32'],
        help="Model data type",
    )
    parser.add_argument(
        '--use_flash_attention',
        action='store_true',
        default=False,
        help="Use Flash Attention 2 if available (requires flash_attn package)",
    )

    # Evaluation arguments
    parser.add_argument(
        '--n_shots',
        type=int,
        default=8,
        help="Number of few-shot examples (0-8)",
    )
    parser.add_argument(
        '--use_cot',
        action='store_true',
        default=True,
        help="Use Chain-of-Thought prompting",
    )
    parser.add_argument(
        '--no_cot',
        action='store_true',
        help="Disable Chain-of-Thought prompting",
    )
    parser.add_argument(
        '--use_chat_template',
        action='store_true',
        default=True,
        help="Use chat template for instruction-tuned models",
    )
    parser.add_argument(
        '--no_chat_template',
        action='store_true',
        help="Disable chat template",
    )
    parser.add_argument(
        '--max_new_tokens',
        type=int,
        default=512,
        help="Maximum tokens to generate",
    )
    parser.add_argument(
        '--max_samples',
        type=int,
        default=None,
        help="Maximum samples to evaluate (None = all)",
    )

    # Output arguments
    parser.add_argument(
        '--output_dir',
        type=str,
        default='./eval_results/gsm8k',
        help="Output directory for results",
    )
    parser.add_argument(
        '--cache_dir',
        type=str,
        default=None,
        help="Cache directory for dataset",
    )

    return parser.parse_args()


def main():
    """Main evaluation function."""
    args = parse_args()

    # Handle flag overrides
    use_cot = args.use_cot and not args.no_cot
    use_chat_template = args.use_chat_template and not args.no_chat_template

    logger.info("=" * 60)
    logger.info("GSM8K Evaluation")
    logger.info("=" * 60)
    logger.info(f"Model: {args.model_path}")
    if args.base_model_path:
        logger.info(f"Base Model: {args.base_model_path}")
    logger.info(f"Few-shot: {args.n_shots}")
    logger.info(f"Chain-of-Thought: {use_cot}")
    logger.info(f"Chat template: {use_chat_template}")
    logger.info("=" * 60)

    # Load model and tokenizer
    model, tokenizer = load_model_and_tokenizer(
        args.model_path,
        torch_dtype=args.torch_dtype,
        use_flash_attention=args.use_flash_attention,
        base_model_path=args.base_model_path,
    )

    # Load dataset
    samples = load_gsm8k_dataset(
        split="test",
        max_samples=args.max_samples,
        cache_dir=args.cache_dir,
    )

    # Run evaluation
    results = evaluate_gsm8k(
        model,
        tokenizer,
        samples,
        n_shots=args.n_shots,
        use_cot=use_cot,
        use_chat_template=use_chat_template,
        max_new_tokens=args.max_new_tokens,
        output_dir=args.output_dir,
    )

    logger.info("Evaluation complete!")
    return results


if __name__ == '__main__':
    main()
