#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
evaluate_vlm.py

Evaluation script for Japanese VLM.
Supports evaluation on JA-Multi-Image-VQA and other Japanese VQA benchmarks.

Usage:
    python evaluate_vlm.py \
        --model_path ./outputs/stage1-2/checkpoint-final \
        --llm_name_or_path llm-jp/llm-jp-4-8b \
        --vision_tower google/siglip2-giant-opt-patch16-384 \
        --eval_dataset sakana_multi_image_vqa \
        --output_dir ./eval_results

Evaluation Metrics:
- Accuracy: Exact match or partial match scoring
- BLEU: For caption generation tasks
- ROUGE: For longer text generation
- Human evaluation: Qualitative samples for inspection
"""

import argparse
import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import torch
from PIL import Image
from tqdm import tqdm
from datasets import load_dataset

from transformers import (
    AutoTokenizer,
    AutoImageProcessor,
)

# Evaluation metrics
try:
    from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
    NLTK_AVAILABLE = True
except ImportError:
    NLTK_AVAILABLE = False

try:
    from rouge_score import rouge_scorer
    ROUGE_AVAILABLE = True
except ImportError:
    ROUGE_AVAILABLE = False

# Local imports
from models import JapaneseVLM
from data import AnyResImageProcessor
from utils import IMAGE_TOKEN, IMAGE_END_TOKEN

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
)
logger = logging.getLogger(__name__)


# ============================================================================
# Evaluation Functions
# ============================================================================

def compute_bleu(prediction: str, reference: str) -> float:
    """
    Compute BLEU score between prediction and reference.

    Uses character-level tokenization for Japanese text.
    """
    if not NLTK_AVAILABLE:
        logger.warning("NLTK not available, returning 0 for BLEU")
        return 0.0

    # Character-level tokenization for Japanese
    pred_tokens = list(prediction)
    ref_tokens = list(reference)

    if len(pred_tokens) == 0 or len(ref_tokens) == 0:
        return 0.0

    smoothing = SmoothingFunction().method1
    try:
        score = sentence_bleu(
            [ref_tokens],
            pred_tokens,
            weights=(0.25, 0.25, 0.25, 0.25),
            smoothing_function=smoothing,
        )
    except:
        score = 0.0

    return score


def compute_rouge(prediction: str, reference: str) -> Dict[str, float]:
    """
    Compute ROUGE scores between prediction and reference.
    """
    if not ROUGE_AVAILABLE:
        logger.warning("rouge_score not available")
        return {'rouge1': 0.0, 'rouge2': 0.0, 'rougeL': 0.0}

    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=False)
    scores = scorer.score(reference, prediction)

    return {
        'rouge1': scores['rouge1'].fmeasure,
        'rouge2': scores['rouge2'].fmeasure,
        'rougeL': scores['rougeL'].fmeasure,
    }


def compute_accuracy(prediction: str, reference: str, partial_match: bool = True) -> float:
    """
    Compute accuracy score.

    Args:
        prediction: Model prediction
        reference: Ground truth answer
        partial_match: Whether to allow partial matching

    Returns:
        1.0 for match, 0.0 for no match
    """
    # Normalize strings
    pred_norm = prediction.strip().lower()
    ref_norm = reference.strip().lower()

    # Exact match
    if pred_norm == ref_norm:
        return 1.0

    # Partial match: check if reference is contained in prediction
    if partial_match and ref_norm in pred_norm:
        return 1.0

    return 0.0


def evaluate_sample(
    model: JapaneseVLM,
    image: Image.Image,
    question: str,
    reference: str,
    image_processor: AnyResImageProcessor,
    device: torch.device,
    max_new_tokens: int = 256,
) -> Dict[str, Any]:
    """
    Evaluate a single sample.

    Returns:
        Dict with prediction, metrics, and metadata
    """
    # Process image
    pixel_values = image_processor(image).unsqueeze(0).to(device)

    # Generate response
    prediction = model.generate(
        pixel_values=pixel_values,
        prompt=question,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        temperature=1.0,
    )

    # Compute metrics
    metrics = {
        'accuracy': compute_accuracy(prediction, reference),
        'bleu': compute_bleu(prediction, reference),
    }

    rouge_scores = compute_rouge(prediction, reference)
    metrics.update(rouge_scores)

    return {
        'question': question,
        'reference': reference,
        'prediction': prediction,
        'metrics': metrics,
    }


# ============================================================================
# Dataset Loaders
# ============================================================================

def load_ja_multi_image_vqa(
    split: str = "test",
    max_samples: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """
    Load SakanaAI/JA-Multi-Image-VQA dataset.

    This is the primary evaluation benchmark for Japanese VLM.
    """
    logger.info("Loading JA-Multi-Image-VQA dataset...")

    try:
        dataset = load_dataset("SakanaAI/JA-Multi-Image-VQA", split=split)
    except Exception as e:
        logger.error(f"Failed to load JA-Multi-Image-VQA: {e}")
        return []

    samples = []
    for i, item in enumerate(tqdm(dataset, desc="Loading samples")):
        if max_samples and i >= max_samples:
            break

        samples.append({
            'id': item.get('id', str(i)),
            'image': item.get('image'),  # PIL Image or path
            'question': item.get('question', ''),
            'answer': item.get('answer', ''),
            'category': item.get('category', 'general'),
        })

    logger.info(f"Loaded {len(samples)} samples from JA-Multi-Image-VQA")
    return samples


def load_sakana_vqa_eval(
    split: str = "test",
    max_samples: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """
    Load SakanaAI/JA-VG-VQA-500 for evaluation.
    """
    logger.info("Loading SakanaAI VQA evaluation set...")

    try:
        dataset = load_dataset("SakanaAI/JA-VG-VQA-500", split=split)
    except Exception as e:
        logger.error(f"Failed to load SakanaAI VQA: {e}")
        return []

    samples = []
    for i, item in enumerate(dataset):
        if max_samples and i >= max_samples:
            break

        samples.append({
            'id': item.get('id', str(i)),
            'image': item.get('image'),
            'question': item.get('question', ''),
            'answer': item.get('answer', ''),
            'category': 'vqa',
        })

    logger.info(f"Loaded {len(samples)} samples")
    return samples


# ============================================================================
# Main Evaluation
# ============================================================================

def evaluate_model(
    model: JapaneseVLM,
    samples: List[Dict[str, Any]],
    image_processor: AnyResImageProcessor,
    device: torch.device,
    output_dir: str,
    max_new_tokens: int = 256,
) -> Dict[str, float]:
    """
    Evaluate model on a dataset.

    Returns:
        Dict with aggregated metrics
    """
    os.makedirs(output_dir, exist_ok=True)

    results = []
    all_metrics = {
        'accuracy': [],
        'bleu': [],
        'rouge1': [],
        'rouge2': [],
        'rougeL': [],
    }

    logger.info(f"Evaluating on {len(samples)} samples...")

    for sample in tqdm(samples, desc="Evaluating"):
        try:
            # Load image
            if isinstance(sample['image'], str):
                image = Image.open(sample['image']).convert('RGB')
            elif hasattr(sample['image'], 'convert'):
                image = sample['image'].convert('RGB')
            else:
                logger.warning(f"Invalid image for sample {sample['id']}")
                continue

            # Evaluate
            result = evaluate_sample(
                model=model,
                image=image,
                question=sample['question'],
                reference=sample['answer'],
                image_processor=image_processor,
                device=device,
                max_new_tokens=max_new_tokens,
            )

            result['id'] = sample['id']
            result['category'] = sample.get('category', 'general')
            results.append(result)

            # Aggregate metrics
            for key, value in result['metrics'].items():
                if key in all_metrics:
                    all_metrics[key].append(value)

        except Exception as e:
            logger.warning(f"Error evaluating sample {sample.get('id', 'unknown')}: {e}")
            continue

    # Compute average metrics
    avg_metrics = {}
    for key, values in all_metrics.items():
        if len(values) > 0:
            avg_metrics[f'avg_{key}'] = sum(values) / len(values)
        else:
            avg_metrics[f'avg_{key}'] = 0.0

    avg_metrics['num_samples'] = len(results)

    # Save detailed results
    results_path = os.path.join(output_dir, 'evaluation_results.json')
    with open(results_path, 'w', encoding='utf-8') as f:
        json.dump({
            'metrics': avg_metrics,
            'results': results,
        }, f, ensure_ascii=False, indent=2)

    logger.info(f"Results saved to {results_path}")

    # Save qualitative samples
    qualitative_path = os.path.join(output_dir, 'qualitative_samples.txt')
    with open(qualitative_path, 'w', encoding='utf-8') as f:
        f.write("Qualitative Evaluation Samples\n")
        f.write("=" * 60 + "\n\n")

        for i, result in enumerate(results[:20]):  # First 20 samples
            f.write(f"Sample {i+1} (ID: {result['id']})\n")
            f.write(f"Category: {result.get('category', 'N/A')}\n")
            f.write(f"Question: {result['question']}\n")
            f.write(f"Reference: {result['reference']}\n")
            f.write(f"Prediction: {result['prediction']}\n")
            f.write(f"Accuracy: {result['metrics']['accuracy']:.2f}\n")
            f.write(f"BLEU: {result['metrics']['bleu']:.4f}\n")
            f.write("-" * 40 + "\n\n")

    logger.info(f"Qualitative samples saved to {qualitative_path}")

    # Log summary
    logger.info("=" * 60)
    logger.info("Evaluation Summary")
    logger.info("=" * 60)
    for key, value in avg_metrics.items():
        logger.info(f"{key}: {value:.4f}" if isinstance(value, float) else f"{key}: {value}")
    logger.info("=" * 60)

    return avg_metrics


def main():
    """Main evaluation function."""
    parser = argparse.ArgumentParser(description="Evaluate Japanese VLM")

    # Model paths
    parser.add_argument('--model_path', type=str, required=True,
                       help="Path to trained model checkpoint")
    parser.add_argument('--llm_name_or_path', type=str, default='llm-jp/llm-jp-4-8b')
    parser.add_argument('--vision_tower', type=str, default='google/siglip2-giant-opt-patch16-384')

    # Evaluation settings
    parser.add_argument('--eval_dataset', type=str, default='ja_multi_image_vqa',
                       choices=['ja_multi_image_vqa', 'sakana_vqa'],
                       help="Evaluation dataset")
    parser.add_argument('--split', type=str, default='test',
                       help="Dataset split")
    parser.add_argument('--max_samples', type=int, default=None,
                       help="Maximum samples to evaluate")
    parser.add_argument('--max_new_tokens', type=int, default=256,
                       help="Maximum tokens to generate")

    # Output
    parser.add_argument('--output_dir', type=str, default='./eval_results',
                       help="Output directory for results")

    # Model configuration
    parser.add_argument('--use_anyres', action='store_true', default=True)
    parser.add_argument('--anyres_patch_size', type=int, default=384)

    args = parser.parse_args()

    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")

    # Load tokenizer
    logger.info(f"Loading tokenizer from {args.llm_name_or_path}")
    tokenizer = AutoTokenizer.from_pretrained(
        args.llm_name_or_path,
        trust_remote_code=True,
    )

    # Add special tokens
    special_tokens = {'additional_special_tokens': [IMAGE_TOKEN, IMAGE_END_TOKEN]}
    tokenizer.add_special_tokens(special_tokens)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # Load image processor
    base_processor = AutoImageProcessor.from_pretrained(args.vision_tower)
    image_processor = AnyResImageProcessor(
        processor=base_processor,
        patch_size=args.anyres_patch_size,
        use_anyres_9=args.use_anyres,
    )

    # Load model
    logger.info(f"Loading model from {args.model_path}")
    model = JapaneseVLM.from_pretrained(
        model_path=args.model_path,
        llm_name_or_path=args.llm_name_or_path,
        vision_tower_name=args.vision_tower,
        tokenizer=tokenizer,
        freeze_vision_tower=True,
        freeze_llm=True,  # Freeze for inference
        use_anyres=args.use_anyres,
    )
    model = model.to(device)
    model.eval()

    # Load evaluation dataset
    if args.eval_dataset == 'ja_multi_image_vqa':
        samples = load_ja_multi_image_vqa(args.split, args.max_samples)
    elif args.eval_dataset == 'sakana_vqa':
        samples = load_sakana_vqa_eval(args.split, args.max_samples)
    else:
        raise ValueError(f"Unknown dataset: {args.eval_dataset}")

    if len(samples) == 0:
        logger.error("No samples loaded for evaluation")
        sys.exit(1)

    # Create output directory
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_dir = os.path.join(args.output_dir, f"{args.eval_dataset}_{timestamp}")

    # Run evaluation
    metrics = evaluate_model(
        model=model,
        samples=samples,
        image_processor=image_processor,
        device=device,
        output_dir=output_dir,
        max_new_tokens=args.max_new_tokens,
    )

    # Log to W&B if available
    try:
        import wandb
        if wandb.run is not None:
            wandb.log(metrics)
    except:
        pass

    logger.info("Evaluation complete!")


if __name__ == '__main__':
    main()
