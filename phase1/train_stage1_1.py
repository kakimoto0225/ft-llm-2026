#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
train_stage1_1_ocr.py - Phase 1 Stage 1-1: Vision-Language Pre-training with OCR

This script implements Stage 1-1 of Phase 1 training:
- Base content: Caption and instruction following tasks
- Additional: OCR task using prepared OCR data

Architecture:
    LLaVA-OneVision + (SigLIP-v2 + MLP)

Training Strategy:
    - Uses existing caption/instruction datasets + OCR data
    - 10% validation split
    - Checkpoint saving at logical milestones
    - Evaluation outputs: "Question, LLM's response, correct answer label"

ABCI Usage:
    # Single node, 8 GPUs
    qsub -g YOUR_GROUP scripts/abci_jobs/job_stage1_1.sh

    # Interactive
    torchrun --nproc_per_node=8 3_vlm_pretraining/train_stage1_1.py \\
        --llm_path llm-jp/llm-jp-4-8b \\
        --vision_tower google/siglip2-giant-opt-patch16-384 \\
        --ocr_data_dir ./data/prepared_data/ocr \\
        --pdf_dir ./data/pdf_downloads/other_pdfs

Output:
    ./outputs/phase1/stage1-1/
"""

import argparse
import csv
import json
import logging
import os
import random
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Dataset, DataLoader, ConcatDataset, Subset
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

from transformers import (
    AutoTokenizer,
    AutoImageProcessor,
    get_cosine_schedule_with_warmup,
)

# Add this package's directory to path so that data/, models/, utils/ are importable
SCRIPT_DIR = Path(__file__).parent
sys.path.insert(0, str(SCRIPT_DIR))

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(name)s - %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)

# Import OCRDataset and factory function
try:
    from data.ocr_qa_datasets import OCRDataset, TestDataSampler, build_ocr_dataset
except Exception as e:
    logger.warning(f"Failed to import OCRDataset: {e}")
    OCRDataset = None
    TestDataSampler = None
    build_ocr_dataset = None

# Import AnyRes image processor
try:
    from data.preprocessing import AnyResImageProcessor
except Exception as e:
    logger.warning(f"Failed to import AnyResImageProcessor: {e}")
    AnyResImageProcessor = None

# Import JapaneseVLM
try:
    from models.vlm import JapaneseVLM
except Exception as e:
    logger.warning(f"Failed to import JapaneseVLM: {e}")
    JapaneseVLM = None

# Import special tokens
try:
    from utils.constants import IMAGE_TOKEN, IMAGE_END_TOKEN
except Exception as e:
    logger.warning(f"Failed to import special tokens: {e}")
    IMAGE_TOKEN = "<image>"
    IMAGE_END_TOKEN = "</image>"

# Import evaluation sample loader
try:
    from data.datasets import load_stair_eval_samples_from_huggingface, CaptionDataset, build_caption_dataset
except Exception as e:
    logger.warning(f"Failed to import evaluation functions: {e}")
    load_stair_eval_samples_from_huggingface = None
    CaptionDataset = None
    build_caption_dataset = None


# ============================================================================
# Distributed Training Setup
# ============================================================================

def setup_distributed():
    """Initialize distributed training environment."""
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        rank = int(os.environ['RANK'])
        local_rank = int(os.environ.get('LOCAL_RANK', 0))
        world_size = int(os.environ['WORLD_SIZE'])
    elif 'SLURM_PROCID' in os.environ:
        rank = int(os.environ['SLURM_PROCID'])
        local_rank = rank % torch.cuda.device_count()
        world_size = int(os.environ.get('SLURM_NTASKS', 1))
    elif 'OMPI_COMM_WORLD_RANK' in os.environ:
        rank = int(os.environ['OMPI_COMM_WORLD_RANK'])
        local_rank = rank % torch.cuda.device_count()
        world_size = int(os.environ.get('OMPI_COMM_WORLD_SIZE', 1))
    else:
        rank = 0
        local_rank = 0
        world_size = 1

    if world_size > 1:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(
            backend='nccl',
            init_method='env://',
            world_size=world_size,
            rank=rank,
        )
        logger.info(f"Distributed: rank={rank}, local_rank={local_rank}, world_size={world_size}")
    else:
        logger.info("Running in single-GPU mode")

    return rank, local_rank, world_size


def cleanup_distributed():
    if dist.is_initialized():
        dist.destroy_process_group()


def is_main_process(rank: int = 0) -> bool:
    return rank == 0


# ============================================================================
# Metrics and Evaluation Logger
# ============================================================================

class TrainingLogger:
    """Comprehensive training logger with metrics, evaluation, and plots."""

    def __init__(self, log_dir: str, run_name: str):
        self.log_dir = Path(log_dir)
        self.run_name = run_name

        self.metrics_dir = self.log_dir / "metrics"
        self.plots_dir = self.log_dir / "plots"
        self.eval_dir = self.log_dir / "eval_outputs"

        for d in [self.metrics_dir, self.plots_dir, self.eval_dir]:
            d.mkdir(parents=True, exist_ok=True)

        # CSV files
        self.train_csv = self.metrics_dir / f"{run_name}_train.csv"
        self.eval_csv = self.metrics_dir / f"{run_name}_eval.csv"
        self.test_csv = self.eval_dir / f"{run_name}_test_eval.csv"

        self._init_csv(self.train_csv, ["step", "epoch", "loss", "avg_loss", "lr", "timestamp"])
        self._init_csv(self.eval_csv, ["step", "epoch", "val_loss", "timestamp"])
        self._init_csv(self.test_csv, ["step", "question", "model_response", "correct_answer"])

        self.train_metrics = []
        self.eval_metrics = []
        self.epoch_metrics = []

    def _init_csv(self, path: Path, headers: List[str]):
        with open(path, 'w', newline='', encoding='utf-8') as f:
            csv.writer(f).writerow(headers)

    def log_train_step(self, step: int, epoch: float, loss: float, avg_loss: float, lr: float):
        with open(self.train_csv, 'a', newline='', encoding='utf-8') as f:
            csv.writer(f).writerow([step, epoch, loss, avg_loss, lr, datetime.now().isoformat()])
        self.train_metrics.append({"step": step, "epoch": epoch, "loss": loss, "avg_loss": avg_loss, "lr": lr})

    def log_eval(self, step: int, epoch: int, val_loss: float):
        with open(self.eval_csv, 'a', newline='', encoding='utf-8') as f:
            csv.writer(f).writerow([step, epoch, val_loss, datetime.now().isoformat()])
        self.eval_metrics.append({"step": step, "epoch": epoch, "val_loss": val_loss})

    def log_epoch(self, epoch: int, train_loss: float, val_loss: float):
        self.epoch_metrics.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})

    def log_test_evaluation(self, step: int, question: str, response: str, answer: str):
        """Log test evaluation: Question, LLM's response, correct answer."""
        with open(self.test_csv, 'a', newline='', encoding='utf-8') as f:
            q = question.replace('\n', ' ').replace('\r', '')
            r = response.replace('\n', ' ').replace('\r', '')
            a = answer.replace('\n', ' ').replace('\r', '')
            csv.writer(f).writerow([step, q, r, a])

    def save_test_evaluation_json(self, step: int, evaluations: List[Dict]):
        """Save test evaluations to JSON."""
        output_path = self.eval_dir / f"{self.run_name}_step{step}_eval.json"
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump({
                "step": step,
                "timestamp": datetime.now().isoformat(),
                "evaluations": evaluations,
            }, f, indent=2, ensure_ascii=False)

    def plot_metrics(self):
        if not self.train_metrics:
            return

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle(f"Training Dashboard - {self.run_name}")

        steps = [m["step"] for m in self.train_metrics]
        losses = [m["avg_loss"] for m in self.train_metrics]
        lrs = [m["lr"] for m in self.train_metrics]

        axes[0, 0].plot(steps, losses, 'r-')
        axes[0, 0].set_xlabel("Step")
        axes[0, 0].set_ylabel("Loss")
        axes[0, 0].set_title("Training Loss")
        axes[0, 0].grid(True, alpha=0.3)

        axes[0, 1].plot(steps, lrs, 'g-')
        axes[0, 1].set_xlabel("Step")
        axes[0, 1].set_ylabel("LR")
        axes[0, 1].set_title("Learning Rate")
        axes[0, 1].grid(True, alpha=0.3)

        axes[1, 0].hist([m["loss"] for m in self.train_metrics], bins=50, alpha=0.7)
        axes[1, 0].set_title("Loss Distribution")
        axes[1, 0].grid(True, alpha=0.3)

        if self.epoch_metrics:
            epochs = [m["epoch"] for m in self.epoch_metrics]
            axes[1, 1].plot(epochs, [m["train_loss"] for m in self.epoch_metrics], 'o-', label="Train")
            axes[1, 1].plot(epochs, [m["val_loss"] for m in self.epoch_metrics], 's-', label="Val")
            axes[1, 1].legend()
        axes[1, 1].set_title("Epoch Summary")
        axes[1, 1].grid(True, alpha=0.3)

        plt.tight_layout()
        fig.savefig(self.plots_dir / f"{self.run_name}_dashboard.png", dpi=150)
        plt.close(fig)

    def finalize(self):
        self.plot_metrics()


# ============================================================================
# Configuration
# ============================================================================

@dataclass
class TrainingConfig:
    """Training configuration for Stage 1-1."""

    # Model paths
    llm_path: str = field(default="llm-jp/llm-jp-4-8b")
    vision_tower: str = field(default="google/siglip2-so400m-patch14-384")

    # AnyRes configuration (OFF for Stage 1: projector-only uses base resolution)
    use_anyres: bool = field(default=False)
    # Vision encoder layer selection (-2 = second-to-last, per LLaVA-OneVision)
    select_layer: int = field(default=-2)

    # Data paths
    ocr_data_dir: str = field(default="./data/prepared_data/ocr")
    pdf_dir: str = field(default="./data/pdf_downloads/other_pdfs")
    caption_data_dir: Optional[str] = field(default=None)
    # STAIR Captions image directory (COCO train2014). If set, STAIR Captions
    # (license_id=4 only) are loaded and combined with OCR data.
    stair_image_dir: Optional[str] = field(default=None)
    use_stair: bool = field(default=True)  # Enable STAIR Captions in training

    # Output
    output_dir: str = field(default="./outputs/phase1/stage1-1")

    # Training hyperparameters
    batch_size: int = field(default=2)
    # Effective batch = batch_size * grad_accum * world_size. Target: 128 (1 GPU: 2*64=128)
    # Reduced from 128 to 64 to double optimization steps (~2,812 vs ~703)
    # per LLaVA-1.5/OneVision analysis (arXiv:2310.03744, arXiv:2408.03326)
    gradient_accumulation_steps: int = field(default=64)
    # Gradient checkpointing: trades compute for memory by recomputing activations during backward.
    # For projector-only training (use_lora=False), this is often unnecessary because
    # the memory pressure is low, and it roughly doubles the LLM forward pass cost.
    # Set to True only if OOM occurs or when training LLM with LoRA.
    gradient_checkpointing: bool = field(default=False)
    epochs: int = field(default=2)  # 2 epochs to compensate for smaller dataset vs LLaVA-1.5
    learning_rate: float = field(default=1e-3)  # Higher LR for randomly initialized MLP projector
    warmup_ratio: float = field(default=0.03)
    weight_decay: float = field(default=0.0)
    max_grad_norm: float = field(default=1.0)

    # Model settings
    max_seq_length: int = field(default=2048)
    mixed_precision: str = field(default="bf16")

    # LoRA configuration
    # For Stage 1-1 (projector pretraining), set use_lora=False to train only the MLP projector.
    # For Stage 1-1 with LLM adaptation, set use_lora=True.
    # Note: The base LLM (llm-jp-4-8b) has never seen images, so projector-only training
    # may have limited effectiveness. Consider enabling LoRA for better results.
    use_lora: bool = field(default=False)  # Stage 1-1: MLP projector-only training
    lora_r: int = field(default=64)       # Increased for better capacity
    lora_alpha: int = field(default=128)  # Increased alpha for stronger adaptation
    lora_dropout: float = field(default=0.05)

    # Attention implementation for LLM (flash_attention_2, sdpa, eager, or auto)
    attn_implementation: str = field(default="auto")

    # Logging and checkpointing
    run_name: Optional[str] = field(default=None)
    save_steps: int = field(default=500)
    eval_steps: int = field(default=250)
    test_eval_steps: int = field(default=100)  # Changed from 500 to 100 for more frequent feedback
    logging_steps: int = field(default=10)
    num_test_samples: int = field(default=10)
    test_eval_at_start: bool = field(default=True)  # Run test evaluation before training
    eval_per_epoch: bool = field(default=False)  # Run test evaluation at end of each epoch

    # Data splits
    val_split_ratio: float = field(default=0.1)
    seed: int = field(default=42)
    num_workers: int = field(default=4)
    dpi: int = field(default=150)

    # OCR mode configuration
    ocr_mode: str = field(default="huggingface")  # "huggingface", "precomputed", "paddle", or "both"
    paddle_lang: str = field(default="japan")
    paddle_use_gpu: bool = field(default=False)  # CPU to avoid CUDA conflict with PyTorch in DataLoader workers
    paddle_cache_dir: Optional[str] = field(default=None)
    hf_cache_dir: Optional[str] = field(default=None)
    verify_siglip: bool = field(default=True)


# ============================================================================
# Training Functions
# ============================================================================

def evaluate_test_samples(
    model,
    test_samples: List[Dict],
    test_metadata: Optional[List[Dict]],
    tokenizer,
    device: torch.device,
    max_new_tokens: int = 256,
) -> List[Dict]:
    """
    Evaluate model on test samples and return predictions with metadata.

    Args:
        model: The model to evaluate (JapaneseVLM)
        test_samples: List of tokenized test samples with pixel_values
        test_metadata: Optional list of metadata dicts for each sample
        tokenizer: Tokenizer for decoding
        device: Device to run evaluation on
        max_new_tokens: Maximum tokens to generate

    Returns:
        List of evaluation results with question, response, answer, and metadata
    """
    # Get actual model (unwrap DDP if needed)
    actual_model = model.module if hasattr(model, 'module') else model
    actual_model.eval()
    evaluations = []

    # Handle case where metadata is not provided
    if test_metadata is None:
        test_metadata = [{}] * len(test_samples)

    with torch.no_grad():
        for sample_idx, (sample, meta) in enumerate(zip(test_samples, test_metadata)):
            input_ids = sample['input_ids'].unsqueeze(0).to(device)
            attention_mask = sample['attention_mask'].unsqueeze(0).to(device)
            pixel_values = sample.get('pixel_values')
            if pixel_values is not None:
                pixel_values = pixel_values.unsqueeze(0).to(device)

            # Find prompt end position (where labels become non-ignored)
            labels = sample['labels']
            prompt_end = (labels != -100).nonzero(as_tuple=True)[0]
            if len(prompt_end) > 0:
                prompt_end = prompt_end[0].item()
            else:
                logger.warning(
                    f"All labels are IGNORE_INDEX (-100) for test sample {sample_idx}. "
                    f"Skipping this sample (no valid ground truth)."
                )
                evaluations.append({
                    'question': '[skipped: all labels masked]',
                    'model_response': '[skipped]',
                    'correct_answer': '[skipped]',
                    'sample_type': meta.get('sample_type', 'unknown'),
                })
                continue

            # Extract prompt portion (already templated) and ground truth
            prompt_ids = input_ids[:, :prompt_end]
            prompt_mask = attention_mask[:, :prompt_end]
            prompt_text = tokenizer.decode(prompt_ids[0], skip_special_tokens=True)

            # Get ground truth (first assistant response only)
            # For multi-turn conversations, labels have multiple non-masked
            # regions (one per assistant turn). We only want the first one.
            first_response_end = prompt_end + 1
            for pos in range(prompt_end + 1, labels.shape[0]):
                if labels[pos].item() == -100:
                    first_response_end = pos
                    break
            else:
                first_response_end = labels.shape[0]
            gt_tokens = input_ids[0, prompt_end:first_response_end]
            gt_tokens = gt_tokens[gt_tokens != tokenizer.pad_token_id]
            ground_truth = tokenizer.decode(gt_tokens, skip_special_tokens=True)

            # Generate using pre-tokenized prompt (no double-templating)
            try:
                if pixel_values is not None:
                    response = actual_model.generate_from_ids(
                        input_ids=prompt_ids,
                        attention_mask=prompt_mask,
                        pixel_values=pixel_values,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                    )
                else:
                    response = "[Error: No pixel_values in sample]"
            except Exception as e:
                response = f"[Generation Error: {e}]"

            # Build evaluation result with metadata
            eval_result = {
                'question': prompt_text,
                'model_response': response,
                'correct_answer': ground_truth,
                'sample_type': meta.get('sample_type', 'unknown'),
            }

            # Add type-specific metadata
            sample_type = meta.get('sample_type', '')
            if sample_type == 'ocr':
                eval_result.update({
                    'pdf_path': meta.get('pdf_path', ''),
                    'pdf_name': meta.get('pdf_name', ''),
                    'page_num': meta.get('page_num', 0),
                    'image_info': f"{meta.get('pdf_name', '')} page {meta.get('page_num', '')}",
                })
            elif sample_type == 'caption':
                eval_result.update({
                    'image_path': meta.get('image_path', ''),
                    'prompt': meta.get('prompt', ''),
                })
            elif sample_type == 'instruction':
                eval_result.update({
                    'image_path': meta.get('image_path', ''),
                    'num_turns': meta.get('num_turns', 0),
                })

            evaluations.append(eval_result)

    return evaluations


def train_epoch(
    model,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler,
    scaler,
    config: TrainingConfig,
    epoch: int,
    global_step: int,
    device: torch.device,
    train_logger: Optional[TrainingLogger] = None,
    test_samples: Optional[List[Dict]] = None,
    test_metadata: Optional[List[Dict]] = None,
    tokenizer=None,
) -> Tuple[float, int]:
    """Train for one epoch."""
    model.train()
    total_loss = 0.0
    num_batches = 0

    progress_bar = tqdm(dataloader, desc=f"Epoch {epoch + 1}")
    optimizer.zero_grad()

    for step, batch in enumerate(progress_bar):
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)

        # Handle pixel_values if present
        pixel_values = batch.get('pixel_values')
        if pixel_values is not None:
            pixel_values = pixel_values.to(device)

        with torch.amp.autocast(
            'cuda',
            enabled=(config.mixed_precision != 'fp32'),
            dtype=torch.bfloat16 if config.mixed_precision == 'bf16' else torch.float16,
        ):
            # VLM forward pass requires pixel_values for image encoding
            if pixel_values is None:
                raise ValueError("pixel_values is required for VLM training. Check your dataset.")

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
                pixel_values=pixel_values,
            )

            # Handle dict or object return type
            if isinstance(outputs, dict):
                loss = outputs['loss'] / config.gradient_accumulation_steps
            else:
                loss = outputs.loss / config.gradient_accumulation_steps

        scaler.scale(loss).backward()
        total_loss += loss.item() * config.gradient_accumulation_steps
        num_batches += 1

        if (step + 1) % config.gradient_accumulation_steps == 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad()
            global_step += 1

            if global_step % config.logging_steps == 0:
                lr = scheduler.get_last_lr()[0]
                avg = total_loss / num_batches
                step_loss = loss.item() * config.gradient_accumulation_steps

                progress_bar.set_postfix({'loss': f'{step_loss:.4f}', 'avg': f'{avg:.4f}', 'lr': f'{lr:.2e}'})

                if train_logger:
                    train_logger.log_train_step(global_step, epoch + step / len(dataloader), step_loss, avg, lr)

            # Test evaluation at milestones
            if global_step % config.test_eval_steps == 0 and test_samples and tokenizer and train_logger:
                logger.info(f"Running test evaluation at step {global_step}...")
                evaluations = evaluate_test_samples(model, test_samples, test_metadata, tokenizer, device)
                for ev in evaluations:
                    train_logger.log_test_evaluation(global_step, ev['question'], ev['model_response'], ev['correct_answer'])
                train_logger.save_test_evaluation_json(global_step, evaluations)
                model.train()

    return total_loss / num_batches if num_batches > 0 else 0, global_step


def evaluate(model, dataloader: DataLoader, config: TrainingConfig, device: torch.device) -> float:
    """Evaluate on validation set."""
    model.eval()
    total_loss = 0.0
    num_batches = 0

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating", leave=False):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            pixel_values = batch.get('pixel_values')
            if pixel_values is not None:
                pixel_values = pixel_values.to(device)

            with torch.amp.autocast(
                'cuda',
                enabled=(config.mixed_precision != 'fp32'),
                dtype=torch.bfloat16 if config.mixed_precision == 'bf16' else torch.float16,
            ):
                # VLM forward pass requires pixel_values for image encoding
                if pixel_values is None:
                    raise ValueError("pixel_values is required for VLM evaluation. Check your dataset.")

                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                    pixel_values=pixel_values,
                )

            # Handle dict or object return type
            if isinstance(outputs, dict):
                total_loss += outputs['loss'].item()
            else:
                total_loss += outputs.loss.item()
            num_batches += 1

    return total_loss / num_batches if num_batches > 0 else 0


def save_checkpoint(model, tokenizer, optimizer, scheduler, config, output_dir, name, step, epoch):
    """Save checkpoint."""
    checkpoint_dir = os.path.join(output_dir, f'checkpoint-{name}')
    os.makedirs(checkpoint_dir, exist_ok=True)

    model_to_save = model.module if hasattr(model, 'module') else model
    model_to_save.save_pretrained(checkpoint_dir)
    tokenizer.save_pretrained(checkpoint_dir)

    state = {
        'optimizer': optimizer.state_dict(),
        'scheduler': scheduler.state_dict(),
        'global_step': step,
        'epoch': epoch,
        'config': vars(config),
    }
    torch.save(state, os.path.join(checkpoint_dir, 'training_state.bin'))
    logger.info(f"Checkpoint saved to {checkpoint_dir}")


# ============================================================================
# Post-Training Evaluation
# ============================================================================

def _run_post_training_eval(
    model,
    tokenizer,
    image_processor,
    config: TrainingConfig,
    device: torch.device,
    train_logger: TrainingLogger,
    global_step: int,
    train_test_samples: Optional[List[Dict]] = None,
    train_test_metadata: Optional[List[Dict]] = None,
):
    """Run post-training evaluation on License ID 5 STAIR samples and OCR samples."""
    logger.info("=" * 40)
    logger.info("Post-training evaluation: License ID 5 & OCR samples")
    logger.info("=" * 40)

    # 1. License ID 5 evaluation
    try:
        eval_samples_raw = load_stair_eval_samples_from_huggingface(
            image_dir=config.caption_data_dir,
            max_samples=10,
        )
        if eval_samples_raw and CaptionDataset is not None:
            # Create a temporary CaptionDataset for tokenization
            eval_dataset = CaptionDataset(
                samples=eval_samples_raw,
                tokenizer=tokenizer,
                image_processor=image_processor,
                max_seq_length=config.max_seq_length,
            )
            eval_tokenized = []
            eval_meta = []
            for i in range(len(eval_dataset)):
                try:
                    eval_tokenized.append(eval_dataset[i])
                    eval_meta.append({
                        'sample_type': 'caption_license5',
                        'image_path': eval_samples_raw[i].get('image_path', '<embedded>'),
                        'license_id': eval_samples_raw[i].get('license_id', 5),
                        'image_id': eval_samples_raw[i].get('image_id', ''),
                    })
                except Exception as e:
                    logger.warning(f"Failed to process License 5 eval sample {i}: {e}")

            if eval_tokenized:
                evaluations = evaluate_test_samples(
                    model, eval_tokenized, eval_meta, tokenizer, device,
                )
                # Add ground truth captions to results
                for ev, raw in zip(evaluations, eval_samples_raw):
                    ev['all_ground_truth_captions'] = raw.get('all_captions', [raw.get('caption', '')])

                output_path = train_logger.eval_dir / f"{train_logger.run_name}_license5_eval.json"
                with open(output_path, 'w', encoding='utf-8') as f:
                    json.dump({
                        "step": global_step,
                        "eval_type": "license5_stair",
                        "timestamp": datetime.now().isoformat(),
                        "evaluations": evaluations,
                    }, f, indent=2, ensure_ascii=False)
                logger.info(f"License 5 evaluation saved: {output_path} ({len(evaluations)} samples)")
            else:
                logger.warning("No License 5 evaluation samples could be processed")
        else:
            logger.info("No License 5 evaluation samples available (image_dir may not be set)")
    except Exception as e:
        logger.warning(f"License 5 evaluation failed: {e}")

    # 2. OCR samples evaluation (from training test samples)
    if train_test_samples and train_test_metadata:
        ocr_samples = []
        ocr_meta = []
        for sample, meta in zip(train_test_samples, train_test_metadata):
            if meta.get('sample_type') == 'ocr':
                ocr_samples.append(sample)
                ocr_meta.append(meta)

        if ocr_samples:
            try:
                evaluations = evaluate_test_samples(
                    model, ocr_samples, ocr_meta, tokenizer, device,
                )
                output_path = train_logger.eval_dir / f"{train_logger.run_name}_ocr_samples_eval.json"
                with open(output_path, 'w', encoding='utf-8') as f:
                    json.dump({
                        "step": global_step,
                        "eval_type": "ocr_samples",
                        "timestamp": datetime.now().isoformat(),
                        "evaluations": evaluations,
                    }, f, indent=2, ensure_ascii=False)
                logger.info(f"OCR samples evaluation saved: {output_path} ({len(evaluations)} samples)")
            except Exception as e:
                logger.warning(f"OCR samples evaluation failed: {e}")
        else:
            logger.info("No OCR test samples available for post-training evaluation")

    logger.info("Post-training evaluation complete")


# ============================================================================
# Main Training Function
# ============================================================================

def train(config: TrainingConfig):
    """Main training function."""
    rank, local_rank, world_size = setup_distributed()
    is_main = is_main_process(rank)

    if is_main:
        logger.info("=" * 60)
        logger.info("Phase 1 Stage 1-1: Vision-Language Pre-training with OCR")
        logger.info(f"Distributed: {world_size} GPUs")
        logger.info(f"LLM: {config.llm_path}")
        logger.info(f"Vision: {config.vision_tower}")
        logger.info(f"OCR Data: {config.ocr_data_dir}")
        logger.info("=" * 60)

    device = torch.device(f'cuda:{local_rank}' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(config.seed + rank)

    if is_main:
        os.makedirs(config.output_dir, exist_ok=True)

    if world_size > 1:
        dist.barrier()

    # SigLIP verification (before model loading)
    if is_main and config.verify_siglip:
        try:
            from utils.siglip_verifier import verify_siglip_model
            logger.info("Running SigLIP verification...")
            if not verify_siglip_model(config.vision_tower, device):
                logger.error("SigLIP verification failed! Check model path and GPU availability.")
                cleanup_distributed()
                return
            logger.info("SigLIP verification passed!")
        except ImportError as e:
            logger.warning(f"Could not import siglip_verifier: {e}. Skipping verification.")

    if world_size > 1:
        dist.barrier()

    run_name = config.run_name or f"stage1_1_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    train_logger = TrainingLogger(log_dir=config.output_dir, run_name=run_name) if is_main else None

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(config.llm_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Add special tokens for image handling
    special_tokens = {'additional_special_tokens': [IMAGE_TOKEN, IMAGE_END_TOKEN]}
    num_added = tokenizer.add_special_tokens(special_tokens)
    if is_main:
        logger.info(f"Added {num_added} special tokens: {IMAGE_TOKEN}, {IMAGE_END_TOKEN}")

    # Verify that <|eos|> token exists in tokenizer vocabulary (used as end-of-turn)
    eos_token = "<|eos|>"
    eos_ids = tokenizer.encode(eos_token, add_special_tokens=False)
    if is_main:
        if len(eos_ids) == 1:
            logger.info(f"EOS token '{eos_token}' found in tokenizer (id={eos_ids[0]})")
        else:
            logger.warning(
                f"EOS token '{eos_token}' is tokenized into {len(eos_ids)} sub-tokens: {eos_ids}. "
                "This may affect loss masking in tokenize_conversation_with_labels()."
            )
        logger.info(f"tokenizer.eos_token='{tokenizer.eos_token}', eos_token_id={tokenizer.eos_token_id}")

    # Load image processor (AnyRes controlled by config.use_anyres)
    base_processor = AutoImageProcessor.from_pretrained(config.vision_tower, trust_remote_code=True)
    if config.use_anyres and AnyResImageProcessor is not None:
        # Resolve vision image size from base processor
        size = getattr(base_processor, "size", {})
        if isinstance(size, dict):
            vision_image_size = size.get("height", size.get("shortest_edge", 384))
        elif isinstance(size, int):
            vision_image_size = size
        else:
            vision_image_size = 384
        image_processor = AnyResImageProcessor(
            processor=base_processor,
            patch_size=vision_image_size,
            use_anyres_9=True,
        )
        if is_main:
            logger.info(f"Using AnyRes-9 image processor (patch_size={vision_image_size})")
    else:
        image_processor = base_processor
        if is_main:
            if config.use_anyres:
                logger.warning("AnyResImageProcessor not available, using base processor")
            else:
                logger.info("AnyRes OFF (Stage 1): using base image processor")

    # Check if JapaneseVLM is available
    if JapaneseVLM is None:
        logger.error("JapaneseVLM not available. Cannot train VLM without vision components.")
        cleanup_distributed()
        return

    # Load VLM model (vision encoder + projector + LLM)
    # CRITICAL: With LoRA, we unfreeze the LLM so it can learn to use image embeddings.
    # The base LLM (llm-jp-4-8b) has never seen images, so training only the projector
    # won't work - the LLM doesn't know how to interpret the projected features.
    freeze_llm = not config.use_lora  # Unfreeze LLM when using LoRA

    logger.info(f"Loading JapaneseVLM with:")
    logger.info(f"  LLM: {config.llm_path}")
    logger.info(f"  Vision Tower: {config.vision_tower}")
    logger.info(f"  Freeze Vision Tower: True (always frozen)")
    logger.info(f"  Freeze LLM: {freeze_llm} (LoRA: {config.use_lora})")
    if config.use_lora:
        logger.info(f"  LoRA Config: r={config.lora_r}, alpha={config.lora_alpha}, dropout={config.lora_dropout}")

    model = JapaneseVLM(
        llm_name_or_path=config.llm_path,
        vision_tower_name=config.vision_tower,
        tokenizer=tokenizer,
        freeze_vision_tower=True,   # Always frozen
        freeze_llm=freeze_llm,      # Unfreeze when using LoRA
        use_anyres=config.use_anyres,
        use_lora=config.use_lora,
        lora_r=config.lora_r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        attn_implementation=config.attn_implementation,
        select_layer=config.select_layer,
    )

    # Ensure projector is in the same dtype as LLM (bfloat16) to avoid dtype mismatch
    # For PEFT models, get dtype from the base model
    if hasattr(model.llm, 'base_model'):
        # PEFT wrapped model
        llm_dtype = next(model.llm.base_model.parameters()).dtype
    else:
        llm_dtype = model.llm.dtype
    model.vision_projector = model.vision_projector.to(llm_dtype)
    if is_main:
        logger.info(f"Cast vision_projector to {llm_dtype} to match LLM dtype")

    if config.gradient_checkpointing:
        if hasattr(model.llm, 'gradient_checkpointing_enable'):
            model.llm.gradient_checkpointing_enable()
            logger.info("Gradient checkpointing enabled for LLM")
        else:
            logger.warning("LLM does not support gradient_checkpointing_enable()")
    else:
        if freeze_llm and not config.use_lora:
            logger.info(
                "Gradient checkpointing disabled (projector-only training). "
                "This avoids redundant LLM forward recomputation. "
                "Use --gradient_checkpointing if OOM occurs."
            )
        else:
            logger.info("Gradient checkpointing disabled")

    # Stage 1-1: Standard LLaVA approach - train only MLP projector
    # The projector learns to align vision features with LLM embedding space.
    # Stage 1-2 will train the LLM (optionally with LoRA) to use these features.
    if not config.use_lora:
        logger.info(
            "Stage 1-1 MLP-only training: Only the vision projector will be trained. "
            "This follows the standard LLaVA training procedure. "
            "Use --use_lora to also train the LLM if needed."
        )

    model = model.to(device)

    if world_size > 1:
        # Use find_unused_parameters=True since vision tower is frozen
        # With LoRA, the LLM is partially trained but frozen layers still exist
        model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True)

    # Load datasets: OCR + STAIR Captions (combined via ConcatDataset)
    datasets_to_concat = []

    # --- OCR dataset ---
    if is_main:
        logger.info(f"OCR mode: {config.ocr_mode}")

    if build_ocr_dataset is not None:
        try:
            ocr_dataset = build_ocr_dataset(
                ocr_mode=config.ocr_mode,
                pdf_dir=config.pdf_dir,
                tokenizer=tokenizer,
                image_processor=image_processor,
                max_seq_length=config.max_seq_length,
                dpi=config.dpi,
                # For precomputed mode
                ocr_data_dir=config.ocr_data_dir,
                # For paddle mode
                paddle_lang=config.paddle_lang,
                paddle_use_gpu=config.paddle_use_gpu,
                paddle_cache_dir=config.paddle_cache_dir,
                # For huggingface mode
                hf_cache_dir=config.hf_cache_dir,
            )
            if len(ocr_dataset) > 0:
                datasets_to_concat.append(ocr_dataset)
                if is_main:
                    logger.info(f"OCR dataset: {len(ocr_dataset)} samples")
        except Exception as e:
            logger.error(f"Failed to build OCR dataset: {e}")
    elif OCRDataset is not None:
        # Fallback to direct OCRDataset if factory not available
        ocr_dataset = OCRDataset(
            ocr_data_dir=config.ocr_data_dir,
            pdf_dir=config.pdf_dir,
            tokenizer=tokenizer,
            image_processor=image_processor,
            max_seq_length=config.max_seq_length,
            dpi=config.dpi,
        )
        if len(ocr_dataset) > 0:
            datasets_to_concat.append(ocr_dataset)
            if is_main:
                logger.info(f"OCR dataset: {len(ocr_dataset)} samples")

    # --- STAIR Captions dataset (license_id=4 only, with multi-caption random sampling) ---
    if config.use_stair and build_caption_dataset is not None:
        try:
            # Use stair_image_dir if provided, otherwise fall back to caption_data_dir
            stair_img_dir = config.stair_image_dir or config.caption_data_dir
            caption_dataset = build_caption_dataset(
                tokenizer=tokenizer,
                image_processor=image_processor,
                stair_image_dir=stair_img_dir,
                max_seq_length=config.max_seq_length,
                filter_by_license=True,  # license_id=4 only
                use_huggingface=True,
            )
            if len(caption_dataset) > 0:
                datasets_to_concat.append(caption_dataset)
                if is_main:
                    logger.info(f"STAIR Captions dataset: {len(caption_dataset)} samples")
        except Exception as e:
            if is_main:
                logger.warning(f"Failed to build STAIR Captions dataset: {e}")
                logger.warning("Continuing with OCR data only. Check network connectivity for HuggingFace access.")
    elif config.use_stair and build_caption_dataset is None:
        if is_main:
            logger.warning("build_caption_dataset not available, skipping STAIR Captions")

    if len(datasets_to_concat) == 0:
        logger.error("No data found. Exiting.")
        cleanup_distributed()
        return
    elif len(datasets_to_concat) == 1:
        full_dataset = datasets_to_concat[0]
    else:
        full_dataset = ConcatDataset(datasets_to_concat)

    if is_main:
        logger.info(f"Total training dataset: {len(full_dataset)} samples")

    if len(full_dataset) == 0:
        logger.error("No data found. Exiting.")
        cleanup_distributed()
        return

    # Extract test samples with metadata
    random.seed(config.seed)
    all_indices = list(range(len(full_dataset)))
    test_indices = random.sample(all_indices, min(config.num_test_samples, len(all_indices)))
    train_val_indices = [i for i in all_indices if i not in test_indices]

    # Split train/val
    val_size = int(len(train_val_indices) * config.val_split_ratio)
    random.shuffle(train_val_indices)

    train_dataset = Subset(full_dataset, train_val_indices[val_size:])
    val_dataset = Subset(full_dataset, train_val_indices[:val_size])

    # Collect test samples and their metadata
    test_samples = []
    test_metadata = []
    for idx in test_indices:
        test_samples.append(full_dataset[idx])
        # Get metadata if the dataset supports it
        if hasattr(full_dataset, 'get_sample_metadata'):
            test_metadata.append(full_dataset.get_sample_metadata(idx))
        elif hasattr(full_dataset, 'datasets'):  # ConcatDataset
            # Handle concatenated datasets
            cumulative_size = 0
            meta_found = False
            for ds in full_dataset.datasets:
                if idx < cumulative_size + len(ds):
                    local_idx = idx - cumulative_size
                    if hasattr(ds, 'get_sample_metadata'):
                        test_metadata.append(ds.get_sample_metadata(local_idx))
                        meta_found = True
                    break
                cumulative_size += len(ds)
            if not meta_found:
                test_metadata.append({'sample_type': 'unknown'})
        else:
            test_metadata.append({'sample_type': 'unknown'})

    logger.info(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}, Test: {len(test_samples)}")

    # Dataloaders
    train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True) if world_size > 1 else None
    val_sampler = DistributedSampler(val_dataset, num_replicas=world_size, rank=rank, shuffle=False) if world_size > 1 else None

    # DataLoader with performance optimizations:
    # - persistent_workers: Keep worker processes alive between iterations (avoids respawn overhead)
    # - prefetch_factor: Pre-load batches in the background (overlaps data loading with GPU compute)
    dl_kwargs = dict(pin_memory=True)
    if config.num_workers > 0:
        dl_kwargs.update(persistent_workers=True, prefetch_factor=2)

    train_loader = DataLoader(
        train_dataset, batch_size=config.batch_size, shuffle=(train_sampler is None),
        sampler=train_sampler, num_workers=config.num_workers, drop_last=True,
        **dl_kwargs,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=config.batch_size, shuffle=False,
        sampler=val_sampler, num_workers=config.num_workers,
        **dl_kwargs,
    )

    # Optimizer and scheduler - only train parameters with requires_grad=True (projector only)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if is_main:
        num_trainable = sum(p.numel() for p in trainable_params)
        logger.info(f"Training {len(trainable_params)} parameter groups ({num_trainable:,} parameters)")
    optimizer = torch.optim.AdamW(trainable_params, lr=config.learning_rate, weight_decay=config.weight_decay)

    num_steps = (len(train_loader) * config.epochs) // config.gradient_accumulation_steps
    warmup_steps = int(num_steps * config.warmup_ratio)

    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=num_steps)
    scaler = torch.amp.GradScaler('cuda', enabled=(config.mixed_precision == 'fp16'))

    if is_main:
        logger.info(f"Training steps: {num_steps}, Warmup: {warmup_steps}")
        logger.info(f"Effective batch: {config.batch_size} x {config.gradient_accumulation_steps} x {world_size}")

    # Training loop
    global_step = 0
    best_val_loss = float('inf')

    # Run initial evaluation before training (if enabled)
    if is_main and config.test_eval_at_start and test_samples and tokenizer and train_logger:
        logger.info("Running initial test evaluation before training (step 0)...")
        evaluations = evaluate_test_samples(model, test_samples, test_metadata, tokenizer, device)
        for ev in evaluations:
            train_logger.log_test_evaluation("step0", ev['question'], ev['model_response'], ev['correct_answer'])
        train_logger.save_test_evaluation_json("step0", evaluations)
        logger.info(f"Initial evaluation complete. Results saved to eval_outputs/")

    for epoch in range(config.epochs):
        if train_sampler:
            train_sampler.set_epoch(epoch)

        avg_loss, global_step = train_epoch(
            model, train_loader, optimizer, scheduler, scaler,
            config, epoch, global_step, device, train_logger,
            test_samples, test_metadata, tokenizer,
        )

        if is_main:
            logger.info(f"Epoch {epoch + 1} loss: {avg_loss:.4f}")

        val_loss = evaluate(model, val_loader, config, device)

        if is_main:
            logger.info(f"Epoch {epoch + 1} val loss: {val_loss:.4f}")

            if train_logger:
                train_logger.log_eval(global_step, epoch + 1, val_loss)
                train_logger.log_epoch(epoch + 1, avg_loss, val_loss)

            # Run per-epoch test evaluation (if enabled)
            if config.eval_per_epoch and test_samples and tokenizer and train_logger:
                logger.info(f"Running end-of-epoch {epoch + 1} test evaluation...")
                evaluations = evaluate_test_samples(model, test_samples, test_metadata, tokenizer, device)
                for ev in evaluations:
                    train_logger.log_test_evaluation(f"epoch{epoch+1}", ev['question'], ev['model_response'], ev['correct_answer'])
                train_logger.save_test_evaluation_json(f"epoch{epoch+1}", evaluations)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                save_checkpoint(model, tokenizer, optimizer, scheduler, config, config.output_dir, 'best', global_step, epoch)

            save_checkpoint(model, tokenizer, optimizer, scheduler, config, config.output_dir, f'epoch{epoch+1}', global_step, epoch)

        if world_size > 1:
            dist.barrier()

    if is_main:
        save_checkpoint(model, tokenizer, optimizer, scheduler, config, config.output_dir, 'final', global_step, epoch)

        # Post-training evaluation: License ID 5 samples & OCR samples
        if train_logger and load_stair_eval_samples_from_huggingface is not None:
            _run_post_training_eval(
                model, tokenizer, image_processor, config, device, train_logger, global_step,
                test_samples, test_metadata,
            )

        if train_logger:
            train_logger.finalize()

        logger.info(f"Training complete. Model saved to {config.output_dir}")

    cleanup_distributed()


# ============================================================================
# Main Entry Point
# ============================================================================

def parse_args() -> TrainingConfig:
    parser = argparse.ArgumentParser(description="Phase 1 Stage 1-1: VLM Pre-training with OCR")

    parser.add_argument('--llm_path', type=str, default='llm-jp/llm-jp-4-8b')
    parser.add_argument('--vision_tower', type=str, default='google/siglip2-so400m-patch14-384')
    parser.add_argument('--use_anyres', action='store_true', default=False,
                        help='Enable AnyRes multi-crop (default: OFF for Stage 1)')
    parser.add_argument('--no_anyres', dest='use_anyres', action='store_false',
                        help='Disable AnyRes (standard for Stage 1 projector-only training)')
    parser.add_argument('--select_layer', type=int, default=-2,
                        help='Vision encoder layer to extract features from (-2 = second-to-last)')
    parser.add_argument('--ocr_data_dir', type=str, default='./data/prepared_data/ocr')
    parser.add_argument('--pdf_dir', type=str, default='./data/pdf_downloads/other_pdfs')
    parser.add_argument('--output_dir', type=str, default='./outputs/phase1/stage1-1')

    parser.add_argument('--batch_size', type=int, default=2)
    parser.add_argument('--gradient_accumulation_steps', type=int, default=64)
    parser.add_argument('--gradient_checkpointing', action='store_true', default=False,
                        help='Enable gradient checkpointing (trades compute for memory). '
                             'Off by default for projector-only training. Enable if OOM occurs.')
    parser.add_argument('--no_gradient_checkpointing', dest='gradient_checkpointing', action='store_false')
    parser.add_argument('--epochs', type=int, default=2)
    parser.add_argument('--learning_rate', type=float, default=1e-3,
                        help='Learning rate (1e-3 for projector-only training per LLaVA-OneVision)')
    parser.add_argument('--warmup_ratio', type=float, default=0.03)

    parser.add_argument('--max_seq_length', type=int, default=2048)
    parser.add_argument('--mixed_precision', type=str, default='bf16')

    parser.add_argument('--use_lora', action='store_true', default=False,
                        help='Use LoRA for LLM fine-tuning (default: False for Stage 1-1 MLP-only training)')
    parser.add_argument('--no_lora', dest='use_lora', action='store_false',
                        help='Disable LoRA (standard for Stage 1-1, trains only MLP projector)')
    parser.add_argument('--lora_r', type=int, default=64, help='LoRA rank (default: 64)')
    parser.add_argument('--lora_alpha', type=int, default=128, help='LoRA alpha (default: 128)')

    parser.add_argument('--attn_implementation', type=str, default='auto',
                        choices=['auto', 'flash_attention_2', 'sdpa', 'eager'],
                        help='Attention implementation for LLM (auto tries flash_attention_2 → sdpa → eager)')

    parser.add_argument('--run_name', type=str, default=None)
    parser.add_argument('--save_steps', type=int, default=500)
    parser.add_argument('--eval_steps', type=int, default=250)
    parser.add_argument('--test_eval_steps', type=int, default=100, help='Interval for test evaluation (default: 100)')
    parser.add_argument('--logging_steps', type=int, default=10)
    parser.add_argument('--num_test_samples', type=int, default=10)
    parser.add_argument('--test_eval_at_start', action='store_true', default=True, help='Run test evaluation before training')
    parser.add_argument('--no_test_eval_at_start', dest='test_eval_at_start', action='store_false')
    parser.add_argument('--eval_per_epoch', action='store_true', default=False, help='Run test evaluation at end of each epoch')

    parser.add_argument('--val_split_ratio', type=float, default=0.1)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--dpi', type=int, default=150)

    # OCR mode configuration
    parser.add_argument('--ocr_mode', type=str, default='huggingface',
                        choices=['precomputed', 'paddle', 'huggingface', 'both'],
                        help='OCR mode: huggingface (HF dataset), precomputed (local markdown), paddle (PaddleOCR), or both')
    parser.add_argument('--paddle_lang', type=str, default='japan',
                        help='PaddleOCR language (default: japan)')
    parser.add_argument('--paddle_use_gpu', action='store_true', default=False,
                        help='Use GPU for PaddleOCR (default: False to avoid CUDA conflict)')
    parser.add_argument('--no_paddle_gpu', dest='paddle_use_gpu', action='store_false',
                        help='Disable GPU for PaddleOCR')
    parser.add_argument('--paddle_cache_dir', type=str, default=None,
                        help='Cache directory for PaddleOCR results')
    parser.add_argument('--hf_cache_dir', type=str, default=None,
                        help='Cache directory for HuggingFace dataset downloads')
    parser.add_argument('--verify_siglip', action='store_true', default=True,
                        help='Verify SigLIP model loads correctly at startup')
    parser.add_argument('--no_verify_siglip', dest='verify_siglip', action='store_false',
                        help='Skip SigLIP verification')

    args = parser.parse_args()
    return TrainingConfig(**vars(args))


def main():
    config = parse_args()

    logger.info("=" * 60)
    logger.info("Phase 1 Stage 1-1: Vision-Language Pre-training with OCR")
    logger.info(f"LLM: {config.llm_path}")
    logger.info(f"Vision: {config.vision_tower}")
    logger.info(f"Output: {config.output_dir}")
    logger.info("=" * 60)

    train(config)
    logger.info("Done!")


if __name__ == '__main__':
    main()
