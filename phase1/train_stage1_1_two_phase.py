#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
train_stage1_1_two_phase.py - Two-Phase VLM Pre-training

This script implements a two-phase training strategy:
  Phase 1: STAIR-Captions (shunk031/STAIR-Captions) for N epochs (default: 10)
  Phase 2: OCR data for M epochs (default: 1)

After each epoch, generates evaluation CSV with:
  - Question (input prompt)
  - Ground truth (correct answer)
  - Model output (generated response)

Evaluates on 4-5 subsets sampled from STAIR-Captions.

Architecture:
    LLaVA-OneVision + (SigLIP-v2 + MLP)

ABCI Usage:
    # Single GPU
    python 3_vlm_pretraining/train_stage1_1_two_phase.py \
        --llm_path llm-jp/llm-jp-4-8b \
        --vision_tower google/siglip2-giant-opt-patch16-384 \
        --ocr_data_dir ./data/prepared_data/ocr \
        --pdf_dir ./data/pdf_downloads/other_pdfs \
        --stair_epochs 10 \
        --ocr_epochs 1

Output:
    ./outputs/phase1/stage1-1/
    ./outputs/phase1/stage1-1/eval_outputs/  (CSV files per epoch)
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
from datasets import load_dataset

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

# Import package modules
try:
    from data.ocr_qa_datasets import OCRDataset, build_ocr_dataset
except Exception as e:
    logger.warning(f"Failed to import OCRDataset: {e}")
    OCRDataset = None
    build_ocr_dataset = None

try:
    from data.datasets import (
        CaptionDataset,
        VLMDataCollator,
        build_caption_dataset,
    )
    from data.preprocessing import AnyResImageProcessor
except Exception as e:
    logger.warning(f"Failed to import datasets: {e}")
    CaptionDataset = None
    VLMDataCollator = None
    load_stair_captions_from_huggingface = None
    AnyResImageProcessor = None

try:
    from models.vlm import JapaneseVLM
except Exception as e:
    logger.warning(f"Failed to import JapaneseVLM: {e}")
    JapaneseVLM = None

try:
    from utils.constants import IMAGE_TOKEN, IMAGE_END_TOKEN, IGNORE_INDEX, DEFAULT_CAPTION_PROMPT
except Exception as e:
    logger.warning(f"Failed to import special tokens: {e}")
    IMAGE_TOKEN = "<image>"
    IMAGE_END_TOKEN = "</image>"
    IGNORE_INDEX = -100
    DEFAULT_CAPTION_PROMPT = "この画像を説明してください。"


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
# Evaluation Logger with STAIR-Captions Subsets
# ============================================================================

class TwoPhaseTrainingLogger:
    """Training logger with epoch-end evaluation on STAIR-Captions subsets."""

    def __init__(self, log_dir: str, run_name: str, num_eval_subsets: int = 5):
        self.log_dir = Path(log_dir)
        self.run_name = run_name
        self.num_eval_subsets = num_eval_subsets

        self.metrics_dir = self.log_dir / "metrics"
        self.plots_dir = self.log_dir / "plots"
        self.eval_dir = self.log_dir / "eval_outputs"

        for d in [self.metrics_dir, self.plots_dir, self.eval_dir]:
            d.mkdir(parents=True, exist_ok=True)

        # Training metrics CSV
        self.train_csv = self.metrics_dir / f"{run_name}_train.csv"
        self.eval_csv = self.metrics_dir / f"{run_name}_eval.csv"

        self._init_csv(self.train_csv, ["step", "epoch", "phase", "loss", "avg_loss", "lr", "timestamp"])
        self._init_csv(self.eval_csv, ["step", "epoch", "phase", "val_loss", "timestamp"])

        self.train_metrics = []
        self.eval_metrics = []
        self.epoch_metrics = []

    def _init_csv(self, path: Path, headers: List[str]):
        with open(path, 'w', newline='', encoding='utf-8') as f:
            csv.writer(f).writerow(headers)

    def log_train_step(self, step: int, epoch: float, phase: str, loss: float, avg_loss: float, lr: float):
        with open(self.train_csv, 'a', newline='', encoding='utf-8') as f:
            csv.writer(f).writerow([step, epoch, phase, loss, avg_loss, lr, datetime.now().isoformat()])
        self.train_metrics.append({
            "step": step, "epoch": epoch, "phase": phase,
            "loss": loss, "avg_loss": avg_loss, "lr": lr
        })

    def log_eval(self, step: int, epoch: int, phase: str, val_loss: float):
        with open(self.eval_csv, 'a', newline='', encoding='utf-8') as f:
            csv.writer(f).writerow([step, epoch, phase, val_loss, datetime.now().isoformat()])
        self.eval_metrics.append({"step": step, "epoch": epoch, "phase": phase, "val_loss": val_loss})

    def log_epoch(self, epoch: int, phase: str, train_loss: float, val_loss: float):
        self.epoch_metrics.append({
            "epoch": epoch, "phase": phase,
            "train_loss": train_loss, "val_loss": val_loss
        })

    def save_epoch_evaluation_csv(
        self,
        epoch: int,
        phase: str,
        evaluations: List[Dict[str, Any]],
        subset_name: str = "all",
    ):
        """
        Save evaluation results to CSV after each epoch.

        Args:
            epoch: Current epoch number
            phase: Training phase ('stair' or 'ocr')
            evaluations: List of {question, model_response, correct_answer, ...}
            subset_name: Name of the evaluation subset
        """
        csv_path = self.eval_dir / f"{self.run_name}_epoch{epoch}_{phase}_{subset_name}_eval.csv"

        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([
                "epoch", "phase", "subset", "question", "model_output", "ground_truth",
                "image_path", "sample_type"
            ])

            for ev in evaluations:
                q = str(ev.get('question', '')).replace('\n', ' ').replace('\r', '')
                r = str(ev.get('model_response', '')).replace('\n', ' ').replace('\r', '')
                a = str(ev.get('correct_answer', '')).replace('\n', ' ').replace('\r', '')
                img = ev.get('image_path', '')
                stype = ev.get('sample_type', 'unknown')

                writer.writerow([epoch, phase, subset_name, q, r, a, img, stype])

        logger.info(f"Saved evaluation CSV: {csv_path}")

        # Also save as JSON for detailed analysis
        json_path = self.eval_dir / f"{self.run_name}_epoch{epoch}_{phase}_{subset_name}_eval.json"
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump({
                "epoch": epoch,
                "phase": phase,
                "subset": subset_name,
                "timestamp": datetime.now().isoformat(),
                "num_samples": len(evaluations),
                "evaluations": evaluations,
            }, f, indent=2, ensure_ascii=False)

    def plot_metrics(self):
        if not self.train_metrics:
            return

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle(f"Two-Phase Training Dashboard - {self.run_name}")

        steps = [m["step"] for m in self.train_metrics]
        losses = [m["avg_loss"] for m in self.train_metrics]
        lrs = [m["lr"] for m in self.train_metrics]
        phases = [m["phase"] for m in self.train_metrics]

        # Color-code by phase
        colors = ['blue' if p == 'stair' else 'green' for p in phases]

        axes[0, 0].scatter(steps, losses, c=colors, alpha=0.5, s=2)
        axes[0, 0].set_xlabel("Step")
        axes[0, 0].set_ylabel("Loss")
        axes[0, 0].set_title("Training Loss (blue=STAIR, green=OCR)")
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
            phases_list = [m["phase"] for m in self.epoch_metrics]
            labels = [f"E{e} ({p})" for e, p in zip(epochs, phases_list)]
            train_losses = [m["train_loss"] for m in self.epoch_metrics]
            val_losses = [m["val_loss"] for m in self.epoch_metrics]

            x = range(len(epochs))
            axes[1, 1].plot(x, train_losses, 'o-', label="Train")
            axes[1, 1].plot(x, val_losses, 's-', label="Val")
            axes[1, 1].set_xticks(x)
            axes[1, 1].set_xticklabels(labels, rotation=45, ha='right')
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
class TwoPhaseConfig:
    """Configuration for two-phase training."""

    # Model paths
    llm_path: str = field(default="llm-jp/llm-jp-4-8b")
    vision_tower: str = field(default="google/siglip2-giant-opt-patch16-384")

    # Data paths
    ocr_data_dir: str = field(default="./data/prepared_data/ocr")
    pdf_dir: str = field(default="./data/pdf_downloads/other_pdfs")
    image_dir: Optional[str] = field(default=None)  # For COCO images

    # Output
    output_dir: str = field(default="./outputs/phase1/stage1-1")

    # Training hyperparameters
    batch_size: int = field(default=2)
    # Effective batch = batch_size * grad_accum * world_size. Target: 256 (1 GPU: 2*128=256)
    gradient_accumulation_steps: int = field(default=128)
    gradient_checkpointing: bool = field(default=True)

    # Two-phase epochs
    stair_epochs: int = field(default=10)  # STAIR-Captions epochs
    ocr_epochs: int = field(default=1)      # OCR epochs

    # Learning rate settings
    # - Projector uses learning_rate (default 1e-3 for randomly initialized MLP)
    # - LLM uses llm_learning_rate (default 1e-5, only if trainable via LoRA)
    learning_rate: float = field(default=1e-3)
    llm_learning_rate: float = field(default=1e-5)  # Separate LR for LLM (if trainable)
    warmup_ratio: float = field(default=0.1)  # Increased from 0.03 for stability
    weight_decay: float = field(default=0.0)
    max_grad_norm: float = field(default=1.0)

    # Early stopping settings
    early_stopping_patience: int = field(default=3)  # Stop after N epochs of increasing val loss
    early_stopping_threshold: float = field(default=0.1)  # Stop if val_loss increases by this ratio

    # Model settings
    max_seq_length: int = field(default=2048)
    mixed_precision: str = field(default="bf16")

    # LoRA configuration
    use_lora: bool = field(default=False)
    lora_r: int = field(default=64)
    lora_alpha: int = field(default=128)
    lora_dropout: float = field(default=0.05)

    # Evaluation
    run_name: Optional[str] = field(default=None)
    save_steps: int = field(default=500)
    eval_steps: int = field(default=250)
    test_eval_steps: int = field(default=100)
    logging_steps: int = field(default=10)
    num_test_samples: int = field(default=10)
    test_eval_at_start: bool = field(default=True)
    eval_per_epoch: bool = field(default=True)
    eval_on_stair_subsets: bool = field(default=True)  # Evaluate on 4-5 subsets

    # Data splits
    val_split_ratio: float = field(default=0.1)
    seed: int = field(default=42)
    num_workers: int = field(default=4)
    dpi: int = field(default=150)

    # OCR mode
    ocr_mode: str = field(default="huggingface")  # "huggingface", "precomputed", "paddle", or "both"
    paddle_lang: str = field(default="japan")
    paddle_use_gpu: bool = field(default=False)  # CPU to avoid CUDA conflict with PyTorch in DataLoader workers
    paddle_cache_dir: Optional[str] = field(default=None)
    hf_cache_dir: Optional[str] = field(default=None)
    verify_siglip: bool = field(default=True)
    require_paddle_ocr: bool = field(default=False)
    skip_ocr_if_empty: bool = field(default=False)


# ============================================================================
# Dataset Loading with Subset Sampling
# ============================================================================

def load_stair_dataset_with_subsets(
    tokenizer,
    image_processor,
    config: TwoPhaseConfig,
    num_subsets: int = 5,
    samples_per_subset: int = 100,
) -> Tuple[CaptionDataset, List[List[Dict]]]:
    """
    Load STAIR-Captions dataset and create evaluation subsets.

    Returns:
        Tuple of (full_dataset, list_of_eval_subsets)
    """
    logger.info("Loading STAIR-Captions from HuggingFace: shunk031/STAIR-Captions")

    if not config.image_dir:
        logger.error(
            "image_dir is not set. STAIR-Captions requires MS-COCO train2014 images. "
            "Set --image_dir to a folder containing COCO images "
            "(e.g., <IMAGE_DIR>/coco/train2014/COCO_train2014_*.jpg)."
        )
        return None, []

    # Build dataset with image presence checks
    try:
        dataset = build_caption_dataset(
            tokenizer=tokenizer,
            image_processor=image_processor,
            stair_image_dir=config.image_dir,
            max_seq_length=min(config.max_seq_length, 512),
            filter_by_license=True,
            use_huggingface=True,
        )
    except ValueError as e:
        logger.error(str(e))
        return None, []

    samples = dataset.samples if dataset is not None else []

    if len(samples) == 0:
        logger.error("No STAIR-Captions samples loaded!")
        return None, []

    logger.info(f"Loaded {len(samples)} STAIR-Captions samples")

    # Create evaluation subsets (4-5 random subsets)
    random.seed(config.seed)
    all_indices = list(range(len(samples)))
    random.shuffle(all_indices)

    eval_subsets = []
    eval_subset_names = [
        "subset_1_random",
        "subset_2_random",
        "subset_3_random",
        "subset_4_random",
        "subset_5_mixed",
    ]

    # Create num_subsets evaluation subsets
    for i in range(min(num_subsets, 5)):
        start_idx = i * samples_per_subset
        end_idx = start_idx + samples_per_subset
        if end_idx > len(all_indices):
            end_idx = len(all_indices)
            start_idx = max(0, end_idx - samples_per_subset)

        subset_indices = all_indices[start_idx:end_idx]
        subset_samples = [samples[idx] for idx in subset_indices]
        eval_subsets.append({
            'name': eval_subset_names[i],
            'samples': subset_samples,
        })

    logger.info(f"Created {len(eval_subsets)} evaluation subsets with ~{samples_per_subset} samples each")

    return dataset, eval_subsets


def check_existing_ocr_dataset(ocr_data_dir: str) -> bool:
    """Check if existing OCR dataset data is available."""
    ocr_path = Path(ocr_data_dir)
    if not ocr_path.exists():
        return False

    # Check for markdown files
    md_files = list(ocr_path.glob("**/*.md"))
    if len(md_files) > 0:
        logger.info(f"Found {len(md_files)} existing OCR markdown files in {ocr_data_dir}")
        return True

    return False


def check_paddle_ocr_available() -> Tuple[bool, str]:
    """Check PaddleOCR + PyMuPDF availability for paddle OCR mode."""
    try:
        import paddleocr  # noqa: F401
    except Exception as e:
        return False, f"PaddleOCR not available: {e}"
    try:
        import fitz  # noqa: F401
    except Exception as e:
        return False, f"PyMuPDF (fitz) not available: {e}"
    return True, ""


def resolve_vision_image_size(image_processor, fallback: int = 384) -> int:
    """Resolve square image size from an AutoImageProcessor instance."""
    if image_processor is None:
        return fallback

    size = getattr(image_processor, "size", None)
    if isinstance(size, dict):
        if "height" in size and "width" in size:
            return int(max(size["height"], size["width"]))
        if "shortest_edge" in size:
            return int(size["shortest_edge"])
    elif isinstance(size, int):
        return int(size)

    crop = getattr(image_processor, "crop_size", None)
    if isinstance(crop, dict):
        if "height" in crop and "width" in crop:
            return int(max(crop["height"], crop["width"]))
        if "shortest_edge" in crop:
            return int(crop["shortest_edge"])
    elif isinstance(crop, int):
        return int(crop)

    return fallback


# ============================================================================
# Evaluation Functions
# ============================================================================

def evaluate_on_samples(
    model,
    samples: List[Dict],
    tokenizer,
    image_processor,
    device: torch.device,
    max_new_tokens: int = 256,
) -> List[Dict]:
    """
    Evaluate model on a list of caption samples.

    Returns list of {question, model_response, correct_answer, image_path, sample_type}
    """
    actual_model = model.module if hasattr(model, 'module') else model
    actual_model.eval()
    evaluations = []

    from PIL import Image

    with torch.no_grad():
        for sample in tqdm(samples, desc="Evaluating", leave=False):
            image_path = sample.get('image_path', '')
            caption = sample.get('caption', '')

            # Load image
            try:
                if image_path and os.path.exists(image_path):
                    image = Image.open(image_path).convert('RGB')
                else:
                    image = Image.new('RGB', (256, 256), color='black')
                pixel_values = image_processor(image).unsqueeze(0).to(device)
            except Exception as e:
                logger.warning(f"Failed to load image {image_path}: {e}")
                image = Image.new('RGB', (256, 256), color='black')
                pixel_values = image_processor(image).unsqueeze(0).to(device)

            # Create prompt
            prompt = DEFAULT_CAPTION_PROMPT

            # Generate response with repetition penalty to prevent loops
            try:
                response = actual_model.generate(
                    pixel_values=pixel_values,
                    prompt=prompt,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    repetition_penalty=1.2,
                    no_repeat_ngram_size=3,
                )
            except Exception as e:
                response = f"[Generation Error: {e}]"

            evaluations.append({
                'question': prompt,
                'model_response': response,
                'correct_answer': caption,
                'image_path': image_path,
                'sample_type': 'caption',
            })

    return evaluations


# ============================================================================
# Training Functions
# ============================================================================

def train_epoch(
    model,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler,
    scaler,
    config: TwoPhaseConfig,
    epoch: int,
    phase: str,
    global_step: int,
    device: torch.device,
    tokenizer,
    is_main: bool,
    train_logger: Optional[TwoPhaseTrainingLogger] = None,
) -> Tuple[float, int]:
    """Train for one epoch."""
    model.train()
    total_loss = 0.0
    num_batches = 0

    progress_bar = tqdm(dataloader, desc=f"Epoch {epoch + 1} ({phase})")
    optimizer.zero_grad()

    for step, batch in enumerate(progress_bar):
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)
        pixel_values = batch.get('pixel_values')
        if pixel_values is not None:
            pixel_values = pixel_values.to(device)

        with torch.cuda.amp.autocast(
            enabled=(config.mixed_precision != 'fp32'),
            dtype=torch.bfloat16 if config.mixed_precision == 'bf16' else torch.float16,
        ):
            if pixel_values is None:
                raise ValueError("pixel_values is required for VLM training")

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
                pixel_values=pixel_values,
            )

            if isinstance(outputs, dict):
                loss = outputs['loss'] / config.gradient_accumulation_steps
            else:
                loss = outputs.loss / config.gradient_accumulation_steps

        scaler.scale(loss).backward()
        total_loss += loss.item() * config.gradient_accumulation_steps
        num_batches += 1

        if (step + 1) % config.gradient_accumulation_steps == 0:
            scaler.unscale_(optimizer)

            # Monitor gradients before clipping (every 100 steps)
            if global_step % 100 == 0:
                grad_norms = {}
                actual_model = model.module if hasattr(model, 'module') else model
                # Projector gradient norm
                proj_grad = torch.nn.utils.clip_grad_norm_(
                    actual_model.vision_projector.parameters(), float('inf')
                )
                grad_norms['projector'] = proj_grad.item() if torch.is_tensor(proj_grad) else proj_grad
                # LLM gradient norm (if trainable)
                llm_trainable = [p for p in actual_model.llm.parameters() if p.requires_grad and p.grad is not None]
                if llm_trainable:
                    llm_grad = torch.sqrt(sum(p.grad.norm() ** 2 for p in llm_trainable))
                    grad_norms['llm'] = llm_grad.item()
                logger.debug(f"Step {global_step} gradients: {grad_norms}")

            torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad()
            global_step += 1

            if (
                phase == "ocr"
                and config.save_steps > 0
                and global_step > 0
                and global_step % config.save_steps == 0
                and is_main
            ):
                save_checkpoint(
                    model,
                    tokenizer,
                    optimizer,
                    scheduler,
                    config,
                    config.output_dir,
                    f"ocr_step{global_step}",
                    global_step,
                    epoch,
                    "ocr",
                )

            if global_step % config.logging_steps == 0:
                lr = scheduler.get_last_lr()[0]
                avg = total_loss / num_batches
                step_loss = loss.item() * config.gradient_accumulation_steps

                progress_bar.set_postfix({
                    'loss': f'{step_loss:.4f}',
                    'avg': f'{avg:.4f}',
                    'lr': f'{lr:.2e}'
                })

                if train_logger:
                    train_logger.log_train_step(global_step, epoch + step / len(dataloader), phase, step_loss, avg, lr)

    return total_loss / num_batches if num_batches > 0 else 0, global_step


def evaluate(model, dataloader: DataLoader, config: TwoPhaseConfig, device: torch.device) -> float:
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

            with torch.cuda.amp.autocast(
                enabled=(config.mixed_precision != 'fp32'),
                dtype=torch.bfloat16 if config.mixed_precision == 'bf16' else torch.float16,
            ):
                if pixel_values is None:
                    raise ValueError("pixel_values is required for VLM evaluation")

                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                    pixel_values=pixel_values,
                )

            if isinstance(outputs, dict):
                total_loss += outputs['loss'].item()
            else:
                total_loss += outputs.loss.item()
            num_batches += 1

    return total_loss / num_batches if num_batches > 0 else 0


def save_checkpoint(model, tokenizer, optimizer, scheduler, config, output_dir, name, step, epoch, phase):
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
        'phase': phase,
        'config': vars(config),
    }
    torch.save(state, os.path.join(checkpoint_dir, 'training_state.bin'))
    logger.info(f"Checkpoint saved to {checkpoint_dir}")


# ============================================================================
# Main Training Function
# ============================================================================

def train(config: TwoPhaseConfig):
    """Main two-phase training function."""
    rank, local_rank, world_size = setup_distributed()
    is_main = is_main_process(rank)

    if is_main:
        logger.info("=" * 60)
        logger.info("Two-Phase VLM Training")
        logger.info(f"  Phase 1: STAIR-Captions ({config.stair_epochs} epochs)")
        logger.info(f"  Phase 2: OCR ({config.ocr_epochs} epochs)")
        logger.info(f"  LLM: {config.llm_path}")
        logger.info(f"  Vision: {config.vision_tower}")
        logger.info("=" * 60)

    device = torch.device(f'cuda:{local_rank}' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(config.seed + rank)

    if config.require_paddle_ocr and config.ocr_mode in ("paddle", "both"):
        ok, reason = check_paddle_ocr_available()
        if not ok:
            logger.error(f"Paddle OCR requested but unavailable: {reason}")
            cleanup_distributed()
            return

    if is_main:
        os.makedirs(config.output_dir, exist_ok=True)

    if world_size > 1:
        dist.barrier()

    # Load image processor early to resolve target image size
    base_processor = AutoImageProcessor.from_pretrained(
        config.vision_tower,
        trust_remote_code=True,
    )
    vision_image_size = resolve_vision_image_size(base_processor, fallback=384)
    if is_main:
        logger.info(f"Vision image size resolved to {vision_image_size} for {config.vision_tower}")

    # SigLIP verification
    if is_main and config.verify_siglip:
        try:
            from utils.siglip_verifier import verify_siglip_model
            logger.info("Running SigLIP verification...")
            if not verify_siglip_model(
                config.vision_tower,
                device,
                test_image_size=(vision_image_size, vision_image_size),
            ):
                logger.error("SigLIP verification failed!")
                cleanup_distributed()
                return
            logger.info("SigLIP verification passed!")
        except ImportError as e:
            logger.warning(f"Could not import siglip_verifier: {e}. Skipping verification.")

    if world_size > 1:
        dist.barrier()

    run_name = config.run_name or f"two_phase_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    train_logger = TwoPhaseTrainingLogger(log_dir=config.output_dir, run_name=run_name) if is_main else None

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(config.llm_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    special_tokens = {'additional_special_tokens': [IMAGE_TOKEN, IMAGE_END_TOKEN]}
    num_added = tokenizer.add_special_tokens(special_tokens)
    if is_main:
        logger.info(f"Added {num_added} special tokens")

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

    # Load image processor
    image_processor = AnyResImageProcessor(
        processor=base_processor,
        patch_size=vision_image_size,
        use_anyres_9=True,
    )

    # Check required modules
    if JapaneseVLM is None:
        logger.error("JapaneseVLM not available")
        cleanup_distributed()
        return

    # Load model
    freeze_llm = not config.use_lora
    logger.info(f"Loading JapaneseVLM (freeze_llm={freeze_llm}, use_lora={config.use_lora})")

    model = JapaneseVLM(
        llm_name_or_path=config.llm_path,
        vision_tower_name=config.vision_tower,
        tokenizer=tokenizer,
        freeze_vision_tower=True,
        freeze_llm=freeze_llm,
        use_anyres=True,
        use_lora=config.use_lora,
        lora_r=config.lora_r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
    )

    # Match projector dtype to LLM
    if hasattr(model.llm, 'base_model'):
        llm_dtype = next(model.llm.base_model.parameters()).dtype
    else:
        llm_dtype = model.llm.dtype
    model.vision_projector = model.vision_projector.to(llm_dtype)

    if config.gradient_checkpointing and hasattr(model.llm, 'gradient_checkpointing_enable'):
        model.llm.gradient_checkpointing_enable()
        logger.info("Gradient checkpointing enabled")

    model = model.to(device)

    if world_size > 1:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True)

    # ==========================================================================
    # PHASE 1: STAIR-Captions Training
    # ==========================================================================

    if is_main:
        logger.info("")
        logger.info("=" * 60)
        logger.info("PHASE 1: STAIR-Captions Training")
        logger.info("=" * 60)

    # Load STAIR-Captions dataset with evaluation subsets
    stair_dataset, eval_subsets = load_stair_dataset_with_subsets(
        tokenizer=tokenizer,
        image_processor=image_processor,
        config=config,
        num_subsets=5,
        samples_per_subset=100,
    )

    if stair_dataset is None or len(stair_dataset) == 0:
        logger.error("Failed to load STAIR-Captions dataset")
        cleanup_distributed()
        return

    # Split into train/val
    random.seed(config.seed)
    all_indices = list(range(len(stair_dataset)))
    random.shuffle(all_indices)
    val_size = int(len(all_indices) * config.val_split_ratio)

    train_dataset = Subset(stair_dataset, all_indices[val_size:])
    val_dataset = Subset(stair_dataset, all_indices[:val_size])

    if is_main:
        logger.info(f"STAIR-Captions - Train: {len(train_dataset)}, Val: {len(val_dataset)}")

    collator = VLMDataCollator(tokenizer)

    train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True) if world_size > 1 else None
    val_sampler = DistributedSampler(val_dataset, num_replicas=world_size, rank=rank, shuffle=False) if world_size > 1 else None

    train_loader = DataLoader(
        train_dataset, batch_size=config.batch_size, shuffle=(train_sampler is None),
        sampler=train_sampler, num_workers=config.num_workers, pin_memory=True, drop_last=True,
        collate_fn=collator,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=config.batch_size, shuffle=False,
        sampler=val_sampler, num_workers=config.num_workers, pin_memory=True,
        collate_fn=collator,
    )

    # Optimizer and scheduler for STAIR phase
    # Use differential learning rates: projector gets higher LR, LLM gets lower LR
    actual_model = model.module if hasattr(model, 'module') else model

    # Separate parameters into projector and LLM groups
    projector_params = list(actual_model.vision_projector.parameters())
    llm_params = [p for p in actual_model.llm.parameters() if p.requires_grad]

    # Build parameter groups with different learning rates
    param_groups = [
        {
            'params': projector_params,
            'lr': config.learning_rate,
            'name': 'projector'
        },
    ]

    if llm_params:
        # LLM has trainable params (LoRA enabled)
        param_groups.append({
            'params': llm_params,
            'lr': config.llm_learning_rate,
            'name': 'llm'
        })

    if is_main:
        projector_trainable = sum(p.numel() for p in projector_params if p.requires_grad)
        llm_trainable = sum(p.numel() for p in llm_params)
        logger.info(f"Trainable parameters:")
        logger.info(f"  Projector: {projector_trainable:,} (lr={config.learning_rate})")
        logger.info(f"  LLM: {llm_trainable:,} (lr={config.llm_learning_rate})")
        logger.info(f"  Total: {projector_trainable + llm_trainable:,}")

    optimizer = torch.optim.AdamW(param_groups, weight_decay=config.weight_decay)

    total_stair_steps = (len(train_loader) * config.stair_epochs) // config.gradient_accumulation_steps
    warmup_steps = int(total_stair_steps * config.warmup_ratio)

    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_stair_steps)
    scaler = torch.cuda.amp.GradScaler(enabled=(config.mixed_precision == 'fp16'))

    if is_main:
        logger.info(f"STAIR training steps: {total_stair_steps}, Warmup: {warmup_steps}")

    # STAIR-Captions training loop
    global_step = 0
    best_val_loss = float('inf')
    epochs_without_improvement = 0
    early_stopped = False

    for epoch in range(config.stair_epochs):
        if train_sampler:
            train_sampler.set_epoch(epoch)

        avg_loss, global_step = train_epoch(
            model, train_loader, optimizer, scheduler, scaler,
            config, epoch, "stair", global_step, device, tokenizer, is_main, train_logger,
        )

        if is_main:
            logger.info(f"STAIR Epoch {epoch + 1}/{config.stair_epochs} - Loss: {avg_loss:.4f}")

        val_loss = evaluate(model, val_loader, config, device)

        if is_main:
            logger.info(f"STAIR Epoch {epoch + 1} - Val Loss: {val_loss:.4f}")

            if train_logger:
                train_logger.log_eval(global_step, epoch + 1, "stair", val_loss)
                train_logger.log_epoch(epoch + 1, "stair", avg_loss, val_loss)

            # Evaluate on STAIR subsets after each epoch
            if world_size > 1 and config.eval_on_stair_subsets:
                logger.warning("DDP detected: disabling eval_on_stair_subsets to avoid NCCL timeouts")

            if config.eval_on_stair_subsets and config.eval_per_epoch and world_size == 1:
                logger.info(f"Evaluating on {len(eval_subsets)} STAIR subsets...")
                for subset_info in eval_subsets:
                    subset_name = subset_info['name']
                    subset_samples = subset_info['samples']

                    evaluations = evaluate_on_samples(
                        model, subset_samples, tokenizer, image_processor, device,
                        max_new_tokens=256,
                    )

                    train_logger.save_epoch_evaluation_csv(
                        epoch=epoch + 1,
                        phase="stair",
                        evaluations=evaluations,
                        subset_name=subset_name,
                    )

            # Check for improvement and early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                epochs_without_improvement = 0
                save_checkpoint(model, tokenizer, optimizer, scheduler, config, config.output_dir, 'best_stair', global_step, epoch, "stair")
                logger.info(f"New best val_loss: {best_val_loss:.4f}")
            else:
                epochs_without_improvement += 1
                # Check if val_loss increased significantly (potential divergence)
                if best_val_loss > 0 and val_loss > best_val_loss * (1 + config.early_stopping_threshold):
                    logger.warning(f"Val loss increased significantly: {val_loss:.4f} > {best_val_loss:.4f} * {1 + config.early_stopping_threshold:.2f}")
                    logger.warning(f"This may indicate training instability (e.g., learning rate too high)")

                if epochs_without_improvement >= config.early_stopping_patience:
                    logger.warning(f"Early stopping triggered after {epochs_without_improvement} epochs without improvement")
                    logger.warning(f"Best val_loss was {best_val_loss:.4f} at earlier epoch")
                    early_stopped = True

            save_checkpoint(model, tokenizer, optimizer, scheduler, config, config.output_dir, f'stair_epoch{epoch+1}', global_step, epoch, "stair")

        if world_size > 1:
            dist.barrier()
            # Broadcast early_stopped flag to all ranks
            early_stopped_tensor = torch.tensor([early_stopped], dtype=torch.int, device=device)
            dist.broadcast(early_stopped_tensor, src=0)
            early_stopped = bool(early_stopped_tensor.item())

        if early_stopped:
            if is_main:
                logger.info("Stopping STAIR training early due to val_loss divergence")
            break

    # ==========================================================================
    # PHASE 2: OCR Training
    # ==========================================================================

    if is_main:
        logger.info("")
        logger.info("=" * 60)
        logger.info("PHASE 2: OCR Training")
        logger.info("=" * 60)

    if config.ocr_epochs <= 0:
        if is_main:
            logger.warning("OCR epochs <= 0; skipping OCR phase.")
        ocr_dataset = None
    else:
        has_precomputed = bool(config.ocr_data_dir) and check_existing_ocr_dataset(config.ocr_data_dir)
        effective_ocr_mode = config.ocr_mode

        if config.ocr_mode in ("precomputed", "both") and not has_precomputed:
            logger.warning("OCR markdown not found; falling back to PaddleOCR-only mode.")
            effective_ocr_mode = "paddle"

        wants_paddle = effective_ocr_mode in ("paddle", "both")
        if wants_paddle:
            ok, reason = check_paddle_ocr_available()
            if not ok:
                logger.error(f"Paddle OCR requested but unavailable: {reason}")
                cleanup_distributed()
                return

        if build_ocr_dataset is None:
            logger.error("OCR dataset builder not available (import failed).")
            cleanup_distributed()
            return

        logger.info("Building OCR dataset...")
        try:
            ocr_dataset = build_ocr_dataset(
                ocr_mode=effective_ocr_mode,
                pdf_dir=config.pdf_dir,
                tokenizer=tokenizer,
                image_processor=image_processor,
                max_seq_length=config.max_seq_length,
                dpi=config.dpi,
                ocr_data_dir=config.ocr_data_dir,
                paddle_lang=config.paddle_lang,
                paddle_use_gpu=config.paddle_use_gpu,
                paddle_cache_dir=config.paddle_cache_dir,
                hf_cache_dir=config.hf_cache_dir,
            )
        except Exception as e:
            logger.error(f"Failed to build OCR dataset: {e}")
            if config.skip_ocr_if_empty:
                ocr_dataset = None
            else:
                cleanup_distributed()
                return

    if ocr_dataset is not None and len(ocr_dataset) > 0:
        # Split OCR dataset
        ocr_indices = list(range(len(ocr_dataset)))
        random.shuffle(ocr_indices)
        ocr_val_size = int(len(ocr_indices) * config.val_split_ratio)

        ocr_train_dataset = Subset(ocr_dataset, ocr_indices[ocr_val_size:])
        ocr_val_dataset = Subset(ocr_dataset, ocr_indices[:ocr_val_size])

        if is_main:
            logger.info(f"OCR - Train: {len(ocr_train_dataset)}, Val: {len(ocr_val_dataset)}")

        ocr_train_sampler = DistributedSampler(ocr_train_dataset, num_replicas=world_size, rank=rank, shuffle=True) if world_size > 1 else None
        ocr_val_sampler = DistributedSampler(ocr_val_dataset, num_replicas=world_size, rank=rank, shuffle=False) if world_size > 1 else None

        ocr_train_loader = DataLoader(
            ocr_train_dataset, batch_size=config.batch_size, shuffle=(ocr_train_sampler is None),
            sampler=ocr_train_sampler, num_workers=config.num_workers, pin_memory=True, drop_last=True,
        )
        ocr_val_loader = DataLoader(
            ocr_val_dataset, batch_size=config.batch_size, shuffle=False,
            sampler=ocr_val_sampler, num_workers=config.num_workers, pin_memory=True,
        )

        # Reset optimizer and scheduler for OCR phase
        # Use lower learning rate for OCR phase (fine-tuning after STAIR pretraining)
        ocr_projector_lr = config.learning_rate * 0.1  # 10% of original LR
        ocr_llm_lr = config.llm_learning_rate * 0.1    # Also reduce LLM LR

        ocr_param_groups = [
            {'params': projector_params, 'lr': ocr_projector_lr, 'name': 'projector'},
        ]
        if llm_params:
            ocr_param_groups.append({'params': llm_params, 'lr': ocr_llm_lr, 'name': 'llm'})

        if is_main:
            logger.info(f"OCR phase learning rates: projector={ocr_projector_lr}, llm={ocr_llm_lr}")

        optimizer = torch.optim.AdamW(ocr_param_groups, weight_decay=config.weight_decay)

        total_ocr_steps = (len(ocr_train_loader) * config.ocr_epochs) // config.gradient_accumulation_steps
        ocr_warmup_steps = int(total_ocr_steps * config.warmup_ratio)

        scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=ocr_warmup_steps, num_training_steps=total_ocr_steps)

        if is_main:
            logger.info(f"OCR training steps: {total_ocr_steps}, Warmup: {ocr_warmup_steps}")

        # OCR training loop
        for epoch in range(config.ocr_epochs):
            if ocr_train_sampler:
                ocr_train_sampler.set_epoch(epoch + config.stair_epochs)

            avg_loss, global_step = train_epoch(
                model, ocr_train_loader, optimizer, scheduler, scaler,
                config, epoch, "ocr", global_step, device, tokenizer, is_main, train_logger,
            )

            if is_main:
                logger.info(f"OCR Epoch {epoch + 1}/{config.ocr_epochs} - Loss: {avg_loss:.4f}")

            val_loss = evaluate(model, ocr_val_loader, config, device)

            if is_main:
                logger.info(f"OCR Epoch {epoch + 1} - Val Loss: {val_loss:.4f}")

                if train_logger:
                    train_logger.log_eval(global_step, config.stair_epochs + epoch + 1, "ocr", val_loss)
                    train_logger.log_epoch(config.stair_epochs + epoch + 1, "ocr", avg_loss, val_loss)

                # Also evaluate on STAIR subsets after OCR epochs
                if world_size > 1 and config.eval_on_stair_subsets:
                    logger.warning("DDP detected: disabling eval_on_stair_subsets to avoid NCCL timeouts")

                if config.eval_on_stair_subsets and config.eval_per_epoch and world_size == 1:
                    logger.info(f"Evaluating on STAIR subsets after OCR epoch {epoch + 1}...")
                    for subset_info in eval_subsets:
                        subset_name = subset_info['name']
                        subset_samples = subset_info['samples']

                        evaluations = evaluate_on_samples(
                            model, subset_samples, tokenizer, image_processor, device,
                            max_new_tokens=256,
                        )

                        train_logger.save_epoch_evaluation_csv(
                            epoch=config.stair_epochs + epoch + 1,
                            phase="ocr",
                            evaluations=evaluations,
                            subset_name=subset_name,
                        )

                save_checkpoint(model, tokenizer, optimizer, scheduler, config, config.output_dir, f'ocr_epoch{epoch+1}', global_step, epoch, "ocr")

            if world_size > 1:
                dist.barrier()
    else:
        if is_main:
            logger.warning("Skipping OCR phase - no dataset available")
        if not config.skip_ocr_if_empty and config.ocr_epochs > 0:
            logger.error("OCR phase requested but dataset is empty.")
            cleanup_distributed()
            return

    # Save final model
    if is_main:
        save_checkpoint(model, tokenizer, optimizer, scheduler, config, config.output_dir, 'final', global_step, config.stair_epochs + config.ocr_epochs, "final")

        if train_logger:
            train_logger.finalize()

        logger.info(f"Training complete. Model saved to {config.output_dir}")

    cleanup_distributed()


# ============================================================================
# Main Entry Point
# ============================================================================

def parse_args() -> TwoPhaseConfig:
    parser = argparse.ArgumentParser(description="Two-Phase VLM Training (STAIR + OCR)")

    parser.add_argument('--llm_path', type=str, default='llm-jp/llm-jp-4-8b')
    parser.add_argument('--vision_tower', type=str, default='google/siglip2-giant-opt-patch16-384')
    parser.add_argument('--ocr_data_dir', type=str, default='./data/prepared_data/ocr')
    parser.add_argument('--pdf_dir', type=str, default='./data/pdf_downloads/other_pdfs')
    parser.add_argument('--image_dir', type=str, default=None, help='Path to COCO images for STAIR-Captions')
    parser.add_argument('--output_dir', type=str, default='./outputs/phase1/stage1-1')

    parser.add_argument('--batch_size', type=int, default=2)
    parser.add_argument('--gradient_accumulation_steps', type=int, default=128)
    parser.add_argument('--gradient_checkpointing', action='store_true', default=True)

    parser.add_argument('--stair_epochs', type=int, default=10, help='Number of epochs for STAIR-Captions')
    parser.add_argument('--ocr_epochs', type=int, default=1, help='Number of epochs for OCR')
    parser.add_argument('--learning_rate', type=float, default=1e-3,
                        help='Learning rate for projector (default: 1e-3)')
    parser.add_argument('--llm_learning_rate', type=float, default=1e-5,
                        help='Learning rate for LLM (only used if LoRA is enabled)')
    parser.add_argument('--warmup_ratio', type=float, default=0.1,
                        help='Warmup ratio (increased from 0.03 for stability)')
    parser.add_argument('--early_stopping_patience', type=int, default=3,
                        help='Stop after N epochs without val_loss improvement')
    parser.add_argument('--early_stopping_threshold', type=float, default=0.1,
                        help='Warn if val_loss increases by this ratio (e.g., 0.1 = 10%)')

    parser.add_argument('--max_seq_length', type=int, default=2048)
    parser.add_argument('--mixed_precision', type=str, default='bf16')

    parser.add_argument('--use_lora', action='store_true', default=False)
    parser.add_argument('--no_lora', dest='use_lora', action='store_false')
    parser.add_argument('--lora_r', type=int, default=64)
    parser.add_argument('--lora_alpha', type=int, default=128)

    parser.add_argument('--run_name', type=str, default=None)
    parser.add_argument('--save_steps', type=int, default=500)
    parser.add_argument('--eval_steps', type=int, default=250)
    parser.add_argument('--test_eval_steps', type=int, default=100)
    parser.add_argument('--logging_steps', type=int, default=10)
    parser.add_argument('--num_test_samples', type=int, default=10)
    parser.add_argument('--test_eval_at_start', action='store_true', default=True)
    parser.add_argument('--no_test_eval_at_start', dest='test_eval_at_start', action='store_false')
    parser.add_argument('--eval_per_epoch', action='store_true', default=True)
    parser.add_argument('--eval_on_stair_subsets', action='store_true', default=True,
                        help='Evaluate on 4-5 STAIR subsets after each epoch')

    parser.add_argument('--val_split_ratio', type=float, default=0.1)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--dpi', type=int, default=150)

    parser.add_argument('--ocr_mode', type=str, default='huggingface',
                        choices=['precomputed', 'paddle', 'huggingface', 'both'],
                        help='OCR mode: huggingface (HF dataset), precomputed (local markdown), paddle (PaddleOCR), or both')
    parser.add_argument('--paddle_lang', type=str, default='japan')
    parser.add_argument('--paddle_use_gpu', action='store_true', default=False,
                        help='Use GPU for PaddleOCR (default: False to avoid CUDA conflict)')
    parser.add_argument('--no_paddle_gpu', dest='paddle_use_gpu', action='store_false')
    parser.add_argument('--paddle_cache_dir', type=str, default=None)
    parser.add_argument('--hf_cache_dir', type=str, default=None,
                        help='Cache directory for HuggingFace dataset downloads')
    parser.add_argument('--verify_siglip', action='store_true', default=True)
    parser.add_argument('--no_verify_siglip', dest='verify_siglip', action='store_false')
    parser.add_argument('--require_paddle_ocr', action='store_true', default=False)
    parser.add_argument('--skip_ocr_if_empty', action='store_true', default=False)

    args = parser.parse_args()
    return TwoPhaseConfig(**vars(args))


def main():
    config = parse_args()

    logger.info("=" * 60)
    logger.info("Two-Phase VLM Training")
    logger.info(f"  Phase 1: STAIR-Captions ({config.stair_epochs} epochs)")
    logger.info(f"  Phase 2: OCR ({config.ocr_epochs} epochs)")
    logger.info(f"  LLM: {config.llm_path}")
    logger.info(f"  Vision: {config.vision_tower}")
    logger.info(f"  Output: {config.output_dir}")
    logger.info("=" * 60)

    train(config)
    logger.info("Done!")


if __name__ == '__main__':
    main()
