#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
train_stage1_2_qa.py - Phase 1 Stage 1-2: Vision-Language Training with QA

This script implements Stage 1-2 of Phase 1 training:
- Base content: Instruction tuning tasks
- Additional: QA task using prepared QA data (De-Dr format)

Builds upon Stage 1-1 checkpoint.

Architecture:
    LLaVA-OneVision + (SigLIP-v2 + MLP)

Training Strategy:
    - Uses Stage 1-1 checkpoint as base
    - Fine-tunes with QA data (both extractive De and reasoning Dr)
    - 10% validation split
    - Checkpoint saving at logical milestones
    - Evaluation outputs: "Question, LLM's response, correct answer label"

ABCI Usage:
    # Single node, 8 GPUs
    qsub -g YOUR_GROUP scripts/abci_jobs/job_stage1_2.sh

    # Interactive
    torchrun --nproc_per_node=8 3_vlm_pretraining/train_stage1_2.py \\
        --llm_path ./outputs/phase1/stage1-1/checkpoint-best \\
        --vision_tower google/siglip2-giant-opt-patch16-384 \\
        --qa_data_dir ./data/prepared_data/qa \\
        --pdf_dir ./data/pdf_downloads/other_pdfs

Output:
    ./outputs/phase1/stage1-2/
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
from torch.utils.data import Dataset, DataLoader, Subset, ConcatDataset
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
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

# Import QADataset
try:
    from data.ocr_qa_datasets import QADataset
except Exception as e:
    logger.warning(f"Failed to import QADataset: {e}")
    QADataset = None

# Import HuggingFace dataset classes
try:
    from data.datasets import HuggingFaceQADataset, build_instruction_dataset, InstructionDataset
except Exception as e:
    logger.warning(f"Failed to import HuggingFace datasets: {e}")
    HuggingFaceQADataset = None
    build_instruction_dataset = None
    InstructionDataset = None

# Import JapaneseVLM for proper VLM loading (vision encoder + projector + LLM)
try:
    from models.vlm import JapaneseVLM
except Exception as e:
    logger.warning(f"Failed to import JapaneseVLM: {e}")
    JapaneseVLM = None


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
    """Comprehensive training logger."""

    def __init__(self, log_dir: str, run_name: str):
        self.log_dir = Path(log_dir)
        self.run_name = run_name

        self.metrics_dir = self.log_dir / "metrics"
        self.plots_dir = self.log_dir / "plots"
        self.eval_dir = self.log_dir / "eval_outputs"

        for d in [self.metrics_dir, self.plots_dir, self.eval_dir]:
            d.mkdir(parents=True, exist_ok=True)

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
        with open(self.test_csv, 'a', newline='', encoding='utf-8') as f:
            q = question.replace('\n', ' ').replace('\r', '')
            r = response.replace('\n', ' ').replace('\r', '')
            a = answer.replace('\n', ' ').replace('\r', '')
            csv.writer(f).writerow([step, q, r, a])

    def save_test_evaluation_json(self, step: int, evaluations: List[Dict]):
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
    """Training configuration for Stage 1-2."""

    # Model paths
    # llm_path: Stage 1-1 checkpoint directory (for tokenizer and projector)
    llm_path: str = field(default="./outputs/phase1/stage1-1/checkpoint-best")
    # base_llm_path: Base LLM to load (fresh, without adapters)
    # Override via --base_llm_path CLI flag (e.g. a local path on ABCI)
    base_llm_path: str = field(default="llm-jp/llm-jp-4-8b")
    vision_tower: str = field(default="google/siglip2-so400m-patch14-384")

    # AnyRes configuration (ON for Stage 1.5/2: full resolution multi-crop)
    use_anyres: bool = field(default=True)
    # Vision encoder layer selection (-2 = second-to-last, per LLaVA-OneVision)
    select_layer: int = field(default=-2)
    # Vision encoder learning rate (low LR for fine-tuning pretrained VE)
    vision_lr: float = field(default=2e-6)

    # Data paths
    qa_data_dir: str = field(default="./data/prepared_data/qa")
    pdf_dir: str = field(default="./data/pdf_downloads/other_pdfs")

    # Additional QA data paths (optional)
    additional_qa_data_dir: Optional[str] = field(default=None)
    additional_pdf_dir: Optional[str] = field(default=None)

    # Output
    output_dir: str = field(default="./outputs/phase1/stage1-2")

    # Training hyperparameters
    batch_size: int = field(default=2)
    # Effective batch = batch_size * grad_accum * world_size. Target: 256 (1 GPU: 2*128=256)
    gradient_accumulation_steps: int = field(default=128)
    gradient_checkpointing: bool = field(default=True)
    epochs: int = field(default=1)  # 1 epoch for fine-tuning
    learning_rate: float = field(default=2e-5)  # LLaVA-OneVision standard for instruction tuning
    warmup_ratio: float = field(default=0.03)
    weight_decay: float = field(default=0.0)
    max_grad_norm: float = field(default=1.0)

    # Model settings
    max_seq_length: int = field(default=2048)
    mixed_precision: str = field(default="bf16")

    # LoRA (enabled by default for Stage 1-2: LLM needs adaptation for instruction tuning)
    use_lora: bool = field(default=True)
    lora_r: int = field(default=64)
    lora_alpha: int = field(default=128)
    lora_dropout: float = field(default=0.05)

    # Logging and checkpointing
    run_name: Optional[str] = field(default=None)
    save_steps: int = field(default=500)
    eval_steps: int = field(default=250)
    test_eval_steps: int = field(default=500)
    logging_steps: int = field(default=10)
    num_test_samples: int = field(default=10)

    # Data splits
    val_split_ratio: float = field(default=0.1)
    seed: int = field(default=42)
    num_workers: int = field(default=4)
    dpi: int = field(default=150)

    # QA-specific
    include_dr: bool = field(default=True)  # Include reasoning QA pairs

    # Evaluation control (to avoid hangs in distributed training)
    skip_eval_during_training: bool = field(default=True)  # Skip eval during training, run only at end

    # HuggingFace auto-download
    use_huggingface: bool = field(default=True)
    image_dir: Optional[str] = field(default=None)
    hf_cache_dir: Optional[str] = field(default=None)
    hf_max_samples: Optional[int] = field(default=None)


# ============================================================================
# Training Functions
# ============================================================================

def evaluate_test_samples(
    model,
    test_samples: List[Dict],
    tokenizer,
    device: torch.device,
    max_new_tokens: int = 256,
) -> List[Dict]:
    """Evaluate model on test samples.

    Uses generate_from_ids() to avoid double-templating: input_ids are already
    formatted with the conversation template, so we pass them directly without
    re-applying the template.
    """
    model.eval()
    actual_model = model.module if hasattr(model, 'module') else model
    evaluations = []

    with torch.no_grad():
        for sample_idx, sample in enumerate(test_samples):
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
                if JapaneseVLM is not None and isinstance(actual_model, JapaneseVLM) and pixel_values is not None:
                    response = actual_model.generate_from_ids(
                        input_ids=prompt_ids,
                        attention_mask=prompt_mask,
                        pixel_values=pixel_values,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                    )
                else:
                    outputs = actual_model.generate(
                        input_ids=prompt_ids,
                        attention_mask=prompt_mask,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                        pad_token_id=tokenizer.pad_token_id,
                    )
                    gen_ids = outputs[0][prompt_ids.shape[1]:]
                    response = tokenizer.decode(gen_ids, skip_special_tokens=True)
            except Exception as e:
                response = f"[Generation Error: {e}]"

            evaluations.append({
                'question': prompt_text,
                'model_response': response,
                'correct_answer': ground_truth,
            })

    return evaluations


def collate_fn_variable_crops(batch):
    """
    Custom collate function for variable-crop AnyRes batches.

    Pads pixel_values to [B, max_crops, C, H, W] and collects per-image metadata
    needed for LLaVA-OneVision spatial feature packing.
    """
    input_ids = torch.stack([b['input_ids'] for b in batch])
    attention_mask = torch.stack([b['attention_mask'] for b in batch])
    labels = torch.stack([b['labels'] for b in batch])

    # Check if image metadata is available (LLaVA-OneVision path)
    has_metadata = 'image_size' in batch[0] and 'num_crops' in batch[0]

    if has_metadata:
        image_sizes = [tuple(b['image_size'].tolist()) for b in batch]
        num_image_patches = [b['num_crops'] for b in batch]
        max_crops = max(num_image_patches)

        # Pad pixel_values to [B, max_crops, C, H, W]
        padded_pixels = []
        for b in batch:
            pv = b['pixel_values']
            if pv.dim() == 3:
                pv = pv.unsqueeze(0)  # [1, C, H, W] for single-crop
            n, C, H, W = pv.shape
            if n < max_crops:
                pad = torch.zeros(max_crops - n, C, H, W, dtype=pv.dtype)
                pv = torch.cat([pv, pad], dim=0)
            padded_pixels.append(pv)

        pixel_values = torch.stack(padded_pixels)  # [B, max_crops, C, H, W]

        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'labels': labels,
            'pixel_values': pixel_values,
            'image_sizes': image_sizes,
            'num_image_patches': num_image_patches,
        }
    else:
        # Legacy path: uniform crops, standard stack
        pixel_values = torch.stack([b['pixel_values'] for b in batch])
        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'labels': labels,
            'pixel_values': pixel_values,
        }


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
    tokenizer=None,
    skip_eval: bool = False,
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

        pixel_values = batch.get('pixel_values')
        if pixel_values is not None:
            pixel_values = pixel_values.to(device)
        image_sizes = batch.get('image_sizes')
        num_image_patches = batch.get('num_image_patches')

        with torch.amp.autocast(
            device_type='cuda',
            enabled=(config.mixed_precision != 'fp32'),
            dtype=torch.bfloat16 if config.mixed_precision == 'bf16' else torch.float16,
        ):
            try:
                if pixel_values is not None:
                    outputs = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        labels=labels,
                        pixel_values=pixel_values,
                        image_sizes=image_sizes,
                        num_image_patches=num_image_patches,
                        max_seq_length=config.max_seq_length,
                    )
                else:
                    outputs = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        labels=labels,
                    )
            except TypeError:
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )

            # Handle both dict returns (JapaneseVLM) and object returns (HuggingFace models)
            loss = (outputs['loss'] if isinstance(outputs, dict) else outputs.loss) / config.gradient_accumulation_steps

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

            # Skip test evaluation during training to avoid distributed hangs
            if not skip_eval and global_step % config.test_eval_steps == 0 and test_samples and tokenizer and train_logger:
                logger.info(f"Running test evaluation at step {global_step}...")
                evaluations = evaluate_test_samples(model, test_samples, tokenizer, device)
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
            image_sizes = batch.get('image_sizes')
            num_image_patches = batch.get('num_image_patches')

            with torch.amp.autocast(
                device_type='cuda',
                enabled=(config.mixed_precision != 'fp32'),
                dtype=torch.bfloat16 if config.mixed_precision == 'bf16' else torch.float16,
            ):
                try:
                    if pixel_values is not None:
                        outputs = model(
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                            labels=labels,
                            pixel_values=pixel_values,
                            image_sizes=image_sizes,
                            num_image_patches=num_image_patches,
                            max_seq_length=config.max_seq_length,
                        )
                    else:
                        outputs = model(
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                            labels=labels,
                        )
                except TypeError:
                    outputs = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        labels=labels,
                    )

            # Handle both dict returns (JapaneseVLM) and object returns (HuggingFace models)
            loss = outputs['loss'] if isinstance(outputs, dict) else outputs.loss
            total_loss += loss.item()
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
# Main Training Function
# ============================================================================

def train(config: TrainingConfig):
    """Main training function."""
    rank, local_rank, world_size = setup_distributed()
    is_main = is_main_process(rank)

    if is_main:
        logger.info("=" * 60)
        logger.info("Phase 1 Stage 1-2: Vision-Language Training with QA")
        logger.info(f"Distributed: {world_size} GPUs")
        logger.info(f"Base LLM: {config.base_llm_path}")
        logger.info(f"Stage 1-1 Checkpoint: {config.llm_path}")
        logger.info(f"Vision: {config.vision_tower}")
        logger.info(f"QA Data: {config.qa_data_dir}")
        logger.info("=" * 60)

    device = torch.device(f'cuda:{local_rank}' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(config.seed + rank)

    if is_main:
        os.makedirs(config.output_dir, exist_ok=True)

    if world_size > 1:
        dist.barrier()

    run_name = config.run_name or f"stage1_2_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    train_logger = TrainingLogger(log_dir=config.output_dir, run_name=run_name) if is_main else None

    # Load tokenizer from Stage 1-1 checkpoint
    tokenizer = AutoTokenizer.from_pretrained(config.llm_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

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
    base_image_processor = AutoImageProcessor.from_pretrained(
        config.vision_tower,
        trust_remote_code=True,
    )
    if config.use_anyres:
        try:
            from data.preprocessing import AnyResImageProcessor as AnyResIP
            from utils.constants import DEFAULT_GRID_PINPOINTS
            size = getattr(base_image_processor, "size", {})
            if isinstance(size, dict):
                vision_image_size = size.get("height", size.get("shortest_edge", 384))
            elif isinstance(size, int):
                vision_image_size = size
            else:
                vision_image_size = 384
            image_processor = AnyResIP(
                processor=base_image_processor,
                patch_size=vision_image_size,
                use_anyres_9=False,
                grid_pinpoints=DEFAULT_GRID_PINPOINTS,
            )
            if is_main:
                logger.info(f"Using LLaVA-OneVision dynamic AnyRes (patch_size={vision_image_size})")
        except Exception as e:
            image_processor = base_image_processor
            if is_main:
                logger.warning(f"AnyResImageProcessor not available ({e}), using base processor")
    else:
        image_processor = base_image_processor
        if is_main:
            logger.info("AnyRes OFF: using base image processor")

    # Check if JapaneseVLM is available
    if JapaneseVLM is None:
        logger.error("JapaneseVLM not available. Cannot train Stage 1-2 without vision components.")
        cleanup_distributed()
        return

    # Load VLM model (vision encoder + projector + LLM)
    # Stage 1-2 builds on Stage 1-1 checkpoint:
    # - If llm_path points to a Stage 1-1 checkpoint directory, load projector from there
    # - Otherwise, initialize fresh projector (not recommended)
    stage1_checkpoint_dir = Path(config.llm_path)
    projector_path = None

    # Check for Stage 1-1 projector checkpoint
    possible_projector_paths = [
        stage1_checkpoint_dir / "mm_projector.bin",
        stage1_checkpoint_dir / "projector.bin",
        stage1_checkpoint_dir / "vision_projector.bin",
    ]
    for p in possible_projector_paths:
        if p.exists():
            projector_path = str(p)
            break

    if projector_path:
        logger.info(f"Found Stage 1-1 projector checkpoint: {projector_path}")
    else:
        logger.warning(
            f"No Stage 1-1 projector checkpoint found in {config.llm_path}. "
            "Initializing fresh projector. This is NOT recommended for Stage 1-2."
        )

    # Determine freeze settings for Stage 1-2
    # Stage 1-2 typically fine-tunes both projector and LLM (with LoRA)
    freeze_llm = not config.use_lora

    logger.info(f"Loading JapaneseVLM with:")
    logger.info(f"  Base LLM: {config.base_llm_path}")
    logger.info(f"  Vision Tower: {config.vision_tower}")
    logger.info(f"  Projector: {projector_path or 'Fresh initialization'}")
    logger.info(f"  Freeze LLM: {freeze_llm} (LoRA: {config.use_lora})")
    if config.use_lora:
        logger.info(f"  LoRA Config: r={config.lora_r}, alpha={config.lora_alpha}, dropout={config.lora_dropout}")

    # Stage 1.5/2: Unfreeze vision encoder for fine-tuning with low LR
    freeze_vision = config.vision_lr <= 0

    model = JapaneseVLM(
        llm_name_or_path=config.base_llm_path,  # Use base LLM, not checkpoint
        vision_tower_name=config.vision_tower,
        tokenizer=tokenizer,  # Pass tokenizer for embedding resize
        freeze_vision_tower=freeze_vision,
        freeze_llm=freeze_llm,
        use_anyres=config.use_anyres,
        use_lora=config.use_lora,
        lora_r=config.lora_r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        pretrained_projector_path=projector_path,
        select_layer=config.select_layer,
    )

    # Ensure projector dtype matches LLM
    # Use get_input_embeddings() which works for both regular and PEFT models
    llm_dtype = model.llm.get_input_embeddings().weight.dtype
    model.vision_projector = model.vision_projector.to(llm_dtype)
    if is_main:
        logger.info(f"Cast vision_projector to {llm_dtype} to match LLM dtype")

    if config.gradient_checkpointing:
        # Enable gradient checkpointing for LLM
        if hasattr(model.llm, 'gradient_checkpointing_enable'):
            model.llm.gradient_checkpointing_enable()
        elif hasattr(model.llm, 'base_model') and hasattr(model.llm.base_model, 'gradient_checkpointing_enable'):
            model.llm.base_model.gradient_checkpointing_enable()

        # Enable gradient checkpointing for vision encoder (critical for memory)
        ve = model.vision_tower.vision_tower  # underlying HF model
        if hasattr(ve, 'gradient_checkpointing_enable'):
            ve.gradient_checkpointing_enable()
            if is_main:
                logger.info("Gradient checkpointing enabled for vision encoder")
        elif hasattr(ve, 'vision_model') and hasattr(ve.vision_model, 'encoder'):
            # For SigLIP2: enable on the vision encoder's transformer
            ve.vision_model.encoder.gradient_checkpointing = True
            if is_main:
                logger.info("Gradient checkpointing enabled for vision encoder (encoder level)")

    model = model.to(device)

    if world_size > 1:
        # find_unused_parameters=True needed because vision_tower is frozen
        model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True)

        # When using LoRA + gradient checkpointing with DDP, we must use static graph
        # to avoid "variable marked ready twice" error during backward pass
        if config.use_lora and config.gradient_checkpointing:
            model._set_static_graph()
            if is_main:
                logger.info("DDP static graph enabled for LoRA + gradient checkpointing")

    # Load QA datasets
    datasets = []

    # 1. Local QA dataset (from prepared data)
    if QADataset is not None:
        primary_qa_dataset = QADataset(
            qa_data_dir=config.qa_data_dir,
            pdf_dir=config.pdf_dir,
            tokenizer=tokenizer,
            image_processor=image_processor,
            max_seq_length=config.max_seq_length,
            dpi=config.dpi,
            include_dr=config.include_dr,
        )
        if len(primary_qa_dataset) > 0:
            datasets.append(primary_qa_dataset)
            if is_main:
                logger.info(f"Primary QA dataset: {len(primary_qa_dataset)} samples")

        # Additional QA dataset (if specified)
        if config.additional_qa_data_dir and config.additional_pdf_dir:
            additional_qa_dataset = QADataset(
                qa_data_dir=config.additional_qa_data_dir,
                pdf_dir=config.additional_pdf_dir,
                tokenizer=tokenizer,
                image_processor=image_processor,
                max_seq_length=config.max_seq_length,
                dpi=config.dpi,
                include_dr=config.include_dr,
            )
            if len(additional_qa_dataset) > 0:
                datasets.append(additional_qa_dataset)
                if is_main:
                    logger.info(f"Additional QA dataset: {len(additional_qa_dataset)} samples")
    else:
        if is_main:
            logger.warning("QADataset not available, skipping local QA data")

    # 2. HuggingFace QA dataset (auto-download)
    if config.use_huggingface and HuggingFaceQADataset is not None:
        if config.use_anyres:
            # Wrap in AnyRes processor if not already wrapped
            try:
                from data.preprocessing import AnyResImageProcessor as AnyResIP
                if isinstance(image_processor, AnyResIP):
                    hf_img_proc = image_processor
                else:
                    hf_img_proc = AnyResIP(image_processor)
            except Exception:
                hf_img_proc = image_processor
        else:
            # No AnyRes: use raw image processor as-is
            hf_img_proc = image_processor

        try:
            hf_qa_dataset = HuggingFaceQADataset(
                tokenizer=tokenizer,
                image_processor=hf_img_proc,
                max_seq_length=config.max_seq_length,
                cache_dir=config.hf_cache_dir,
                max_samples=config.hf_max_samples,
                seed=config.seed,
            )
            if len(hf_qa_dataset) > 0:
                datasets.append(hf_qa_dataset)
                if is_main:
                    logger.info(f"HuggingFace QA dataset: {len(hf_qa_dataset)} samples")
        except Exception as e:
            if is_main:
                logger.warning(f"Failed to load HuggingFace QA dataset: {e}")

    # 3. ja-vg-vqa-conversation via build_instruction_dataset (needs image_dir)
    if config.use_huggingface and build_instruction_dataset is not None:
        if not config.image_dir:
            if is_main:
                logger.warning(
                    "llm-jp/ja-vg-vqa-conversation requires --image_dir pointing to "
                    "pre-downloaded Visual Genome images (VG_100K/ and VG_100K_2/). "
                    "Skipping instruction dataset. To use it, download VG images and pass --image_dir."
                )
        else:
            try:
                if config.use_anyres:
                    from data.preprocessing import AnyResImageProcessor as AnyResIP
                    if not isinstance(image_processor, AnyResIP):
                        inst_img_proc = AnyResIP(image_processor)
                    else:
                        inst_img_proc = image_processor
                else:
                    inst_img_proc = image_processor

                instruction_dataset = build_instruction_dataset(
                    tokenizer=tokenizer,
                    image_processor=inst_img_proc,
                    image_dir=config.image_dir,
                    max_seq_length=config.max_seq_length,
                    use_huggingface=True,
                )
                if len(instruction_dataset) > 0:
                    datasets.append(instruction_dataset)
                    if is_main:
                        logger.info(f"Instruction dataset (ja-vg-vqa + SakanaAI): {len(instruction_dataset)} samples")
                elif is_main:
                    logger.warning(
                        "Instruction dataset loaded 0 samples. Check that Visual Genome images "
                        "exist at the --image_dir path (expected: VG_100K/ and VG_100K_2/ subdirs)."
                    )
            except Exception as e:
                if is_main:
                    logger.warning(f"Failed to load instruction dataset: {e}")

    # Combine datasets
    if len(datasets) == 0:
        logger.error("No data found from local QA or HuggingFace sources. Exiting.")
        cleanup_distributed()
        return
    elif len(datasets) == 1:
        full_dataset = datasets[0]
    else:
        full_dataset = ConcatDataset(datasets)
        if is_main:
            logger.info(f"Combined dataset: {len(full_dataset)} total samples from {len(datasets)} sources")

    if len(full_dataset) == 0:
        logger.error("No data found. Exiting.")
        cleanup_distributed()
        return

    # Extract test samples
    random.seed(config.seed)
    all_indices = list(range(len(full_dataset)))
    test_indices = random.sample(all_indices, min(config.num_test_samples, len(all_indices)))
    train_val_indices = [i for i in all_indices if i not in test_indices]

    # Split train/val
    val_size = int(len(train_val_indices) * config.val_split_ratio)
    random.shuffle(train_val_indices)

    train_dataset = Subset(full_dataset, train_val_indices[val_size:])
    val_dataset = Subset(full_dataset, train_val_indices[:val_size])
    test_samples = [full_dataset[i] for i in test_indices]

    logger.info(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}, Test: {len(test_samples)}")

    # Dataloaders
    train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True) if world_size > 1 else None
    val_sampler = DistributedSampler(val_dataset, num_replicas=world_size, rank=rank, shuffle=False) if world_size > 1 else None

    train_loader = DataLoader(
        train_dataset, batch_size=config.batch_size, shuffle=(train_sampler is None),
        sampler=train_sampler, num_workers=config.num_workers, pin_memory=True, drop_last=True,
        collate_fn=collate_fn_variable_crops,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=config.batch_size, shuffle=False,
        sampler=val_sampler, num_workers=config.num_workers, pin_memory=True,
        collate_fn=collate_fn_variable_crops,
    )

    # Optimizer with separate parameter groups for different learning rates
    # VE params -> vision_lr, Projector + LLM params -> learning_rate
    actual_model = model.module if hasattr(model, 'module') else model

    ve_params = [p for p in actual_model.vision_tower.parameters() if p.requires_grad]
    proj_params = [p for p in actual_model.vision_projector.parameters() if p.requires_grad]
    llm_params = [p for p in actual_model.llm.parameters() if p.requires_grad]
    # image_newline is a direct parameter of the VLM, train with projector LR
    newline_params = [actual_model.image_newline] if hasattr(actual_model, 'image_newline') else []

    param_groups = []
    if ve_params:
        param_groups.append({"params": ve_params, "lr": config.vision_lr})
    if proj_params or newline_params:
        param_groups.append({"params": proj_params + newline_params, "lr": config.learning_rate})
    if llm_params:
        param_groups.append({"params": llm_params, "lr": config.learning_rate})

    if is_main:
        logger.info(f"Optimizer param groups:")
        logger.info(f"  Vision encoder: {sum(p.numel() for p in ve_params):,} params, lr={config.vision_lr}")
        logger.info(f"  Projector + newline: {sum(p.numel() for p in proj_params) + sum(p.numel() for p in newline_params):,} params, lr={config.learning_rate}")
        logger.info(f"  LLM: {sum(p.numel() for p in llm_params):,} params, lr={config.learning_rate}")

    optimizer = torch.optim.AdamW(param_groups, lr=config.learning_rate, weight_decay=config.weight_decay)

    num_steps = (len(train_loader) * config.epochs) // config.gradient_accumulation_steps
    warmup_steps = int(num_steps * config.warmup_ratio)

    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=num_steps)
    scaler = torch.cuda.amp.GradScaler(enabled=(config.mixed_precision == 'fp16'))

    if is_main:
        logger.info(f"Training steps: {num_steps}, Warmup: {warmup_steps}")
        logger.info(f"Effective batch: {config.batch_size} x {config.gradient_accumulation_steps} x {world_size}")

    # Training loop
    global_step = 0
    best_val_loss = float('inf')
    skip_eval = config.skip_eval_during_training

    if is_main and skip_eval:
        logger.info("Evaluation during training is disabled (skip_eval_during_training=True)")
        logger.info("Evaluation will run only after all training is complete")

    for epoch in range(config.epochs):
        if train_sampler:
            train_sampler.set_epoch(epoch)

        avg_loss, global_step = train_epoch(
            model, train_loader, optimizer, scheduler, scaler,
            config, epoch, global_step, device, train_logger,
            test_samples, tokenizer,
            skip_eval=skip_eval,
        )

        if is_main:
            logger.info(f"Epoch {epoch + 1} loss: {avg_loss:.4f}")

        # Skip validation during training to avoid distributed hangs
        if not skip_eval:
            val_loss = evaluate(model, val_loader, config, device)

            if is_main:
                logger.info(f"Epoch {epoch + 1} val loss: {val_loss:.4f}")

                if train_logger:
                    train_logger.log_eval(global_step, epoch + 1, val_loss)
                    train_logger.log_epoch(epoch + 1, avg_loss, val_loss)

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    save_checkpoint(model, tokenizer, optimizer, scheduler, config, config.output_dir, 'best', global_step, epoch)

        if is_main:
            save_checkpoint(model, tokenizer, optimizer, scheduler, config, config.output_dir, f'epoch{epoch+1}', global_step, epoch)

        if world_size > 1:
            dist.barrier()

    # Save final checkpoint first (all ranks participate for barrier)
    if is_main:
        save_checkpoint(model, tokenizer, optimizer, scheduler, config, config.output_dir, 'final', global_step, epoch)

    if world_size > 1:
        dist.barrier()

    # Run final evaluation only on main process after training is complete
    if is_main and skip_eval:
        logger.info("Running final evaluation after training completion...")

        # Run validation on main process only
        val_loss = evaluate(model, val_loader, config, device)
        logger.info(f"Final validation loss: {val_loss:.4f}")

        if train_logger:
            train_logger.log_eval(global_step, config.epochs, val_loss)
            train_logger.log_epoch(config.epochs, avg_loss, val_loss)

        # Save checkpoint-best (skip_eval mode only evaluates once, so final = best)
        save_checkpoint(model, tokenizer, optimizer, scheduler, config,
                        config.output_dir, 'best', global_step, epoch)
        logger.info("Saved checkpoint-best (post-training evaluation)")

        # Run test evaluation
        if test_samples and tokenizer and train_logger:
            logger.info("Running final test evaluation...")
            evaluations = evaluate_test_samples(model, test_samples, tokenizer, device)
            for ev in evaluations:
                train_logger.log_test_evaluation(global_step, ev['question'], ev['model_response'], ev['correct_answer'])
            train_logger.save_test_evaluation_json(global_step, evaluations)

    if is_main:
        if train_logger:
            train_logger.finalize()

        logger.info(f"Training complete. Model saved to {config.output_dir}")

    cleanup_distributed()


# ============================================================================
# Main Entry Point
# ============================================================================

def parse_args() -> TrainingConfig:
    parser = argparse.ArgumentParser(description="Phase 1 Stage 1-2: VLM Training with QA")

    parser.add_argument('--llm_path', type=str, default='./outputs/phase1/stage1-1/checkpoint-best',
                        help='Stage 1-1 checkpoint directory (for tokenizer and projector)')
    parser.add_argument('--base_llm_path', type=str,
                        default='llm-jp/llm-jp-4-8b',
                        help='Base LLM to load (fresh, without adapters). Use a local path on ABCI if needed.')
    parser.add_argument('--vision_tower', type=str, default='google/siglip2-so400m-patch14-384')
    parser.add_argument('--use_anyres', action='store_true', default=True,
                        help='Enable AnyRes multi-crop (default: ON for Stage 1.5/2)')
    parser.add_argument('--no_anyres', dest='use_anyres', action='store_false',
                        help='Disable AnyRes')
    parser.add_argument('--select_layer', type=int, default=-2,
                        help='Vision encoder layer to extract features from (-2 = second-to-last)')
    parser.add_argument('--vision_lr', type=float, default=2e-6,
                        help='Learning rate for vision encoder (default: 2e-6)')
    parser.add_argument('--qa_data_dir', type=str, default='./data/prepared_data/qa')
    parser.add_argument('--pdf_dir', type=str, default='./data/pdf_downloads/other_pdfs')
    parser.add_argument('--additional_qa_data_dir', type=str, default=None,
                        help='Additional QA data directory (optional)')
    parser.add_argument('--additional_pdf_dir', type=str, default=None,
                        help='Additional PDF directory for additional QA data (optional)')
    parser.add_argument('--output_dir', type=str, default='./outputs/phase1/stage1-2')

    parser.add_argument('--batch_size', type=int, default=2)
    parser.add_argument('--gradient_accumulation_steps', type=int, default=128)
    parser.add_argument('--gradient_checkpointing', action='store_true', default=True)
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--learning_rate', type=float, default=2e-5)
    parser.add_argument('--warmup_ratio', type=float, default=0.03)

    parser.add_argument('--max_seq_length', type=int, default=2048)
    parser.add_argument('--mixed_precision', type=str, default='bf16')

    parser.add_argument('--use_lora', action='store_true', default=True)
    parser.add_argument('--no_lora', dest='use_lora', action='store_false',
                        help='Disable LoRA (trains only projector)')
    parser.add_argument('--lora_r', type=int, default=64)
    parser.add_argument('--lora_alpha', type=int, default=128)

    parser.add_argument('--run_name', type=str, default=None)
    parser.add_argument('--save_steps', type=int, default=500)
    parser.add_argument('--eval_steps', type=int, default=250)
    parser.add_argument('--test_eval_steps', type=int, default=500)
    parser.add_argument('--logging_steps', type=int, default=10)
    parser.add_argument('--num_test_samples', type=int, default=10)

    parser.add_argument('--val_split_ratio', type=float, default=0.1)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--dpi', type=int, default=150)
    parser.add_argument('--include_dr', action='store_true', default=True)
    parser.add_argument('--skip_eval_during_training', action='store_true', default=True,
                        help='Skip evaluation during training to avoid distributed hangs (default: True)')
    parser.add_argument('--no_skip_eval', action='store_true', default=False,
                        help='Enable evaluation during training (may cause hangs in distributed mode)')

    # HuggingFace auto-download options
    parser.add_argument('--use_huggingface', action='store_true', default=True,
                        help='Auto-download datasets from HuggingFace when no local path specified')
    parser.add_argument('--no_huggingface', dest='use_huggingface', action='store_false',
                        help='Disable HuggingFace auto-download')
    parser.add_argument('--image_dir', type=str, default=None,
                        help='Image directory for Visual Genome images (needed for ja-vg-vqa)')
    parser.add_argument('--hf_cache_dir', type=str, default=None,
                        help='Cache directory for HuggingFace datasets')
    parser.add_argument('--hf_max_samples', type=int, default=None,
                        help='Max samples to use from HuggingFace QA dataset (random subset)')

    args = parser.parse_args()
    # Handle --no_skip_eval flag
    if args.no_skip_eval:
        args.skip_eval_during_training = False
    # Remove no_skip_eval from args before passing to TrainingConfig
    args_dict = vars(args)
    args_dict.pop('no_skip_eval', None)
    return TrainingConfig(**args_dict)


def main():
    config = parse_args()

    logger.info("=" * 60)
    logger.info("Phase 1 Stage 1-2: Vision-Language Training with QA")
    logger.info(f"Base LLM: {config.base_llm_path}")
    logger.info(f"Stage 1-1 Checkpoint: {config.llm_path}")
    logger.info(f"Vision: {config.vision_tower}")
    logger.info(f"Output: {config.output_dir}")
    logger.info("=" * 60)

    train(config)
    logger.info("Done!")


if __name__ == '__main__':
    main()
