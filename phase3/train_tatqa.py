#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
train_tatqa.py

Fine-tuning script for TAT-QA dataset in LLaVA conversation format.
Performs tabular and textual question answering fine-tuning on LLMs.

Usage:
    python train_tatqa.py --llm_path /path/to/llm --data_path ./dataset --output_dir ./outputs

Training Strategy:
    - Uses TAT-QA training data for hybrid tabular-textual QA learning
    - Converts data to LLaVA-style conversation format
    - Supports distributed training with DDP
    - Local logging (CSV + matplotlib plots, no wandb/tensorboard)

TAT-QA Dataset:
    - Contains 16,552 questions on 2,757 hybrid contexts from financial reports
    - Answer types: span, multi-span, arithmetic, count
    - Includes table data and paragraph text

References:
    - TAT-QA: https://arxiv.org/abs/2104.10142
    - LLaVA: https://arxiv.org/abs/2304.08485
"""

import argparse
import csv
import json
import logging
import os
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for saving plots
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Dataset, DataLoader, random_split
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    get_cosine_schedule_with_warmup,
    BitsAndBytesConfig,
)

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(name)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
    ]
)
logger = logging.getLogger(__name__)

# ── CUDA Performance Tuning ─────────────────────────────────────────────────
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.set_float32_matmul_precision('high')


# ============================================================================
# Distributed Training Setup
# ============================================================================

def setup_distributed():
    """
    Initialize distributed training environment.
    Returns (rank, local_rank, world_size) tuple.
    """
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
        # Single GPU fallback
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
    """Clean up distributed training."""
    if dist.is_initialized():
        dist.destroy_process_group()


def is_main_process(rank: int = 0) -> bool:
    """Check if current process is the main process."""
    return rank == 0


# ============================================================================
# Metrics Logger (CSV + Plotting)
# ============================================================================

class MetricsLogger:
    """
    Local metrics logger that saves training metrics to CSV and generates plots.
    Replaces wandb functionality with local file storage.
    """

    def __init__(self, log_dir: str, run_name: str):
        """
        Initialize the metrics logger.

        Args:
            log_dir: Directory to save logs and plots
            run_name: Name of the training run
        """
        self.log_dir = Path(log_dir)
        self.run_name = run_name

        # Create directories
        self.metrics_dir = self.log_dir / "metrics"
        self.plots_dir = self.log_dir / "plots"
        self.metrics_dir.mkdir(parents=True, exist_ok=True)
        self.plots_dir.mkdir(parents=True, exist_ok=True)

        # CSV file paths
        self.train_csv_path = self.metrics_dir / f"{run_name}_train_metrics.csv"
        self.eval_csv_path = self.metrics_dir / f"{run_name}_eval_metrics.csv"
        self.test_csv_path = self.metrics_dir / f"{run_name}_test_metrics.csv"
        self.epoch_csv_path = self.metrics_dir / f"{run_name}_epoch_metrics.csv"

        # Initialize CSV files with headers
        self._init_csv(self.train_csv_path, [
            "global_step", "epoch", "loss", "avg_loss", "learning_rate", "timestamp"
        ])
        self._init_csv(self.eval_csv_path, [
            "global_step", "epoch", "eval_loss", "timestamp"
        ])
        self._init_csv(self.test_csv_path, [
            "global_step", "epoch", "test_loss", "accuracy", "timestamp"
        ])
        self._init_csv(self.epoch_csv_path, [
            "epoch", "train_loss", "eval_loss", "test_loss", "timestamp"
        ])

        # In-memory storage for plotting
        self.train_metrics: List[Dict] = []
        self.eval_metrics: List[Dict] = []
        self.test_metrics: List[Dict] = []
        self.epoch_metrics: List[Dict] = []

        logger.info(f"MetricsLogger initialized. Logs will be saved to: {self.log_dir}")

    def _init_csv(self, filepath: Path, headers: List[str]):
        """Initialize a CSV file with headers."""
        with open(filepath, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(headers)

    def log_train_step(
        self,
        global_step: int,
        epoch: float,
        loss: float,
        avg_loss: float,
        learning_rate: float,
    ):
        """Log a training step."""
        timestamp = datetime.now().isoformat()
        row = [global_step, epoch, loss, avg_loss, learning_rate, timestamp]

        # Append to CSV
        with open(self.train_csv_path, 'a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(row)

        # Store in memory for plotting
        self.train_metrics.append({
            "global_step": global_step,
            "epoch": epoch,
            "loss": loss,
            "avg_loss": avg_loss,
            "learning_rate": learning_rate,
        })

    def log_eval(self, global_step: int, epoch: int, eval_loss: float):
        """Log evaluation metrics."""
        timestamp = datetime.now().isoformat()
        row = [global_step, epoch, eval_loss, timestamp]

        # Append to CSV
        with open(self.eval_csv_path, 'a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(row)

        # Store in memory
        self.eval_metrics.append({
            "global_step": global_step,
            "epoch": epoch,
            "eval_loss": eval_loss,
        })

    def log_test(self, global_step: int, epoch: int, test_loss: float, accuracy: float = None):
        """Log test metrics."""
        timestamp = datetime.now().isoformat()
        row = [global_step, epoch, test_loss, accuracy if accuracy is not None else "", timestamp]

        # Append to CSV
        with open(self.test_csv_path, 'a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(row)

        # Store in memory
        self.test_metrics.append({
            "global_step": global_step,
            "epoch": epoch,
            "test_loss": test_loss,
            "accuracy": accuracy,
        })

    def log_test_examples(self, epoch: int, examples: List[Dict], accuracy: float, correct: int, total: int):
        """Log test examples to a separate file."""
        examples_path = self.metrics_dir / f"{self.run_name}_test_examples_epoch{epoch}.txt"
        with open(examples_path, 'w', encoding='utf-8') as f:
            f.write(f"Test Evaluation Results - Epoch {epoch}\n")
            f.write("=" * 60 + "\n")
            f.write(f"Accuracy: {accuracy:.4f} ({correct}/{total})\n")
            f.write("=" * 60 + "\n\n")

            for i, ex in enumerate(examples, 1):
                f.write(f"Example {i}:\n")
                f.write("-" * 40 + "\n")
                f.write(f"Question: {ex.get('question', 'N/A')}\n")
                f.write(f"Answer Type: {ex.get('answer_type', 'N/A')}\n")
                f.write(f"Expected Answer: {ex.get('expected_answer', 'N/A')}\n")
                f.write(f"Predicted: {ex.get('predicted', 'N/A')}\n")
                f.write(f"Correct: {'Yes' if ex.get('is_correct') else 'No'}\n")
                f.write("\n")

        logger.info(f"Test examples saved to: {examples_path}")

    def log_epoch(self, epoch: int, train_loss: float, eval_loss: float, test_loss: float = None):
        """Log epoch summary."""
        timestamp = datetime.now().isoformat()
        row = [epoch, train_loss, eval_loss, test_loss if test_loss is not None else "", timestamp]

        # Append to CSV
        with open(self.epoch_csv_path, 'a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(row)

        # Store in memory
        self.epoch_metrics.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "eval_loss": eval_loss,
            "test_loss": test_loss,
        })

    def plot_metrics(self):
        """Generate and save all plots."""
        logger.info("Generating training plots...")

        # Plot 1: Training Loss over Steps
        if self.train_metrics:
            self._plot_training_loss()

        # Plot 2: Learning Rate Schedule
        if self.train_metrics:
            self._plot_learning_rate()

        # Plot 3: Train vs Eval Loss per Epoch
        if self.epoch_metrics:
            self._plot_epoch_comparison()

        # Plot 4: Combined Dashboard
        if self.train_metrics:
            self._plot_dashboard()

        logger.info(f"Plots saved to: {self.plots_dir}")

    def _plot_training_loss(self):
        """Plot training loss over steps."""
        fig, ax = plt.subplots(figsize=(10, 6))

        steps = [m["global_step"] for m in self.train_metrics]
        losses = [m["loss"] for m in self.train_metrics]
        avg_losses = [m["avg_loss"] for m in self.train_metrics]

        ax.plot(steps, losses, alpha=0.3, label="Step Loss", color="blue")
        ax.plot(steps, avg_losses, label="Avg Loss", color="red", linewidth=2)

        ax.set_xlabel("Global Step")
        ax.set_ylabel("Loss")
        ax.set_title(f"Training Loss - {self.run_name}")
        ax.legend()
        ax.grid(True, alpha=0.3)

        filepath = self.plots_dir / f"{self.run_name}_training_loss.png"
        fig.savefig(filepath, dpi=150, bbox_inches='tight')
        plt.close(fig)

    def _plot_learning_rate(self):
        """Plot learning rate schedule."""
        fig, ax = plt.subplots(figsize=(10, 6))

        steps = [m["global_step"] for m in self.train_metrics]
        lrs = [m["learning_rate"] for m in self.train_metrics]

        ax.plot(steps, lrs, color="green", linewidth=2)

        ax.set_xlabel("Global Step")
        ax.set_ylabel("Learning Rate")
        ax.set_title(f"Learning Rate Schedule - {self.run_name}")
        ax.grid(True, alpha=0.3)
        ax.ticklabel_format(style='scientific', axis='y', scilimits=(0, 0))

        filepath = self.plots_dir / f"{self.run_name}_learning_rate.png"
        fig.savefig(filepath, dpi=150, bbox_inches='tight')
        plt.close(fig)

    def _plot_epoch_comparison(self):
        """Plot train vs eval loss per epoch."""
        fig, ax = plt.subplots(figsize=(10, 6))

        epochs = [m["epoch"] for m in self.epoch_metrics]
        train_losses = [m["train_loss"] for m in self.epoch_metrics]
        eval_losses = [m["eval_loss"] for m in self.epoch_metrics]

        x = range(len(epochs))
        width = 0.35

        ax.bar([i - width/2 for i in x], train_losses, width, label="Train Loss", color="blue", alpha=0.7)
        ax.bar([i + width/2 for i in x], eval_losses, width, label="Eval Loss", color="orange", alpha=0.7)

        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.set_title(f"Train vs Eval Loss - {self.run_name}")
        ax.set_xticks(x)
        ax.set_xticklabels([f"Epoch {e}" for e in epochs])
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')

        filepath = self.plots_dir / f"{self.run_name}_epoch_comparison.png"
        fig.savefig(filepath, dpi=150, bbox_inches='tight')
        plt.close(fig)

    def _plot_dashboard(self):
        """Create a combined dashboard with multiple subplots."""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle(f"Training Dashboard - {self.run_name}", fontsize=14, fontweight='bold')

        # Subplot 1: Training Loss
        ax1 = axes[0, 0]
        steps = [m["global_step"] for m in self.train_metrics]
        avg_losses = [m["avg_loss"] for m in self.train_metrics]
        ax1.plot(steps, avg_losses, color="red", linewidth=2)
        ax1.set_xlabel("Global Step")
        ax1.set_ylabel("Avg Loss")
        ax1.set_title("Training Loss")
        ax1.grid(True, alpha=0.3)

        # Subplot 2: Learning Rate
        ax2 = axes[0, 1]
        lrs = [m["learning_rate"] for m in self.train_metrics]
        ax2.plot(steps, lrs, color="green", linewidth=2)
        ax2.set_xlabel("Global Step")
        ax2.set_ylabel("Learning Rate")
        ax2.set_title("Learning Rate Schedule")
        ax2.grid(True, alpha=0.3)
        ax2.ticklabel_format(style='scientific', axis='y', scilimits=(0, 0))

        # Subplot 3: Loss Distribution (Histogram)
        ax3 = axes[1, 0]
        losses = [m["loss"] for m in self.train_metrics]
        ax3.hist(losses, bins=50, color="blue", alpha=0.7, edgecolor='black')
        ax3.set_xlabel("Loss")
        ax3.set_ylabel("Frequency")
        ax3.set_title("Loss Distribution")
        ax3.grid(True, alpha=0.3)

        # Subplot 4: Epoch Summary (if available)
        ax4 = axes[1, 1]
        if self.epoch_metrics:
            epochs = [m["epoch"] for m in self.epoch_metrics]
            train_losses = [m["train_loss"] for m in self.epoch_metrics]
            eval_losses = [m["eval_loss"] for m in self.epoch_metrics]
            ax4.plot(epochs, train_losses, 'o-', label="Train", color="blue", markersize=8)
            ax4.plot(epochs, eval_losses, 's-', label="Eval", color="orange", markersize=8)
            ax4.set_xlabel("Epoch")
            ax4.set_ylabel("Loss")
            ax4.set_title("Epoch Summary")
            ax4.legend()
            ax4.grid(True, alpha=0.3)
        else:
            ax4.text(0.5, 0.5, "No epoch data yet", ha='center', va='center', transform=ax4.transAxes)
            ax4.set_title("Epoch Summary")

        plt.tight_layout()
        filepath = self.plots_dir / f"{self.run_name}_dashboard.png"
        fig.savefig(filepath, dpi=150, bbox_inches='tight')
        plt.close(fig)

    def save_config(self, config: dict):
        """Save training configuration to JSON."""
        config_path = self.metrics_dir / f"{self.run_name}_config.json"
        with open(config_path, 'w', encoding='utf-8') as f:
            json.dump(config, f, indent=2, default=str)

    def finalize(self):
        """Finalize logging: generate all plots and save summary."""
        self.plot_metrics()

        # Save summary statistics
        if self.train_metrics:
            summary = {
                "run_name": self.run_name,
                "total_steps": len(self.train_metrics),
                "final_loss": self.train_metrics[-1]["loss"],
                "final_avg_loss": self.train_metrics[-1]["avg_loss"],
                "min_loss": min(m["loss"] for m in self.train_metrics),
                "max_loss": max(m["loss"] for m in self.train_metrics),
            }
            if self.epoch_metrics:
                summary["epochs_completed"] = len(self.epoch_metrics)
                summary["best_eval_loss"] = min(m["eval_loss"] for m in self.epoch_metrics)

            summary_path = self.metrics_dir / f"{self.run_name}_summary.json"
            with open(summary_path, 'w', encoding='utf-8') as f:
                json.dump(summary, f, indent=2)

            logger.info(f"Training summary: {summary}")


# ============================================================================
# TAT-QA Data Processing
# ============================================================================

def table_to_text(table_data: List[List[str]]) -> str:
    """
    Convert TAT-QA table to linearized text representation.

    Args:
        table_data: 2D list representing the table

    Returns:
        Linearized text representation of the table
    """
    if not table_data:
        return ""

    rows = []
    for i, row in enumerate(table_data):
        if i == 0:
            # Header row
            header_text = " | ".join(str(cell) for cell in row)
            rows.append(f"[Header] {header_text}")
        else:
            row_text = " | ".join(str(cell) for cell in row)
            rows.append(f"[Row {i}] {row_text}")

    return "\n".join(rows)


def paragraphs_to_text(paragraphs: List[Dict[str, Any]]) -> str:
    """
    Convert TAT-QA paragraphs to text.

    Args:
        paragraphs: List of paragraph dictionaries with 'text' and 'order' fields

    Returns:
        Combined paragraph text
    """
    if not paragraphs:
        return ""

    # Sort by order if available
    sorted_paragraphs = sorted(paragraphs, key=lambda x: x.get('order', 0))
    return " ".join(p.get('text', '') for p in sorted_paragraphs)


def build_tatqa_context(entry: Dict[str, Any]) -> str:
    """
    Build context from TAT-QA table and paragraphs.

    Args:
        entry: TAT-QA data entry containing 'table' and 'paragraphs'

    Returns:
        Combined context string
    """
    parts = []

    # Paragraphs (text content)
    if 'paragraphs' in entry and entry['paragraphs']:
        paragraph_text = paragraphs_to_text(entry['paragraphs'])
        if paragraph_text.strip():
            parts.append(f"Text:\n{paragraph_text}")

    # Table
    if 'table' in entry and entry['table']:
        table_obj = entry['table']
        # TAT-QA table structure: {'uid': ..., 'table': [[...]]}
        if isinstance(table_obj, dict) and 'table' in table_obj:
            table_data = table_obj['table']
        else:
            table_data = table_obj

        table_text = table_to_text(table_data)
        if table_text:
            parts.append(f"\n[Table]\n{table_text}")

    return "\n\n".join(parts)


def format_tatqa_answer(question: Dict[str, Any]) -> str:
    """
    Format TAT-QA answer based on answer type.

    Args:
        question: Question dictionary with 'answer', 'answer_type', 'derivation', 'scale'

    Returns:
        Formatted answer string
    """
    answer = question.get('answer', '')
    answer_type = question.get('answer_type', 'span')
    derivation = question.get('derivation', '')
    scale = question.get('scale', '')

    # Format answer based on type
    if answer_type == 'multi-span':
        # Multiple spans - join with comma
        if isinstance(answer, list):
            answer_str = ", ".join(str(a) for a in answer)
        else:
            answer_str = str(answer)
    elif answer_type == 'arithmetic':
        # Arithmetic - include derivation
        if isinstance(answer, (int, float)):
            if isinstance(answer, float) and answer == int(answer):
                answer_str = str(int(answer))
            else:
                answer_str = str(round(answer, 5)) if isinstance(answer, float) else str(answer)
        else:
            answer_str = str(answer)

        if derivation:
            answer_str = f"Calculation: {derivation}\nResult: {answer_str}"
    elif answer_type == 'count':
        answer_str = str(answer)
    else:
        # span type
        if isinstance(answer, list):
            answer_str = answer[0] if len(answer) == 1 else ", ".join(str(a) for a in answer)
        else:
            answer_str = str(answer)

    # Add scale if present
    if scale:
        answer_str = f"{answer_str} ({scale})"

    return answer_str


class TATQADataset(Dataset):
    """
    Dataset for TAT-QA fine-tuning.
    Converts data to LLaVA-style conversation format.
    """

    def __init__(
        self,
        data: List[Dict[str, Any]],
        tokenizer,
        max_seq_length: int = 2048,
    ):
        """
        Initialize the dataset.

        Args:
            data: List of TAT-QA entries (each entry contains table, paragraphs, questions)
            tokenizer: HuggingFace tokenizer
            max_seq_length: Maximum sequence length
        """
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length

        # Add special tokens if needed
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
            tokenizer.pad_token_id = tokenizer.eos_token_id

        # Flatten data: create one sample per question
        self.samples = []
        for entry in data:
            context = build_tatqa_context(entry)
            questions = entry.get('questions', [])

            for q in questions:
                self.samples.append({
                    'context': context,
                    'question': q.get('question', ''),
                    'answer': format_tatqa_answer(q),
                    'answer_type': q.get('answer_type', 'span'),
                })

        logger.info(f"Loaded {len(self.samples)} question-answer pairs from {len(data)} contexts")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.samples[idx]
        return self._process_sample(sample)

    def _process_sample(self, sample: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        """Process a TAT-QA sample into tokenized format."""
        context = sample['context']
        question = sample['question']
        answer = sample['answer']

        # Build conversation in llm-jp-4 chat template format
        system_prefix = "以下は、タスクを説明する指示です。要求を適切に満たす応答を書きなさい。"
        instruction_content = f"You are a financial question answering assistant. Given the following financial document containing text and tabular data, answer the question accurately.\n\nContext:\n{context}\n\n{question}"

        # Build full prompt
        prompt = f"{system_prefix}\n\n### 指示:\n{instruction_content}"
        full_text = f"{prompt}\n\n### 応答:\n{answer}{self.tokenizer.eos_token}"

        # Tokenize
        tokenized = self.tokenizer(
            full_text,
            max_length=self.max_seq_length,
            truncation=True,
            padding='max_length',
            return_tensors='pt',
        )

        input_ids = tokenized['input_ids'].squeeze(0)
        attention_mask = tokenized['attention_mask'].squeeze(0)

        # Create labels (mask the prompt, only compute loss on response)
        labels = input_ids.clone()

        # Find where the assistant response starts
        prompt_tokenized = self.tokenizer(
            f"{prompt}\n\n### 応答:\n",
            max_length=self.max_seq_length,
            truncation=True,
            return_tensors='pt',
        )
        prompt_length = prompt_tokenized['input_ids'].shape[1]

        # Mask prompt tokens in labels
        labels[:prompt_length] = -100

        # Mask padding
        labels[attention_mask == 0] = -100

        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'labels': labels,
        }


def load_tatqa_data(
    data_path: str,
    split: str = "train",
) -> List[Dict[str, Any]]:
    """
    Load TAT-QA data from directory.

    Args:
        data_path: Path to directory containing JSON files
        split: "train", "dev", or "test"

    Returns:
        List of data entries
    """
    # TAT-QA file naming convention
    filename = f"tatqa_dataset_{split}.json"

    data_path = Path(data_path)

    if data_path.is_dir():
        # Load from directory — search multiple possible locations
        json_path = None
        candidates = [
            data_path / filename,
            data_path / "dataset" / filename,
            data_path / "dataset_raw" / filename,
        ]
        for found in data_path.rglob(filename):
            candidates.append(found)

        for candidate in candidates:
            if candidate.exists():
                json_path = candidate
                break

        if json_path is None:
            available = list(data_path.rglob("*.json"))
            available_str = "\n  ".join(str(f) for f in available[:20])
            raise FileNotFoundError(
                f"Could not find {filename} in {data_path}.\n"
                f"Available JSON files:\n  {available_str}"
            )

        logger.info(f"Loading from file: {json_path}")
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    else:
        # Assume it's a direct path to JSON
        logger.info(f"Loading from file: {data_path}")
        with open(data_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

    logger.info(f"Loaded {len(data)} {split} contexts")
    return data


# ============================================================================
# Training Configuration
# ============================================================================

@dataclass
class TrainingConfig:
    """Training configuration for TAT-QA fine-tuning."""

    # Model paths
    llm_path: str = field(
        default="llm-jp/llm-jp-4-8b",
        metadata={"help": "Path or HuggingFace ID of the LLM"}
    )
    adapter_path: Optional[str] = field(
        default=None,
        metadata={"help": "Path to LoRA adapter from Phase 2 (merged into base model before training)"}
    )

    # Data paths
    data_path: str = field(
        default="./dataset",
        metadata={"help": "Path to TAT-QA data directory"}
    )

    # Output settings
    output_dir: str = field(
        default="./outputs/tatqa",
        metadata={"help": "Directory for checkpoints and logs"}
    )

    # Training hyperparameters
    batch_size: int = field(
        default=2,
        metadata={"help": "Per-device batch size"}
    )
    gradient_accumulation_steps: int = field(
        default=8,
        metadata={"help": "Gradient accumulation steps"}
    )
    gradient_checkpointing: bool = field(
        default=True,
        metadata={"help": "Enable gradient checkpointing to reduce memory"}
    )
    epochs: int = field(
        default=3,
        metadata={"help": "Number of training epochs"}
    )
    learning_rate: float = field(
        default=5e-6,
        metadata={"help": "Learning rate"}
    )
    warmup_ratio: float = field(
        default=0.03,
        metadata={"help": "Warmup ratio for LR scheduler"}
    )
    weight_decay: float = field(
        default=0.01,
        metadata={"help": "Weight decay"}
    )
    max_grad_norm: float = field(
        default=1.0,
        metadata={"help": "Maximum gradient norm for clipping"}
    )

    # Model configuration
    max_seq_length: int = field(
        default=2048,
        metadata={"help": "Maximum sequence length"}
    )

    # Mixed precision
    mixed_precision: str = field(
        default="bf16",
        metadata={"help": "Mixed precision: 'fp32', 'fp16', or 'bf16'"}
    )

    # LoRA settings (enabled by default to prevent catastrophic forgetting)
    use_lora: bool = field(
        default=True,
        metadata={"help": "Use LoRA for parameter-efficient fine-tuning"}
    )
    lora_r: int = field(
        default=16,
        metadata={"help": "LoRA rank"}
    )
    lora_alpha: int = field(
        default=32,
        metadata={"help": "LoRA alpha"}
    )
    lora_dropout: float = field(
        default=0.05,
        metadata={"help": "LoRA dropout"}
    )

    # Quantization
    use_4bit: bool = field(
        default=False,
        metadata={"help": "Use 4-bit quantization"}
    )

    # Run name
    run_name: Optional[str] = field(
        default=None,
        metadata={"help": "Run name for output directory"}
    )

    # Checkpointing
    save_steps: int = field(
        default=500,
        metadata={"help": "Save checkpoint every N steps"}
    )
    eval_steps: int = field(
        default=250,
        metadata={"help": "Evaluate every N steps"}
    )
    logging_steps: int = field(
        default=10,
        metadata={"help": "Log every N steps"}
    )
    save_total_limit: int = field(
        default=3,
        metadata={"help": "Maximum number of checkpoints to keep"}
    )

    # Misc
    seed: int = field(default=42, metadata={"help": "Random seed"})
    num_workers: int = field(default=4, metadata={"help": "DataLoader workers"})
    val_split_ratio: float = field(default=0.05, metadata={"help": "Validation split ratio"})


# ============================================================================
# Training Functions
# ============================================================================

def train_epoch(
    model,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.cuda.amp.GradScaler,
    config: TrainingConfig,
    epoch: int,
    global_step: int,
    device: torch.device,
    metrics_logger: Optional[MetricsLogger] = None,
) -> Tuple[float, int]:
    """Train for one epoch."""
    model.train()
    total_loss = 0.0
    num_batches = 0

    progress_bar = tqdm(
        dataloader,
        desc=f"Epoch {epoch + 1}",
        disable=False,
    )

    optimizer.zero_grad(set_to_none=True)

    _amp_dtype = torch.bfloat16 if config.mixed_precision == 'bf16' else torch.float16
    _amp_enabled = config.mixed_precision != 'fp32'

    for step, batch in enumerate(progress_bar):
        # Move batch to device (non-blocking for pinned memory)
        input_ids = batch['input_ids'].to(device, non_blocking=True)
        attention_mask = batch['attention_mask'].to(device, non_blocking=True)
        labels = batch['labels'].to(device, non_blocking=True)

        # Forward pass with mixed precision
        with torch.amp.autocast('cuda', enabled=_amp_enabled, dtype=_amp_dtype):
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )
            loss = outputs.loss / config.gradient_accumulation_steps

        # Backward pass
        scaler.scale(loss).backward()

        total_loss += loss.detach() * config.gradient_accumulation_steps
        num_batches += 1

        # Update weights
        if (step + 1) % config.gradient_accumulation_steps == 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1

            # Logging
            if global_step % config.logging_steps == 0:
                current_lr = scheduler.get_last_lr()[0]
                avg_loss = (total_loss / num_batches).item()
                step_loss = loss.item() * config.gradient_accumulation_steps

                progress_bar.set_postfix({
                    'loss': f'{step_loss:.4f}',
                    'avg_loss': f'{avg_loss:.4f}',
                    'lr': f'{current_lr:.2e}',
                })

                # Log to CSV
                if metrics_logger:
                    metrics_logger.log_train_step(
                        global_step=global_step,
                        epoch=epoch + step / len(dataloader),
                        loss=step_loss,
                        avg_loss=avg_loss,
                        learning_rate=current_lr,
                    )

    avg_epoch_loss = (total_loss / num_batches).item()
    return avg_epoch_loss, global_step


def evaluate(
    model,
    dataloader: DataLoader,
    config: TrainingConfig,
    device: torch.device,
) -> Dict[str, float]:
    """Evaluate the model on validation set."""
    model.eval()
    total_loss = 0.0
    num_batches = 0

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating", leave=False):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)

            with torch.cuda.amp.autocast(
                enabled=(config.mixed_precision != 'fp32'),
                dtype=torch.bfloat16 if config.mixed_precision == 'bf16' else torch.float16,
            ):
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )

            total_loss += outputs.loss.item()
            num_batches += 1

    return {
        'eval_loss': total_loss / num_batches,
    }


def extract_answer_from_response(response: str) -> str:
    """Extract the answer value from the model response."""
    # Look for "Result:" pattern (for arithmetic) or just take the response
    if "Result:" in response:
        answer_part = response.split("Result:")[-1].strip()
        answer_part = answer_part.split("\n")[0].strip()
        return answer_part
    # Take first non-empty line
    for line in response.split("\n"):
        line = line.strip()
        if line and not line.startswith("Calculation:"):
            return line
    return response.strip()


def normalize_answer(answer: str) -> str:
    """Normalize answer for comparison."""
    answer = str(answer).strip().lower()
    # Remove scale markers and common formatting
    answer = answer.replace(",", "").replace("%", "").replace("$", "")
    # Remove parenthetical scale info
    if "(" in answer:
        answer = answer.split("(")[0].strip()
    try:
        val = float(answer)
        return str(round(val, 4))
    except ValueError:
        return answer


def evaluate_test_with_generation(
    model,
    test_data: List[Dict[str, Any]],
    tokenizer,
    config: TrainingConfig,
    device: torch.device,
    max_samples: int = 100,
    num_examples: int = 5,
) -> Dict[str, Any]:
    """
    Evaluate test set with generation to compute accuracy and collect examples.
    """
    model.eval()

    correct = 0
    total = 0
    examples = []

    # Flatten test data (each entry has multiple questions)
    flattened = []
    for entry in test_data:
        context = build_tatqa_context(entry)
        questions = entry.get('questions', [])
        for q in questions:
            flattened.append({
                'context': context,
                'question': q.get('question', ''),
                'answer': format_tatqa_answer(q),
                'raw_answer': q.get('answer', ''),
                'answer_type': q.get('answer_type', 'span'),
            })

    eval_data = flattened[:max_samples] if len(flattened) > max_samples else flattened

    with torch.no_grad():
        for sample in tqdm(eval_data, desc="Test Evaluation (Generation)", leave=False):
            context = sample['context']
            question = sample['question']
            expected_answer = sample['answer']

            system_prefix = "以下は、タスクを説明する指示です。要求を適切に満たす応答を書きなさい。"
            instruction_content = f"You are a financial question answering assistant. Given the following financial document containing text and tabular data, answer the question accurately.\n\nContext:\n{context}\n\n{question}"

            prompt = f"{system_prefix}\n\n### 指示:\n{instruction_content}\n\n### 応答:\n"

            inputs = tokenizer(
                prompt,
                return_tensors='pt',
                truncation=True,
                max_length=config.max_seq_length - 128,
            ).to(device)

            try:
                with torch.cuda.amp.autocast(
                    enabled=(config.mixed_precision != 'fp32'),
                    dtype=torch.bfloat16 if config.mixed_precision == 'bf16' else torch.float16,
                ):
                    outputs = model.generate(
                        **inputs,
                        max_new_tokens=128,
                        do_sample=False,
                        pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=tokenizer.eos_token_id,
                    )

                generated_ids = outputs[0][inputs['input_ids'].shape[1]:]
                response = tokenizer.decode(generated_ids, skip_special_tokens=True)

                pred_answer = extract_answer_from_response(response)

                pred_norm = normalize_answer(pred_answer)
                expected_norm = normalize_answer(str(sample['raw_answer']))

                is_correct = (pred_norm == expected_norm)
                if is_correct:
                    correct += 1
                total += 1

                if len(examples) < num_examples:
                    examples.append({
                        'question': question,
                        'expected_answer': expected_answer,
                        'answer_type': sample['answer_type'],
                        'predicted': response.strip()[:200],
                        'is_correct': is_correct,
                    })

            except Exception as e:
                logger.warning(f"Generation error: {e}")
                total += 1

    accuracy = correct / total if total > 0 else 0.0

    return {
        'accuracy': accuracy,
        'correct': correct,
        'total': total,
        'examples': examples,
    }


def save_checkpoint(
    model,
    tokenizer,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    config: TrainingConfig,
    output_dir: str,
    name: str,
    global_step: int,
    epoch: int,
):
    """Save a training checkpoint."""
    checkpoint_dir = os.path.join(output_dir, f'checkpoint-{name}')
    os.makedirs(checkpoint_dir, exist_ok=True)

    # Save model
    model_to_save = model.module if hasattr(model, 'module') else model
    model_to_save.save_pretrained(checkpoint_dir)
    tokenizer.save_pretrained(checkpoint_dir)

    # Save training state
    training_state = {
        'optimizer': optimizer.state_dict(),
        'scheduler': scheduler.state_dict(),
        'global_step': global_step,
        'epoch': epoch,
        'config': vars(config),
    }
    torch.save(training_state, os.path.join(checkpoint_dir, 'training_state.bin'))

    logger.info(f"Checkpoint saved to {checkpoint_dir}")


# ============================================================================
# Main Training Function
# ============================================================================

def train(config: TrainingConfig):
    """Main training function."""
    # Setup distributed training
    rank, local_rank, world_size = setup_distributed()
    is_main = is_main_process(rank)

    if is_main:
        logger.info("=" * 60)
        logger.info("Starting TAT-QA Fine-tuning")
        logger.info(f"Distributed: {world_size} GPUs")
        logger.info(f"LLM: {config.llm_path}")
        logger.info(f"Data: {config.data_path}")
        logger.info(f"Output: {config.output_dir}")
        logger.info("=" * 60)

    # Setup device
    device = torch.device(f'cuda:{local_rank}' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(config.seed + rank)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)

    # Create output directory
    if is_main:
        os.makedirs(config.output_dir, exist_ok=True)

    # Sync before proceeding
    if world_size > 1:
        dist.barrier()

    # Initialize metrics logger
    run_name = config.run_name or f"tatqa_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    metrics_logger = None
    if is_main:
        metrics_logger = MetricsLogger(log_dir=config.output_dir, run_name=run_name)
        metrics_logger.save_config(vars(config))

    # Load tokenizer
    if is_main:
        logger.info(f"Loading tokenizer from {config.llm_path}")

    # Check if loading from local path
    is_local_path = os.path.exists(config.llm_path)

    tokenizer = AutoTokenizer.from_pretrained(
        config.llm_path,
        trust_remote_code=True,
        local_files_only=is_local_path,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # Load model
    if is_main:
        logger.info(f"Loading model from {config.llm_path}")
        if is_local_path:
            logger.info("  (detected as local path)")

    model_kwargs = {
        "trust_remote_code": True,
        "torch_dtype": torch.bfloat16 if config.mixed_precision == 'bf16' else torch.float16,
        "local_files_only": is_local_path,
    }

    if config.use_4bit:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        model_kwargs["quantization_config"] = bnb_config

    model = AutoModelForCausalLM.from_pretrained(
        config.llm_path,
        **model_kwargs,
    )

    # Load Phase 2 LoRA adapter if provided
    if config.adapter_path:
        from peft import PeftModel
        if is_main:
            logger.info(f"Loading LoRA adapter from {config.adapter_path}")
        model = PeftModel.from_pretrained(model, config.adapter_path)
        model = model.merge_and_unload()
        if is_main:
            logger.info("LoRA adapter merged into base model")

    # Enable gradient checkpointing
    if config.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        if is_main:
            logger.info("Gradient checkpointing enabled")

    # Setup LoRA if requested
    if config.use_lora:
        try:
            from peft import LoraConfig, get_peft_model, TaskType

            lora_config = LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                r=config.lora_r,
                lora_alpha=config.lora_alpha,
                lora_dropout=config.lora_dropout,
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            )
            model = get_peft_model(model, lora_config)
            if is_main:
                logger.info("LoRA enabled")
                model.print_trainable_parameters()
        except ImportError:
            logger.warning("peft not installed, skipping LoRA")

    model = model.to(device)

    # Wrap with DDP for distributed training
    if world_size > 1:
        model = DDP(
            model,
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=False,
        )
        if is_main:
            logger.info("Model wrapped with DistributedDataParallel")

    # Load data (train split only as requested)
    if is_main:
        logger.info("Loading TAT-QA training data...")

    train_data = load_tatqa_data(
        config.data_path,
        split="train",
    )

    # Create dataset
    full_dataset = TATQADataset(
        data=train_data,
        tokenizer=tokenizer,
        max_seq_length=config.max_seq_length,
    )

    # Split into train/val
    val_size = int(len(full_dataset) * config.val_split_ratio)
    train_size = len(full_dataset) - val_size
    train_dataset, val_dataset = random_split(
        full_dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(config.seed),
    )

    # Load test data (dev split)
    if is_main:
        logger.info("Loading TAT-QA test data (dev split)...")

    try:
        test_data = load_tatqa_data(
            config.data_path,
            split="dev",
        )
        test_dataset = TATQADataset(
            data=test_data,
            tokenizer=tokenizer,
            max_seq_length=config.max_seq_length,
        )
        has_test_data = True
        if is_main:
            logger.info(f"Test samples: {len(test_dataset)}")
    except Exception as e:
        if is_main:
            logger.warning(f"Could not load test data: {e}")
        test_dataset = None
        has_test_data = False

    if is_main:
        logger.info(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")

    # Create dataloaders
    train_sampler = DistributedSampler(
        train_dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=True,
        seed=config.seed,
    ) if world_size > 1 else None

    val_sampler = DistributedSampler(
        val_dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=False,
    ) if world_size > 1 else None

    _dl_kwargs = {}
    if config.num_workers > 0:
        _dl_kwargs['persistent_workers'] = True
        _dl_kwargs['prefetch_factor'] = 4

    train_dataloader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=config.num_workers,
        pin_memory=True,
        drop_last=True,
        **_dl_kwargs,
    )
    val_dataloader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        sampler=val_sampler,
        num_workers=config.num_workers,
        pin_memory=True,
        **_dl_kwargs,
    )

    # Create test dataloader if test data is available
    test_dataloader = None
    if has_test_data and test_dataset is not None:
        test_sampler = DistributedSampler(
            test_dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=False,
        ) if world_size > 1 else None

        test_dataloader = DataLoader(
            test_dataset,
            batch_size=config.batch_size,
            shuffle=False,
            sampler=test_sampler,
            num_workers=config.num_workers,
            pin_memory=True,
        )

    # Setup optimizer (fresh optimizer - learning rate reset)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    # Setup scheduler (fresh scheduler - warmup from step 0)
    num_training_steps = (len(train_dataloader) * config.epochs) // config.gradient_accumulation_steps
    num_warmup_steps = int(num_training_steps * config.warmup_ratio)

    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=num_warmup_steps,
        num_training_steps=num_training_steps,
    )

    if is_main:
        logger.info("=" * 60)
        logger.info("Learning Rate Reset for New Task")
        logger.info(f"  Initial learning rate: {config.learning_rate}")
        logger.info(f"  Warmup steps: {num_warmup_steps} (starting from 0)")
        logger.info(f"  Total training steps: {num_training_steps}")
        logger.info("=" * 60)
        effective_batch = config.batch_size * config.gradient_accumulation_steps * world_size
        logger.info(f"Effective batch size: {config.batch_size} x {config.gradient_accumulation_steps} x {world_size} = {effective_batch}")

    # Mixed precision scaler
    scaler = torch.cuda.amp.GradScaler(enabled=(config.mixed_precision == 'fp16'))

    # Training loop
    global_step = 0
    best_val_loss = float('inf')

    for epoch in range(config.epochs):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)

        avg_loss, global_step = train_epoch(
            model=model,
            dataloader=train_dataloader,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            config=config,
            epoch=epoch,
            global_step=global_step,
            device=device,
            metrics_logger=metrics_logger,
        )

        if is_main:
            logger.info(f"Epoch {epoch + 1} finished. Average loss: {avg_loss:.4f}")

        # Evaluate on validation set
        eval_metrics = evaluate(model, val_dataloader, config, device)
        eval_loss = eval_metrics['eval_loss']

        # Evaluate on test set (loss)
        test_loss = None
        test_accuracy = None
        test_gen_results = None
        if test_dataloader is not None:
            test_metrics = evaluate(model, test_dataloader, config, device)
            test_loss = test_metrics['eval_loss']

        # Evaluate on test set with generation (accuracy + examples)
        if has_test_data and test_data is not None and is_main:
            logger.info("Running generation-based test evaluation...")
            model_for_gen = model.module if hasattr(model, 'module') else model
            test_gen_results = evaluate_test_with_generation(
                model=model_for_gen,
                test_data=test_data,
                tokenizer=tokenizer,
                config=config,
                device=device,
                max_samples=100,
                num_examples=5,
            )
            test_accuracy = test_gen_results['accuracy']

        if is_main:
            logger.info(f"Epoch {epoch + 1} validation loss: {eval_loss:.4f}")
            if test_loss is not None:
                logger.info(f"Epoch {epoch + 1} test loss: {test_loss:.4f}")
            if test_accuracy is not None:
                logger.info(f"Epoch {epoch + 1} test accuracy: {test_accuracy:.4f} ({test_gen_results['correct']}/{test_gen_results['total']})")

            if metrics_logger:
                metrics_logger.log_eval(global_step=global_step, epoch=epoch + 1, eval_loss=eval_loss)
                if test_loss is not None or test_accuracy is not None:
                    metrics_logger.log_test(global_step=global_step, epoch=epoch + 1, test_loss=test_loss, accuracy=test_accuracy)
                if test_gen_results is not None:
                    metrics_logger.log_test_examples(
                        epoch=epoch + 1,
                        examples=test_gen_results['examples'],
                        accuracy=test_gen_results['accuracy'],
                        correct=test_gen_results['correct'],
                        total=test_gen_results['total'],
                    )
                metrics_logger.log_epoch(epoch=epoch + 1, train_loss=avg_loss, eval_loss=eval_loss, test_loss=test_loss)

            # Save best model
            if eval_loss < best_val_loss:
                best_val_loss = eval_loss
                save_checkpoint(model, tokenizer, optimizer, scheduler, config, config.output_dir, 'best', global_step, epoch)

            # Save epoch checkpoint
            save_checkpoint(model, tokenizer, optimizer, scheduler, config, config.output_dir, f'epoch{epoch+1}', global_step, epoch)

        # Sync all processes
        if world_size > 1:
            dist.barrier()

    # Save final model
    if is_main:
        save_checkpoint(model, tokenizer, optimizer, scheduler, config, config.output_dir, 'final', global_step, epoch)

        if metrics_logger:
            metrics_logger.finalize()

        logger.info(f"Training complete. Model saved to {config.output_dir}")

    # Cleanup
    cleanup_distributed()


# ============================================================================
# Main Entry Point
# ============================================================================

def parse_args() -> TrainingConfig:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Fine-tune LLM on TAT-QA dataset"
    )

    # Model paths
    parser.add_argument('--llm_path', type=str, default='llm-jp/llm-jp-4-8b',
                        help="Path or HuggingFace ID of the LLM")
    parser.add_argument('--adapter_path', type=str, default=None,
                        help="Path to LoRA adapter from Phase 2 (merged into base model before training)")

    # Data paths
    parser.add_argument('--data_path', type=str, default='./dataset',
                        help="Path to TAT-QA data directory")

    # Output
    parser.add_argument('--output_dir', type=str, default='./outputs/tatqa')

    # Training hyperparameters
    parser.add_argument('--batch_size', type=int, default=2)
    parser.add_argument('--gradient_accumulation_steps', type=int, default=8)
    parser.add_argument('--gradient_checkpointing', action='store_true', default=False)
    parser.add_argument('--no_gradient_checkpointing', dest='gradient_checkpointing', action='store_false')
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--learning_rate', type=float, default=5e-6)
    parser.add_argument('--warmup_ratio', type=float, default=0.03)
    parser.add_argument('--weight_decay', type=float, default=0.01)
    parser.add_argument('--max_grad_norm', type=float, default=1.0)

    # Model configuration
    parser.add_argument('--max_seq_length', type=int, default=2048)

    # Mixed precision
    parser.add_argument('--mixed_precision', type=str, default='bf16',
                        choices=['fp32', 'fp16', 'bf16'])

    # LoRA
    parser.add_argument('--use_lora', action='store_true', default=True)
    parser.add_argument('--no_lora', dest='use_lora', action='store_false',
                        help='Disable LoRA for full fine-tuning')
    parser.add_argument('--lora_r', type=int, default=16)
    parser.add_argument('--lora_alpha', type=int, default=32)
    parser.add_argument('--lora_dropout', type=float, default=0.05)

    # Quantization
    parser.add_argument('--use_4bit', action='store_true', default=False)

    # Run name
    parser.add_argument('--run_name', type=str, default=None)

    # Checkpointing
    parser.add_argument('--save_steps', type=int, default=500)
    parser.add_argument('--eval_steps', type=int, default=250)
    parser.add_argument('--logging_steps', type=int, default=10)
    parser.add_argument('--save_total_limit', type=int, default=3)

    # Misc
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--val_split_ratio', type=float, default=0.05)

    args = parser.parse_args()

    return TrainingConfig(**vars(args))


def main():
    """Main entry point."""
    config = parse_args()

    logger.info("=" * 60)
    logger.info("TAT-QA Fine-tuning")
    logger.info(f"LLM: {config.llm_path}")
    logger.info(f"Data: {config.data_path}")
    logger.info(f"Output: {config.output_dir}")
    logger.info("=" * 60)

    train(config)

    logger.info("Done!")


if __name__ == '__main__':
    main()
