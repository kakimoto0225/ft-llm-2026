#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
train_domain_qa.py

Fine-tuning script for domain-specific QA with PDF input.
This is the final stage of Phase 3, training on financial document QA.

Architecture:
    LLaVA-OneVision + (SigLIP-v2 + MLP)
    - Uses the model trained in Phase 1 as the base
    - Fine-tunes on domain-specific financial QA data

Training Data:
    - QA pairs generated from financial PDFs (CAO, FSA, MOF documents)
    - Each sample includes the PDF page image and Q&A pairs

Usage:
    python train_domain_qa.py \\
        --llm_path ./outputs/phase1/stage1-2/checkpoint-final \\
        --vision_tower google/siglip2-giant-opt-patch16-384 \\
        --qa_data_dir ./prepared_data/domain_qa \\
        --pdf_dir ./pdf_downloads/specified_pdfs \\
        --output_dir ./outputs/phase3/domain_qa

    # With distributed training
    torchrun --nproc_per_node=8 train_domain_qa.py --llm_path ...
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
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Dataset, DataLoader, random_split, Subset
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm
from PIL import Image

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    AutoImageProcessor,
    get_cosine_schedule_with_warmup,
)

try:
    import fitz  # PyMuPDF
    PYMUPDF_AVAILABLE = True
except ImportError:
    PYMUPDF_AVAILABLE = False

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(name)s - %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)

# ── CUDA Performance Tuning ─────────────────────────────────────────────────
# TF32: safe precision mode on Ampere/Hopper GPUs, ~15% faster matmuls
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.set_float32_matmul_precision('high')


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
# Metrics Logger
# ============================================================================

class MetricsLogger:
    """Local metrics logger with CSV output and plotting."""

    def __init__(self, log_dir: str, run_name: str):
        self.log_dir = Path(log_dir)
        self.run_name = run_name

        self.metrics_dir = self.log_dir / "metrics"
        self.plots_dir = self.log_dir / "plots"
        self.eval_dir = self.log_dir / "eval_outputs"
        self.metrics_dir.mkdir(parents=True, exist_ok=True)
        self.plots_dir.mkdir(parents=True, exist_ok=True)
        self.eval_dir.mkdir(parents=True, exist_ok=True)

        self.train_csv = self.metrics_dir / f"{run_name}_train.csv"
        self.eval_csv = self.metrics_dir / f"{run_name}_eval.csv"
        self.test_csv = self.eval_dir / f"{run_name}_test_eval.csv"
        self.test_metrics_csv = self.metrics_dir / f"{run_name}_test_metrics.csv"
        self.epoch_csv = self.metrics_dir / f"{run_name}_epoch_metrics.csv"

        self._init_csv(self.train_csv, ["step", "epoch", "loss", "avg_loss", "lr", "timestamp"])
        self._init_csv(self.eval_csv, ["step", "epoch", "val_loss", "timestamp"])
        self._init_csv(self.test_csv, ["step", "question", "model_response", "correct_answer"])
        self._init_csv(self.test_metrics_csv, ["global_step", "epoch", "test_loss", "accuracy", "timestamp"])
        self._init_csv(self.epoch_csv, ["epoch", "train_loss", "eval_loss", "test_loss", "timestamp"])

        self.train_metrics = []
        self.eval_metrics = []
        self.test_metrics = []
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

    def log_epoch(self, epoch: int, train_loss: float, val_loss: float, test_loss: float = None):
        timestamp = datetime.now().isoformat()
        with open(self.epoch_csv, 'a', newline='', encoding='utf-8') as f:
            csv.writer(f).writerow([epoch, train_loss, val_loss, test_loss if test_loss is not None else "", timestamp])
        self.epoch_metrics.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "test_loss": test_loss})

    def log_test(self, global_step: int, epoch: int, test_loss: float = None, accuracy: float = None):
        """Log aggregate test metrics per epoch/step."""
        timestamp = datetime.now().isoformat()
        with open(self.test_metrics_csv, 'a', newline='', encoding='utf-8') as f:
            csv.writer(f).writerow([global_step, epoch, test_loss if test_loss is not None else "", accuracy if accuracy is not None else "", timestamp])
        self.test_metrics.append({"global_step": global_step, "epoch": epoch, "test_loss": test_loss, "accuracy": accuracy})

    def log_test_eval(self, step: int, question: str, response: str, answer: str):
        with open(self.test_csv, 'a', newline='', encoding='utf-8') as f:
            q = question.replace('\n', ' ').replace('\r', '')
            r = response.replace('\n', ' ').replace('\r', '')
            a = answer.replace('\n', ' ').replace('\r', '')
            csv.writer(f).writerow([step, q, r, a])

    def log_test_examples(self, epoch: int, examples: List[Dict], accuracy: float, correct: int, total: int):
        """Save test generation examples to a text file per epoch."""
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
                f.write(f"Expected Answer: {ex.get('expected_answer', 'N/A')}\n")
                f.write(f"Predicted: {ex.get('predicted', 'N/A')}\n")
                f.write(f"Correct: {'Yes' if ex.get('is_correct') else 'No'}\n\n")
        logger.info(f"Test examples saved to: {examples_path}")

    def save_test_json(self, step: int, evals: List[Dict]):
        with open(self.eval_dir / f"{self.run_name}_step{step}.json", 'w', encoding='utf-8') as f:
            json.dump({"step": step, "evaluations": evals}, f, indent=2, ensure_ascii=False)

    def save_config(self, config: dict):
        """Save training configuration to JSON."""
        config_path = self.metrics_dir / f"{self.run_name}_config.json"
        with open(config_path, 'w', encoding='utf-8') as f:
            json.dump(config, f, indent=2, default=str)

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
                summary["best_val_loss"] = min(m["val_loss"] for m in self.epoch_metrics)
            with open(self.metrics_dir / f"{self.run_name}_summary.json", 'w') as f:
                json.dump(summary, f, indent=2)
            logger.info(f"Training summary: {summary}")


# ============================================================================
# Domain-Specific QA Dataset
# ============================================================================

class DomainQADataset(Dataset):
    """
    Dataset for domain-specific financial QA with PDF image input.

    Each sample includes:
    - PDF page image
    - Question about the page content
    - Answer
    """

    def __init__(
        self,
        qa_data_dir: str,
        pdf_dir: str,
        tokenizer,
        image_processor,
        max_seq_length: int = 2048,
        dpi: int = 150,
    ):
        self.qa_data_dir = Path(qa_data_dir)
        self.pdf_dir = Path(pdf_dir)
        self.tokenizer = tokenizer
        self.image_processor = image_processor
        self.max_seq_length = max_seq_length
        self.text_max_length = max(256, max_seq_length - 730 + 1)
        self.dpi = dpi

        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
            tokenizer.pad_token_id = tokenizer.eos_token_id

        self.samples = self._load_samples()
        logger.info(f"Loaded {len(self.samples)} domain QA samples")

    def _load_samples(self) -> List[Dict[str, Any]]:
        samples = []

        if not self.qa_data_dir.exists():
            logger.warning(f"QA data directory not found: {self.qa_data_dir}")
            return samples

        for json_file in self.qa_data_dir.rglob("*.json"):
            if json_file.name == 'summary.json':
                continue

            try:
                with open(json_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)

                source_pdf = data.get('source_pdf', '')
                page_num = data.get('page_num', 1)
                qa_pairs = data.get('qa_pairs', [])

                pdf_path = self._find_pdf(source_pdf)
                if not pdf_path:
                    continue

                for pair in qa_pairs:
                    # Handle different QA formats
                    if isinstance(pair, dict):
                        # De-Dr format
                        for qa_type in ['de', 'dr', 'question']:
                            qa = pair.get(qa_type, {})
                            if isinstance(qa, dict):
                                q = qa.get('question', '')
                                a = qa.get('answer', '')
                            else:
                                continue

                            if q and a:
                                samples.append({
                                    'pdf_path': str(pdf_path),
                                    'page_num': page_num,
                                    'question': q,
                                    'answer': a,
                                })

                        # Direct question/answer format
                        if pair.get('question') and pair.get('answer'):
                            if not isinstance(pair.get('question'), dict):
                                samples.append({
                                    'pdf_path': str(pdf_path),
                                    'page_num': page_num,
                                    'question': pair['question'],
                                    'answer': pair['answer'],
                                })

            except Exception as e:
                logger.warning(f"Error loading {json_file}: {e}")

        return samples

    def _find_pdf(self, pdf_name: str) -> Optional[Path]:
        if not pdf_name:
            return None

        direct = self.pdf_dir / pdf_name
        if direct.exists():
            return direct

        for pdf in self.pdf_dir.rglob(pdf_name):
            return pdf

        stem = Path(pdf_name).stem
        for pdf in self.pdf_dir.rglob(f"*{stem}*.pdf"):
            return pdf

        return None

    def _render_page(self, pdf_path: str, page_num: int) -> Optional[Image.Image]:
        if not PYMUPDF_AVAILABLE:
            return None

        try:
            with fitz.open(pdf_path) as doc:
                if page_num < 1 or page_num > len(doc):
                    return None

                page = doc[page_num - 1]
                mat = fitz.Matrix(self.dpi / 72, self.dpi / 72)
                pix = page.get_pixmap(matrix=mat)
                return Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        except Exception as e:
            logger.warning(f"Error rendering {pdf_path} page {page_num}: {e}")
            return None

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.samples[idx]

        image = self._render_page(sample['pdf_path'], sample['page_num'])
        if image is None:
            image = Image.new('RGB', (384, 384), (255, 255, 255))

        # Process image: single crop, no AnyRes (same as Phase 1 Stage 1-1)
        result = self.image_processor(image, return_tensors='pt')
        if isinstance(result, torch.Tensor):
            pixel_values = result
        else:
            pixel_values = result['pixel_values']
            if pixel_values.shape[0] == 1:
                pixel_values = pixel_values.squeeze(0)  # [1, C, H, W] → [C, H, W]

        # Build conversation (llm-jp-4 chat template)
        question = sample['question']
        answer = sample['answer']

        system_prefix = "以下は、タスクを説明する指示です。要求を適切に満たす応答を書きなさい。"
        task_desc = "あなたは金融文書分析アシスタントです。文書画像についての質問に正確に回答してください。"
        full_text = f"{system_prefix}\n\n### 指示:\n{task_desc}\n<image>\n{question}\n\n### 応答:\n{answer}{self.tokenizer.eos_token}"

        # Tokenize
        tokenized = self.tokenizer(
            full_text,
            max_length=self.text_max_length,
            truncation=True,
            padding=False,
            return_tensors='pt',
        )

        input_ids = tokenized['input_ids'].squeeze(0)
        attention_mask = tokenized['attention_mask'].squeeze(0)

        # Create labels (mask prompt, only train on response)
        labels = input_ids.clone()
        prompt = f"{system_prefix}\n\n### 指示:\n{task_desc}\n<image>\n{question}\n\n### 応答:\n"
        prompt_len = len(self.tokenizer.encode(prompt))
        labels[:prompt_len] = -100
        labels[attention_mask == 0] = -100

        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'labels': labels,
            'pixel_values': pixel_values,  # [C, H, W] — single image, no crops
        }


# ============================================================================
# HuggingFace Domain QA Dataset (pre-rendered images)
# ============================================================================

class HFDomainQADataset(Dataset):
    """
    Dataset for domain-specific financial QA loaded directly from HuggingFace.

    Uses the Yana/ft-llm-2026-domain-specific-qa dataset which contains
    pre-rendered PDF page images, eliminating the need for local PDF files.

    Columns: image, question, answer, question_type, difficulty, reasoning,
             explanation, source_pdf, page_num, qa_index, relevance_score,
             model, subfolder
    """

    # Number of vision tokens per image (SigLIP2: (384/14)^2 = 729 patches)
    NUM_IMAGE_TOKENS = 729

    def __init__(
        self,
        hf_dataset_id: str,
        tokenizer,
        image_processor,
        max_seq_length: int = 2048,
    ):
        self.tokenizer = tokenizer
        self.image_processor = image_processor
        self.max_seq_length = max_seq_length
        # Reserve space for image tokens: <image> (1 token) gets replaced by NUM_IMAGE_TOKENS
        # Net addition = NUM_IMAGE_TOKENS - 1
        self.text_max_length = max(256, max_seq_length - self.NUM_IMAGE_TOKENS + 1)

        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
            tokenizer.pad_token_id = tokenizer.eos_token_id

        from datasets import load_dataset
        logger.info(f"Loading HuggingFace dataset: {hf_dataset_id}")
        self.hf_dataset = load_dataset(hf_dataset_id, split="train")
        logger.info(f"Loaded {len(self.hf_dataset)} samples from HuggingFace")

    def __len__(self) -> int:
        return len(self.hf_dataset)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.hf_dataset[idx]

        # Get image from HF dataset (already a PIL Image)
        image = sample.get('image')
        if image is None:
            image = Image.new('RGB', (384, 384), (255, 255, 255))
        elif not isinstance(image, Image.Image):
            image = Image.new('RGB', (384, 384), (255, 255, 255))

        # Ensure RGB
        if image.mode != 'RGB':
            image = image.convert('RGB')

        # Process image: single crop, no AnyRes (same as Phase 1 Stage 1-1)
        result = self.image_processor(image, return_tensors='pt')
        if isinstance(result, torch.Tensor):
            pixel_values = result
        else:
            pixel_values = result['pixel_values']
            if pixel_values.shape[0] == 1:
                pixel_values = pixel_values.squeeze(0)  # [1, C, H, W] → [C, H, W]

        # Build conversation (llm-jp-4 chat template)
        question = sample['question']
        answer = sample['answer']

        system_prefix = "以下は、タスクを説明する指示です。要求を適切に満たす応答を書きなさい。"
        task_desc = "あなたは金融文書分析アシスタントです。文書画像についての質問に正確に回答してください。"
        full_text = f"{system_prefix}\n\n### 指示:\n{task_desc}\n<image>\n{question}\n\n### 応答:\n{answer}{self.tokenizer.eos_token}"

        # Tokenize
        tokenized = self.tokenizer(
            full_text,
            max_length=self.text_max_length,
            truncation=True,
            padding=False,
            return_tensors='pt',
        )

        input_ids = tokenized['input_ids'].squeeze(0)
        attention_mask = tokenized['attention_mask'].squeeze(0)

        # Create labels (mask prompt, only train on response)
        labels = input_ids.clone()
        prompt = f"{system_prefix}\n\n### 指示:\n{task_desc}\n<image>\n{question}\n\n### 応答:\n"
        prompt_len = len(self.tokenizer.encode(prompt))
        labels[:prompt_len] = -100
        labels[attention_mask == 0] = -100

        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'labels': labels,
            'pixel_values': pixel_values,  # [C, H, W] — single image, no crops
        }


# ============================================================================
# Configuration
# ============================================================================

@dataclass
class TrainingConfig:
    """Training configuration for domain-specific QA."""

    llm_path: str = field(default="./outputs/phase1/stage1-2/checkpoint-final")
    adapter_path: Optional[str] = field(default=None,
        metadata={"help": "Path to Phase 2 LoRA adapter (merged into base model before training)"})
    vision_tower: str = field(default="google/siglip2-so400m-patch14-384")

    qa_data_dir: str = field(default="./prepared_data/domain_qa")
    pdf_dir: str = field(default="./pdf_downloads/specified_pdfs")

    use_huggingface: bool = field(default=False,
        metadata={"help": "Load domain QA dataset from HuggingFace instead of local PDF files"})
    hf_dataset: str = field(default="Yana/ft-llm-2026-domain-specific-qa",
        metadata={"help": "HuggingFace dataset ID for domain QA (used with --use_huggingface)"})

    output_dir: str = field(default="./outputs/phase3/domain_qa")

    batch_size: int = field(default=2)
    gradient_accumulation_steps: int = field(default=8)
    gradient_checkpointing: bool = field(default=True)
    epochs: int = field(default=3)
    learning_rate: float = field(default=5e-6)
    warmup_ratio: float = field(default=0.03)
    weight_decay: float = field(default=0.01)
    max_grad_norm: float = field(default=1.0)

    max_seq_length: int = field(default=2048)
    mixed_precision: str = field(default="bf16")

    use_lora: bool = field(default=True)
    lora_r: int = field(default=16)
    lora_alpha: int = field(default=32)
    lora_dropout: float = field(default=0.05)

    run_name: Optional[str] = field(default=None)
    save_steps: int = field(default=500)
    eval_steps: int = field(default=250)
    test_eval_steps: int = field(default=500)
    logging_steps: int = field(default=10)
    num_test_samples: int = field(default=10)

    seed: int = field(default=42)
    num_workers: int = field(default=4)
    val_split_ratio: float = field(default=0.1)
    dpi: int = field(default=150)


# ============================================================================
# Training Functions
# ============================================================================

def collate_fn_domain_qa(batch):
    """Custom collate with dynamic padding. No AnyRes — single image per sample [C, H, W]."""
    max_len = max(b['input_ids'].shape[0] for b in batch)
    pad_token_id = 0

    input_ids_list, attention_mask_list, labels_list = [], [], []
    for b in batch:
        seq_len = b['input_ids'].shape[0]
        pad_len = max_len - seq_len
        if pad_len > 0:
            input_ids_list.append(F.pad(b['input_ids'], (0, pad_len), value=pad_token_id))
            attention_mask_list.append(F.pad(b['attention_mask'], (0, pad_len), value=0))
            labels_list.append(F.pad(b['labels'], (0, pad_len), value=-100))
        else:
            input_ids_list.append(b['input_ids'])
            attention_mask_list.append(b['attention_mask'])
            labels_list.append(b['labels'])

    return {
        'input_ids': torch.stack(input_ids_list),
        'attention_mask': torch.stack(attention_mask_list),
        'labels': torch.stack(labels_list),
        'pixel_values': torch.stack([b['pixel_values'] for b in batch]),  # [B, C, H, W]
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
    metrics_logger: Optional[MetricsLogger] = None,
) -> Tuple[float, int]:
    """Train for one epoch."""
    model.train()
    total_loss = 0.0
    num_batches = 0

    progress_bar = tqdm(dataloader, desc=f"Epoch {epoch + 1}")
    optimizer.zero_grad(set_to_none=True)

    _amp_dtype = torch.bfloat16 if config.mixed_precision == 'bf16' else torch.float16
    _amp_enabled = config.mixed_precision != 'fp32'

    for step, batch in enumerate(progress_bar):
        input_ids = batch['input_ids'].to(device, non_blocking=True)
        attention_mask = batch['attention_mask'].to(device, non_blocking=True)
        labels = batch['labels'].to(device, non_blocking=True)
        pixel_values = batch['pixel_values'].to(device, non_blocking=True)  # [B, C, H, W]

        with torch.amp.autocast('cuda', enabled=_amp_enabled, dtype=_amp_dtype):
            # No AnyRes: image_sizes=None, num_image_patches=None → encode_images() path
            try:
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                    pixel_values=pixel_values,
                )
            except TypeError:
                # Fallback for text-only models
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )

            loss = (outputs['loss'] if isinstance(outputs, dict) else outputs.loss) / config.gradient_accumulation_steps

        scaler.scale(loss).backward()
        # Accumulate loss on GPU to avoid sync; only call .item() at logging steps
        total_loss += loss.detach() * config.gradient_accumulation_steps
        num_batches += 1

        if (step + 1) % config.gradient_accumulation_steps == 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1

            if global_step % config.logging_steps == 0:
                lr = scheduler.get_last_lr()[0]
                avg = (total_loss / num_batches).item()
                step_loss = loss.item() * config.gradient_accumulation_steps

                progress_bar.set_postfix({'loss': f'{step_loss:.4f}', 'avg': f'{avg:.4f}', 'lr': f'{lr:.2e}'})

                if metrics_logger:
                    metrics_logger.log_train_step(global_step, epoch + step / len(dataloader), step_loss, avg, lr)

    return (total_loss / num_batches).item() if num_batches > 0 else 0, global_step


def evaluate(model, dataloader: DataLoader, config: TrainingConfig, device: torch.device) -> float:
    """Evaluate on validation set."""
    model.eval()
    total_loss = 0.0
    num_batches = 0

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating", leave=False):
            input_ids = batch['input_ids'].to(device, non_blocking=True)
            attention_mask = batch['attention_mask'].to(device, non_blocking=True)
            labels = batch['labels'].to(device, non_blocking=True)
            pixel_values = batch['pixel_values'].to(device, non_blocking=True)  # [B, C, H, W]

            with torch.amp.autocast('cuda',
                enabled=(config.mixed_precision != 'fp32'),
                dtype=torch.bfloat16 if config.mixed_precision == 'bf16' else torch.float16,
            ):
                try:
                    outputs = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        labels=labels,
                        pixel_values=pixel_values,
                    )
                except TypeError:
                    outputs = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        labels=labels,
                    )

            loss = outputs['loss'] if isinstance(outputs, dict) else outputs.loss
            total_loss += loss.item()
            num_batches += 1

    return total_loss / num_batches if num_batches > 0 else 0


def normalize_answer_domain(answer: str) -> str:
    """Normalize answer for comparison in domain QA context."""
    answer = str(answer).strip()
    answer = answer.rstrip('。.、,')
    answer = ' '.join(answer.split())
    answer = answer.lower()
    return answer


def evaluate_test_with_generation(
    model,
    test_raw_samples: List[Dict[str, Any]],
    tokenizer,
    image_processor,
    config: 'TrainingConfig',
    device: torch.device,
    max_samples: int = 50,
    num_examples: int = 5,
) -> Dict[str, Any]:
    """
    Evaluate test set with generation for VLM domain QA.

    Handles both JapaneseVLM (with pixel_values+prompt generate) and
    CausalLM fallback (text-only generate).

    Args:
        model: The model to evaluate (unwrapped from DDP/LoRA)
        test_raw_samples: Raw sample dicts with pdf_path, page_num, question, answer
        tokenizer: Tokenizer
        image_processor: Image processor for preprocessing
        config: Training config
        device: Device to use
        max_samples: Maximum samples to evaluate
        num_examples: Number of examples to collect

    Returns:
        Dict with accuracy, correct, total, examples
    """
    model.eval()

    correct = 0
    total = 0
    examples = []

    eval_data = test_raw_samples[:max_samples]

    is_vlm = hasattr(model, 'encode_images')

    system_prefix = "以下は、タスクを説明する指示です。要求を適切に満たす応答を書きなさい。"
    task_desc = "あなたは金融文書分析アシスタントです。文書画像についての質問に正確に回答してください。"

    with torch.no_grad():
        for sample in tqdm(eval_data, desc="Test Evaluation (Generation)", leave=False):
            question = sample['question']
            expected_answer = sample['answer']

            # Get image: from HF dataset (PIL Image) or render from PDF
            image = None
            if isinstance(sample.get('image'), Image.Image):
                image = sample['image']
            elif PYMUPDF_AVAILABLE and 'pdf_path' in sample:
                try:
                    with fitz.open(sample['pdf_path']) as doc:
                        page_num = sample['page_num']
                        if 1 <= page_num <= len(doc):
                            page = doc[page_num - 1]
                            mat = fitz.Matrix(config.dpi / 72, config.dpi / 72)
                            pix = page.get_pixmap(matrix=mat)
                            image = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                except Exception as e:
                    logger.warning(f"Error rendering page for test eval: {e}")

            if image is None:
                image = Image.new('RGB', (384, 384), (255, 255, 255))

            try:
                if is_vlm:
                    # VLM: use custom generate(pixel_values, prompt)
                    pixel_values = image_processor(image, return_tensors='pt')['pixel_values'].to(device)
                    prompt = f"{task_desc}\n{question}"

                    response = model.generate(
                        pixel_values=pixel_values,
                        prompt=prompt,
                        max_new_tokens=256,
                        do_sample=False,
                    )
                else:
                    # CausalLM fallback: text-only generation
                    prompt = f"{system_prefix}\n\n### 指示:\n{task_desc}\n{question}\n\n### 応答:\n"
                    inputs = tokenizer(
                        prompt,
                        return_tensors='pt',
                        truncation=True,
                        max_length=config.max_seq_length - 256,
                    ).to(device)

                    with torch.cuda.amp.autocast(
                        enabled=(config.mixed_precision != 'fp32'),
                        dtype=torch.bfloat16 if config.mixed_precision == 'bf16' else torch.float16,
                    ):
                        outputs = model.generate(
                            **inputs,
                            max_new_tokens=256,
                            do_sample=False,
                            pad_token_id=tokenizer.pad_token_id,
                            eos_token_id=tokenizer.eos_token_id,
                        )

                    generated_ids = outputs[0][inputs['input_ids'].shape[1]:]
                    response = tokenizer.decode(generated_ids, skip_special_tokens=True)

                # Normalize and compare
                pred_norm = normalize_answer_domain(response)
                expected_norm = normalize_answer_domain(expected_answer)

                is_correct = (pred_norm == expected_norm) or (expected_norm in pred_norm)
                if is_correct:
                    correct += 1
                total += 1

                if len(examples) < num_examples:
                    examples.append({
                        'question': question,
                        'expected_answer': expected_answer,
                        'predicted': response.strip()[:300],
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
        logger.info("Domain-Specific QA Training (Phase 3)")
        logger.info(f"Distributed: {world_size} GPUs")
        logger.info(f"Model: {config.llm_path}")
        logger.info(f"QA Data: {config.qa_data_dir}")
        logger.info(f"PDF Dir: {config.pdf_dir}")
        logger.info("=" * 60)

    device = torch.device(f'cuda:{local_rank}' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(config.seed + rank)

    if is_main:
        os.makedirs(config.output_dir, exist_ok=True)

    if world_size > 1:
        dist.barrier()

    run_name = config.run_name or f"domain_qa_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    metrics_logger = MetricsLogger(log_dir=config.output_dir, run_name=run_name) if is_main else None
    if metrics_logger:
        metrics_logger.save_config(vars(config))

    # Load tokenizer
    # Check if loading from local path
    is_local_path = os.path.exists(config.llm_path)
    if is_local_path:
        logger.info(f"Loading tokenizer from {config.llm_path} (local path)")
    else:
        logger.info(f"Loading tokenizer from {config.llm_path}")

    tokenizer = AutoTokenizer.from_pretrained(
        config.llm_path,
        trust_remote_code=True,
        local_files_only=is_local_path,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load image processor
    is_local_vision = os.path.exists(config.vision_tower)
    try:
        base_image_processor = AutoImageProcessor.from_pretrained(
            config.vision_tower,
            trust_remote_code=True,
            local_files_only=is_local_vision,
        )
    except Exception as e:
        logger.warning(f"AutoImageProcessor failed: {e}. Using CLIPImageProcessor fallback.")
        from transformers import CLIPImageProcessor
        base_image_processor = CLIPImageProcessor(
            size={"height": 384, "width": 384},
            crop_size={"height": 384, "width": 384},
        )

    # No AnyRes: use base image processor directly (same as Phase 1 Stage 1-1).
    # Each image → single 384x384 crop → 729 vision tokens.
    image_processor = base_image_processor
    if is_main:
        logger.info("Using base image processor (no AnyRes, single 384x384 crop)")

    # Load model
    logger.info(f"Loading model from {config.llm_path}")
    model_kwargs = {
        "trust_remote_code": True,
        "torch_dtype": torch.bfloat16 if config.mixed_precision == 'bf16' else torch.float16,
        "local_files_only": is_local_path,
    }

    # Try loading as VLM first, fallback to causal LM
    try:
        # Check if it's a VLM checkpoint
        if os.path.exists(os.path.join(config.llm_path, 'mm_projector.bin')):
            # Load VLM model
            sys.path.insert(0, str(Path(__file__).parent.parent / 'phase1'))
            from models import JapaneseVLM

            model = JapaneseVLM.from_pretrained(
                model_path=config.llm_path,
                llm_name_or_path=config.llm_path,
                vision_tower_name=config.vision_tower,
                tokenizer=tokenizer,
                freeze_vision_tower=True,
                freeze_llm=False,
                use_anyres=False,
            )
            logger.info("Loaded VLM model")
        else:
            model = AutoModelForCausalLM.from_pretrained(config.llm_path, **model_kwargs)
            logger.info("Loaded causal LM model")
    except Exception as e:
        logger.warning(f"Error loading VLM, falling back to causal LM: {e}")
        model = AutoModelForCausalLM.from_pretrained(config.llm_path, **model_kwargs)

    # Load Phase 2 LoRA adapter if provided
    if config.adapter_path:
        from peft import PeftModel
        if is_main:
            logger.info(f"Loading LoRA adapter from {config.adapter_path}")
        model = PeftModel.from_pretrained(model, config.adapter_path)
        model = model.merge_and_unload()
        if is_main:
            logger.info("LoRA adapter merged into base model")

    if config.gradient_checkpointing:
        if hasattr(model, 'gradient_checkpointing_enable'):
            model.gradient_checkpointing_enable()
        elif hasattr(model, 'llm') and hasattr(model.llm, 'gradient_checkpointing_enable'):
            model.llm.gradient_checkpointing_enable()
            if is_main:
                logger.info("Gradient checkpointing enabled on LLM submodule")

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
            # Apply LoRA to the LLM submodule (not the VLM wrapper)
            # PeftModelForCausalLM requires prepare_inputs_for_generation which
            # JapaneseVLM doesn't have, so we wrap model.llm directly.
            model.llm = get_peft_model(model.llm, lora_config)
            if is_main:
                logger.info("LoRA enabled (applied to model.llm)")
                model.llm.print_trainable_parameters()
        except ImportError:
            logger.warning("peft not installed, skipping LoRA")

    model = model.to(device)

    if world_size > 1:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)

    # Load dataset
    if config.use_huggingface:
        full_dataset = HFDomainQADataset(
            hf_dataset_id=config.hf_dataset,
            tokenizer=tokenizer,
            image_processor=image_processor,
            max_seq_length=config.max_seq_length,
        )
    else:
        full_dataset = DomainQADataset(
            qa_data_dir=config.qa_data_dir,
            pdf_dir=config.pdf_dir,
            tokenizer=tokenizer,
            image_processor=image_processor,
            max_seq_length=config.max_seq_length,
            dpi=config.dpi,
        )

    if len(full_dataset) == 0:
        logger.error("No data found in dataset. Exiting.")
        cleanup_distributed()
        return

    # Extract test samples
    import random
    random.seed(config.seed)
    test_indices = random.sample(range(len(full_dataset)), min(config.num_test_samples, len(full_dataset)))
    train_val_indices = [i for i in range(len(full_dataset)) if i not in test_indices]

    val_size = int(len(train_val_indices) * config.val_split_ratio)
    random.shuffle(train_val_indices)

    train_dataset = Subset(full_dataset, train_val_indices[val_size:])
    val_dataset = Subset(full_dataset, train_val_indices[:val_size])
    if hasattr(full_dataset, 'samples'):
        # Local DomainQADataset
        test_raw_samples = [full_dataset.samples[i] for i in test_indices]
    elif hasattr(full_dataset, 'hf_dataset'):
        # HFDomainQADataset — extract raw dicts from the HF dataset
        test_raw_samples = [full_dataset.hf_dataset[i] for i in test_indices]
    else:
        test_raw_samples = []

    logger.info(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}, Test: {len(test_raw_samples)}")

    # Create dataloaders
    train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True) if world_size > 1 else None
    val_sampler = DistributedSampler(val_dataset, num_replicas=world_size, rank=rank, shuffle=False) if world_size > 1 else None

    _dl_kwargs = {}
    if config.num_workers > 0:
        _dl_kwargs['persistent_workers'] = True
        _dl_kwargs['prefetch_factor'] = 4

    train_loader = DataLoader(
        train_dataset, batch_size=config.batch_size, shuffle=(train_sampler is None),
        sampler=train_sampler, num_workers=config.num_workers, pin_memory=True, drop_last=True,
        collate_fn=collate_fn_domain_qa,
        **_dl_kwargs,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=config.batch_size, shuffle=False,
        sampler=val_sampler, num_workers=config.num_workers, pin_memory=True,
        collate_fn=collate_fn_domain_qa,
        **_dl_kwargs,
    )

    # Optimizer and scheduler (fresh optimizer - learning rate reset)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)

    num_steps = (len(train_loader) * config.epochs) // config.gradient_accumulation_steps
    warmup_steps = int(num_steps * config.warmup_ratio)

    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=num_steps)
    scaler = torch.cuda.amp.GradScaler(enabled=(config.mixed_precision == 'fp16'))

    if is_main:
        logger.info("=" * 60)
        logger.info("Learning Rate Reset for New Task")
        logger.info(f"  Initial learning rate: {config.learning_rate}")
        logger.info(f"  Warmup steps: {warmup_steps} (starting from 0)")
        logger.info(f"  Total training steps: {num_steps}")
        logger.info("=" * 60)
        logger.info(f"Effective batch: {config.batch_size} x {config.gradient_accumulation_steps} x {world_size}")

    # Training loop
    global_step = 0
    best_val_loss = float('inf')

    for epoch in range(config.epochs):
        if train_sampler:
            train_sampler.set_epoch(epoch)

        avg_loss, global_step = train_epoch(
            model, train_loader, optimizer, scheduler, scaler,
            config, epoch, global_step, device, metrics_logger,
        )

        if is_main:
            logger.info(f"Epoch {epoch + 1} loss: {avg_loss:.4f}")

        val_loss = evaluate(model, val_loader, config, device)

        # Generation-based test evaluation
        test_gen_results = None
        if is_main and test_raw_samples:
            logger.info("Running generation-based test evaluation...")
            # Unwrap DDP
            model_for_gen = model.module if hasattr(model, 'module') else model
            # Unwrap PeftModel to access JapaneseVLM's custom generate()
            # (LoRA layers remain injected in the underlying model's linear layers)
            if hasattr(model_for_gen, 'base_model') and hasattr(model_for_gen.base_model, 'model'):
                underlying = model_for_gen.base_model.model
                if hasattr(underlying, 'encode_images'):
                    model_for_gen = underlying

            test_gen_results = evaluate_test_with_generation(
                model=model_for_gen,
                test_raw_samples=test_raw_samples,
                tokenizer=tokenizer,
                image_processor=image_processor,
                config=config,
                device=device,
                max_samples=config.num_test_samples,
                num_examples=5,
            )
            test_accuracy = test_gen_results['accuracy']
            logger.info(f"Epoch {epoch + 1} test accuracy: {test_accuracy:.4f} ({test_gen_results['correct']}/{test_gen_results['total']})")

        if is_main:
            logger.info(f"Epoch {epoch + 1} val loss: {val_loss:.4f}")

            if metrics_logger:
                metrics_logger.log_eval(global_step, epoch + 1, val_loss)
                if test_gen_results is not None:
                    metrics_logger.log_test(
                        global_step=global_step,
                        epoch=epoch + 1,
                        test_loss=val_loss,
                        accuracy=test_gen_results['accuracy'],
                    )
                    metrics_logger.log_test_examples(
                        epoch=epoch + 1,
                        examples=test_gen_results['examples'],
                        accuracy=test_gen_results['accuracy'],
                        correct=test_gen_results['correct'],
                        total=test_gen_results['total'],
                    )
                metrics_logger.log_epoch(epoch + 1, avg_loss, val_loss)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                save_checkpoint(model, tokenizer, optimizer, scheduler, config, config.output_dir, 'best', global_step, epoch)

            save_checkpoint(model, tokenizer, optimizer, scheduler, config, config.output_dir, f'epoch{epoch+1}', global_step, epoch)

        if world_size > 1:
            dist.barrier()

    if is_main:
        save_checkpoint(model, tokenizer, optimizer, scheduler, config, config.output_dir, 'final', global_step, epoch)

        if metrics_logger:
            metrics_logger.finalize()

        logger.info(f"Training complete. Model saved to {config.output_dir}")

    cleanup_distributed()


# ============================================================================
# Main Entry Point
# ============================================================================

def parse_args() -> TrainingConfig:
    parser = argparse.ArgumentParser(description="Domain-Specific QA Fine-tuning (Phase 3)")

    parser.add_argument('--llm_path', type=str, default='./outputs/phase1/stage1-2/checkpoint-final')
    parser.add_argument('--adapter_path', type=str, default=None,
                        help='Path to Phase 2 LoRA adapter (merged into base model before training)')
    parser.add_argument('--vision_tower', type=str, default='google/siglip2-so400m-patch14-384')
    parser.add_argument('--qa_data_dir', type=str, default='./prepared_data/domain_qa')
    parser.add_argument('--pdf_dir', type=str, default='./pdf_downloads/specified_pdfs')
    parser.add_argument('--use_huggingface', action='store_true', default=False,
                        help='Load domain QA from HuggingFace instead of local PDF files')
    parser.add_argument('--hf_dataset', type=str, default='Yana/ft-llm-2026-domain-specific-qa',
                        help='HuggingFace dataset ID (used with --use_huggingface)')
    parser.add_argument('--output_dir', type=str, default='./outputs/phase3/domain_qa')

    parser.add_argument('--batch_size', type=int, default=2)
    parser.add_argument('--gradient_accumulation_steps', type=int, default=8)
    parser.add_argument('--gradient_checkpointing', action='store_true', default=False)
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--learning_rate', type=float, default=5e-6)
    parser.add_argument('--warmup_ratio', type=float, default=0.03)
    parser.add_argument('--weight_decay', type=float, default=0.01)

    parser.add_argument('--max_seq_length', type=int, default=2048)
    parser.add_argument('--mixed_precision', type=str, default='bf16')

    parser.add_argument('--use_lora', action='store_true', default=True)
    parser.add_argument('--lora_r', type=int, default=16)
    parser.add_argument('--lora_alpha', type=int, default=32)
    parser.add_argument('--lora_dropout', type=float, default=0.05)

    parser.add_argument('--run_name', type=str, default=None)
    parser.add_argument('--save_steps', type=int, default=500)
    parser.add_argument('--eval_steps', type=int, default=250)
    parser.add_argument('--test_eval_steps', type=int, default=500)
    parser.add_argument('--logging_steps', type=int, default=10)
    parser.add_argument('--num_test_samples', type=int, default=10)

    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--val_split_ratio', type=float, default=0.1)
    parser.add_argument('--dpi', type=int, default=150)

    args = parser.parse_args()
    return TrainingConfig(**vars(args))


def main():
    config = parse_args()

    logger.info("=" * 60)
    logger.info("Domain-Specific QA Training (Phase 3)")
    logger.info(f"Model: {config.llm_path}")
    logger.info(f"QA Data: {config.qa_data_dir}")
    logger.info(f"Output: {config.output_dir}")
    logger.info("=" * 60)

    train(config)
    logger.info("Done!")


if __name__ == '__main__':
    main()
