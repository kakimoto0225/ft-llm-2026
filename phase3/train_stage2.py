#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
train_stage2.py

Stage 2 Fine-tuning script for domain-specific QA with PDF input.
Supports multiple QA directories and separate model component loading.

Architecture:
    VLM = Vision Encoder (frozen) + MLP Projector (trainable) + LLM (trainable)

Training Data:
    - QA pairs generated from financial PDFs (CAO, FSA, MOF documents)
    - Multiple JSON directories with page-level QA data
    - PDF page images rendered at runtime

Usage:
    python train_stage2.py \\
        --llm_path /path/to/llm \\
        --projector_path /path/to/mm_projector.bin \\
        --vision_tower google/siglip2-giant-opt-patch16-384 \\
        --qa_dirs /path/dir1 /path/dir2 /path/dir3 /path/dir4 \\
        --pdf_base_dir /path/to/pdf \\
        --output_dir ./outputs/stage2

    # With distributed training (8 GPUs)
    torchrun --nproc_per_node=8 train_stage2.py --llm_path ...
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
from typing import Dict, List, Optional, Tuple, Any, Union

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Dataset, DataLoader, Subset
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm
from PIL import Image

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    AutoImageProcessor,
    AutoModel,
    AutoConfig,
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
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.set_float32_matmul_precision('high')

# Constants
IMAGE_TOKEN = "<image>"
IGNORE_INDEX = -100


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
        self.metrics_dir.mkdir(parents=True, exist_ok=True)
        self.plots_dir.mkdir(parents=True, exist_ok=True)

        self.train_csv = self.metrics_dir / f"{run_name}_train.csv"
        self.eval_csv = self.metrics_dir / f"{run_name}_eval.csv"

        self._init_csv(self.train_csv, ["step", "epoch", "loss", "avg_loss", "lr", "timestamp"])
        self._init_csv(self.eval_csv, ["step", "epoch", "val_loss", "timestamp"])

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
            }
            if self.epoch_metrics:
                summary["best_val_loss"] = min(m["val_loss"] for m in self.epoch_metrics)
            with open(self.metrics_dir / f"{self.run_name}_summary.json", 'w') as f:
                json.dump(summary, f, indent=2)


# ============================================================================
# Vision Projector
# ============================================================================

class VisionProjector(nn.Module):
    """2-layer MLP projector for vision-language alignment."""

    def __init__(
        self,
        vision_hidden_size: int,
        llm_hidden_size: int,
        intermediate_size: Optional[int] = None,
    ):
        super().__init__()
        self.intermediate_size = intermediate_size or llm_hidden_size

        self.projector = nn.Sequential(
            nn.Linear(vision_hidden_size, self.intermediate_size),
            nn.GELU(),
            nn.Linear(self.intermediate_size, llm_hidden_size),
        )

    def forward(self, image_features: torch.Tensor) -> torch.Tensor:
        return self.projector(image_features)


# ============================================================================
# VLM Stage 2 Model
# ============================================================================

class VLMStage2(nn.Module):
    """
    Vision-Language Model for Stage 2 fine-tuning.

    Assembles separate components:
    - Vision encoder (frozen)
    - MLP projector (trainable)
    - LLM backbone (trainable)
    """

    def __init__(
        self,
        llm_path: str,
        projector_path: str,
        vision_tower: str,
        tokenizer,
        freeze_vision: bool = True,
    ):
        super().__init__()
        self.tokenizer = tokenizer
        self.freeze_vision = freeze_vision

        # 1. Load vision encoder (frozen)
        logger.info(f"Loading vision encoder: {vision_tower}")
        self.vision_config = AutoConfig.from_pretrained(vision_tower, trust_remote_code=True)
        self.vision_tower = AutoModel.from_pretrained(
            vision_tower,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
            ignore_mismatched_sizes=True,
        )

        # Detect CLIP vs SigLIP model type
        self.is_clip_model = hasattr(self.vision_tower, 'get_image_features')

        # Get vision hidden size
        vision_config = getattr(self.vision_config, 'vision_config', None) or self.vision_config
        self.vision_hidden_size = getattr(vision_config, 'hidden_size', None)
        if self.vision_hidden_size is None:
            self.vision_hidden_size = getattr(self.vision_config, 'projection_dim', None)
        if self.vision_hidden_size is None:
            self.vision_hidden_size = getattr(self.vision_config, 'embed_dim', None)
        if self.vision_hidden_size is None:
            if hasattr(self.vision_tower, 'vision_model') and hasattr(self.vision_tower.vision_model, 'config'):
                self.vision_hidden_size = self.vision_tower.vision_model.config.hidden_size
        # Handle CLYPConfig (custom CLIP-like models with nested vision_encoder_config)
        if self.vision_hidden_size is None:
            vision_encoder_config = getattr(self.vision_config, 'vision_encoder_config', None)
            if vision_encoder_config is not None:
                neck_config = getattr(vision_encoder_config, 'neck_config', None) or vision_encoder_config.get('neck_config', None)
                if neck_config is not None:
                    # For CLIP-like models, get_image_features() returns neck output (out_channels)
                    if hasattr(neck_config, 'out_channels'):
                        self.vision_hidden_size = neck_config.out_channels
                    elif isinstance(neck_config, dict):
                        self.vision_hidden_size = neck_config.get('out_channels')
                    # Fallback to in_channels if out_channels not available
                    if self.vision_hidden_size is None:
                        if hasattr(neck_config, 'in_channels'):
                            self.vision_hidden_size = neck_config.in_channels
                        elif isinstance(neck_config, dict):
                            self.vision_hidden_size = neck_config.get('in_channels')

        if self.vision_hidden_size is None:
            raise ValueError(f"Cannot determine vision hidden size from config: {self.vision_config}")

        logger.info(f"Vision encoder: hidden_size={self.vision_hidden_size}, is_clip={self.is_clip_model}")

        if freeze_vision:
            for param in self.vision_tower.parameters():
                param.requires_grad = False
            logger.info("Vision encoder frozen")

        # 2. Load LLM
        logger.info(f"Loading LLM: {llm_path}")
        self.llm = AutoModelForCausalLM.from_pretrained(
            llm_path,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
        )
        self.llm_hidden_size = self.llm.config.hidden_size

        # Resize embeddings for special tokens
        original_vocab_size = self.llm.config.vocab_size
        new_vocab_size = len(tokenizer)
        if original_vocab_size != new_vocab_size:
            logger.info(f"Resizing LLM embeddings: {original_vocab_size} -> {new_vocab_size}")
            self.llm.resize_token_embeddings(new_vocab_size)

        self.image_token_id = tokenizer.convert_tokens_to_ids(IMAGE_TOKEN)
        logger.info(f"Image token ID: {self.image_token_id}")

        # 3. Initialize projector and load weights
        logger.info(f"Initializing projector: {self.vision_hidden_size} -> {self.llm_hidden_size}")
        self.vision_projector = VisionProjector(
            vision_hidden_size=self.vision_hidden_size,
            llm_hidden_size=self.llm_hidden_size,
        )

        if projector_path and os.path.exists(projector_path):
            logger.info(f"Loading projector weights: {projector_path}")
            projector_state = torch.load(projector_path, map_location="cpu")
            self.vision_projector.load_state_dict(projector_state)
            logger.info("Projector weights loaded")
        else:
            logger.warning(f"Projector path not found: {projector_path}, using random init")

        # Log trainable parameters
        self._log_trainable_params()

    def _log_trainable_params(self):
        vision_params = sum(p.numel() for p in self.vision_tower.parameters() if p.requires_grad)
        projector_params = sum(p.numel() for p in self.vision_projector.parameters() if p.requires_grad)
        llm_params = sum(p.numel() for p in self.llm.parameters() if p.requires_grad)
        total = vision_params + projector_params + llm_params

        logger.info(f"Trainable parameters:")
        logger.info(f"  Vision encoder: {vision_params:,}")
        logger.info(f"  Projector: {projector_params:,}")
        logger.info(f"  LLM: {llm_params:,}")
        logger.info(f"  Total: {total:,}")

    def encode_images(self, images: torch.Tensor) -> torch.Tensor:
        """Encode images using vision encoder and projector."""
        # Vision encoder is frozen - no grad needed
        with torch.no_grad():
            if self.is_clip_model:
                # CLIP-style models
                if images.dim() == 5:
                    batch_size, num_crops, C, H, W = images.shape
                    images_flat = images.view(batch_size * num_crops, C, H, W)
                    features = self.vision_tower.get_image_features(pixel_values=images_flat)
                    features = features.view(batch_size, num_crops, -1)
                else:
                    features = self.vision_tower.get_image_features(pixel_values=images)
                    if features.dim() == 2:
                        features = features.unsqueeze(1)
            else:
                # SigLIP models
                vision_model = getattr(self.vision_tower, 'vision_model', self.vision_tower)

                if images.dim() == 5:
                    batch_size, num_crops, C, H, W = images.shape
                    images_flat = images.view(batch_size * num_crops, C, H, W)
                    outputs = vision_model(pixel_values=images_flat, output_hidden_states=True, return_dict=True)
                    features = outputs.last_hidden_state
                    _, num_patches, hidden_size = features.shape
                    features = features.view(batch_size, num_crops * num_patches, hidden_size)
                else:
                    outputs = vision_model(pixel_values=images, output_hidden_states=True, return_dict=True)
                    features = outputs.last_hidden_state

        # Project to LLM space
        projector_dtype = next(self.vision_projector.parameters()).dtype
        features = features.to(projector_dtype)
        features = self.vision_projector(features)

        return features

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor,
        pixel_values: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Forward pass for training."""
        batch_size = input_ids.shape[0]
        device = input_ids.device
        dtype = self.llm.dtype

        # Get text embeddings
        text_embeddings = self.llm.get_input_embeddings()(input_ids)

        # Encode images
        image_features = self.encode_images(pixel_values)
        num_image_tokens = image_features.shape[1]

        # Replace <image> tokens with image embeddings
        new_embeddings_list = []
        new_labels_list = []
        new_attention_mask_list = []

        for batch_idx in range(batch_size):
            cur_input_ids = input_ids[batch_idx]
            cur_embeddings = text_embeddings[batch_idx]
            cur_labels = labels[batch_idx]
            cur_attention_mask = attention_mask[batch_idx]
            cur_image_features = image_features[batch_idx]

            image_token_positions = (cur_input_ids == self.image_token_id).nonzero(as_tuple=True)[0]

            if len(image_token_positions) == 0:
                new_embeddings_list.append(cur_embeddings)
                new_labels_list.append(cur_labels)
                new_attention_mask_list.append(cur_attention_mask)
                continue

            image_pos = image_token_positions[0].item()

            before_image = cur_embeddings[:image_pos]
            after_image = cur_embeddings[image_pos + 1:]

            new_embeddings = torch.cat([
                before_image,
                cur_image_features.to(dtype),
                after_image,
            ], dim=0)
            new_embeddings_list.append(new_embeddings)

            before_labels = cur_labels[:image_pos]
            after_labels = cur_labels[image_pos + 1:]
            image_labels = torch.full(
                (num_image_tokens,),
                IGNORE_INDEX,
                dtype=cur_labels.dtype,
                device=device
            )
            new_labels = torch.cat([before_labels, image_labels, after_labels], dim=0)
            new_labels_list.append(new_labels)

            before_mask = cur_attention_mask[:image_pos]
            after_mask = cur_attention_mask[image_pos + 1:]
            image_mask = torch.ones(num_image_tokens, dtype=cur_attention_mask.dtype, device=device)
            new_attention_mask = torch.cat([before_mask, image_mask, after_mask], dim=0)
            new_attention_mask_list.append(new_attention_mask)

        # Pad to same length
        max_len = max(emb.shape[0] for emb in new_embeddings_list)

        padded_embeddings = []
        padded_labels = []
        padded_attention_mask = []

        for emb, lbl, mask in zip(new_embeddings_list, new_labels_list, new_attention_mask_list):
            pad_len = max_len - emb.shape[0]
            if pad_len > 0:
                emb = F.pad(emb, (0, 0, 0, pad_len), value=0)
                lbl = F.pad(lbl, (0, pad_len), value=IGNORE_INDEX)
                mask = F.pad(mask, (0, pad_len), value=0)

            padded_embeddings.append(emb)
            padded_labels.append(lbl)
            padded_attention_mask.append(mask)

        inputs_embeds = torch.stack(padded_embeddings, dim=0)
        labels = torch.stack(padded_labels, dim=0)
        attention_mask = torch.stack(padded_attention_mask, dim=0)

        # Forward through LLM
        outputs = self.llm(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            labels=labels,
            return_dict=True,
        )

        return {'loss': outputs.loss, 'logits': outputs.logits}

    def save_pretrained(self, save_directory: str):
        """Save full model parameters."""
        os.makedirs(save_directory, exist_ok=True)

        # Save projector
        projector_path = os.path.join(save_directory, "mm_projector.bin")
        torch.save(self.vision_projector.state_dict(), projector_path)
        logger.info(f"Projector saved to {projector_path}")

        # Save LLM (full weights)
        self.llm.save_pretrained(save_directory)
        logger.info(f"LLM saved to {save_directory}")

        # Save tokenizer
        if self.tokenizer is not None:
            self.tokenizer.save_pretrained(save_directory)
            logger.info(f"Tokenizer saved to {save_directory}")

        # Save config
        config = {
            "vision_hidden_size": self.vision_hidden_size,
            "llm_hidden_size": self.llm_hidden_size,
            "freeze_vision": self.freeze_vision,
            "image_token_id": self.image_token_id,
        }
        with open(os.path.join(save_directory, "vlm_config.json"), "w") as f:
            json.dump(config, f, indent=2)
        logger.info(f"Config saved to {save_directory}/vlm_config.json")


# ============================================================================
# Multi-Domain QA Dataset
# ============================================================================

class MultiDomainQADataset(Dataset):
    """
    Dataset for domain-specific QA from multiple JSON directories.

    JSON structure:
    {
        "source_pdf": "new_wp066.pdf",
        "page_num": 3,
        "qa_pairs": [{"question": "...", "answer": "...", ...}],
        "metadata": {"subfolder": "cao_esri_wp_pdfs", ...}
    }

    PDF path resolution:
        {pdf_base_dir}/{metadata.subfolder}/{source_pdf}
    """

    def __init__(
        self,
        qa_dirs: List[str],
        pdf_base_dir: str,
        tokenizer,
        image_processor,
        max_seq_length: int = 2048,
        dpi: int = 150,
    ):
        self.qa_dirs = [Path(d) for d in qa_dirs]
        self.pdf_base_dir = Path(pdf_base_dir)
        self.tokenizer = tokenizer
        self.image_processor = image_processor
        self.max_seq_length = max_seq_length
        self.dpi = dpi

        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
            tokenizer.pad_token_id = tokenizer.eos_token_id

        self.samples = self._load_samples()
        logger.info(f"Loaded {len(self.samples)} QA samples from {len(self.qa_dirs)} directories")

    def _load_samples(self) -> List[Dict[str, Any]]:
        samples = []
        pdf_cache = {}

        for qa_dir in self.qa_dirs:
            if not qa_dir.exists():
                logger.warning(f"QA directory not found: {qa_dir}")
                continue

            logger.info(f"Loading from: {qa_dir}")
            dir_count = 0

            for json_file in qa_dir.rglob("*.json"):
                if json_file.name == 'summary.json':
                    continue

                try:
                    with open(json_file, 'r', encoding='utf-8') as f:
                        data = json.load(f)

                    source_pdf = data.get('source_pdf', '')
                    page_num = data.get('page_num', 1)
                    qa_pairs = data.get('qa_pairs', [])
                    metadata = data.get('metadata', {})
                    subfolder = metadata.get('subfolder', '')

                    if not source_pdf or not subfolder:
                        continue

                    # Build PDF path
                    pdf_path = self.pdf_base_dir / subfolder / source_pdf
                    if not pdf_path.exists():
                        # Try without .pdf extension
                        if not source_pdf.endswith('.pdf'):
                            pdf_path = self.pdf_base_dir / subfolder / f"{source_pdf}.pdf"

                    if not pdf_path.exists():
                        continue

                    # Cache PDF path
                    pdf_key = f"{subfolder}/{source_pdf}"
                    pdf_cache[pdf_key] = str(pdf_path)

                    for pair in qa_pairs:
                        if isinstance(pair, dict):
                            q = pair.get('question', '')
                            a = pair.get('answer', '')

                            if q and a:
                                samples.append({
                                    'pdf_path': str(pdf_path),
                                    'page_num': page_num,
                                    'question': q,
                                    'answer': a,
                                })
                                dir_count += 1

                except Exception as e:
                    logger.warning(f"Error loading {json_file}: {e}")

            logger.info(f"  Loaded {dir_count} samples from {qa_dir.name}")

        return samples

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

        # Render PDF page
        image = self._render_page(sample['pdf_path'], sample['page_num'])
        if image is None:
            image = Image.new('RGB', (384, 384), (255, 255, 255))

        # Process image
        if hasattr(self.image_processor, '__call__'):
            pixel_values = self.image_processor(image, return_tensors='pt')['pixel_values'].squeeze(0)
        else:
            pixel_values = torch.zeros(3, 384, 384)

        # Build conversation (llm-jp-4 chat template)
        question = sample['question']
        answer = sample['answer']

        system = "あなたは金融文書分析アシスタントです。文書画像についての質問に正確に回答してください。"
        system_prefix = "以下は、タスクを説明する指示です。要求を適切に満たす応答を書きなさい。"
        instruction_content = f"{system}\n{IMAGE_TOKEN}\n{question}"
        full_text = f"{system_prefix}\n\n### 指示:\n{instruction_content}\n\n### 応答:\n{answer}{self.tokenizer.eos_token}"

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

        # Create labels (mask prompt, only train on response)
        labels = input_ids.clone()
        prompt = f"{system_prefix}\n\n### 指示:\n{instruction_content}\n\n### 応答:\n"
        prompt_len = len(self.tokenizer.encode(prompt))
        labels[:prompt_len] = IGNORE_INDEX
        labels[attention_mask == 0] = IGNORE_INDEX

        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'labels': labels,
            'pixel_values': pixel_values,
        }


# ============================================================================
# Configuration
# ============================================================================

@dataclass
class TrainingConfig:
    """Training configuration for Stage 2 fine-tuning."""

    # Model paths (separate)
    llm_path: str = field(default="")
    projector_path: str = field(default="")
    vision_tower: str = field(default="google/siglip2-so400m-patch14-384")

    # Data paths
    qa_dirs: List[str] = field(default_factory=list)
    pdf_base_dir: str = field(default="./pdf_data")

    # Output
    output_dir: str = field(default="./outputs/stage2")

    # Training hyperparameters
    batch_size: int = field(default=2)
    gradient_accumulation_steps: int = field(default=8)
    gradient_checkpointing: bool = field(default=True)
    epochs: int = field(default=1)
    learning_rate: float = field(default=5e-6)  # Low for fine-tuning
    warmup_ratio: float = field(default=0.03)
    weight_decay: float = field(default=0.01)
    max_grad_norm: float = field(default=1.0)

    # Sequence settings
    max_seq_length: int = field(default=2048)
    mixed_precision: str = field(default="bf16")

    # Logging
    run_name: Optional[str] = field(default=None)
    save_steps: int = field(default=500)
    eval_steps: int = field(default=250)
    logging_steps: int = field(default=10)

    # Other
    seed: int = field(default=42)
    num_workers: int = field(default=4)
    val_split_ratio: float = field(default=0.05)
    dpi: int = field(default=150)


# ============================================================================
# Training Functions
# ============================================================================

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
    optimizer.zero_grad()

    for step, batch in enumerate(progress_bar):
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)
        pixel_values = batch['pixel_values'].to(device)

        with torch.cuda.amp.autocast(
            enabled=(config.mixed_precision != 'fp32'),
            dtype=torch.bfloat16 if config.mixed_precision == 'bf16' else torch.float16,
        ):
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
                pixel_values=pixel_values,
            )
            loss = outputs['loss'] / config.gradient_accumulation_steps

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

                if metrics_logger:
                    metrics_logger.log_train_step(global_step, epoch + step / len(dataloader), step_loss, avg, lr)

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
            pixel_values = batch['pixel_values'].to(device)

            with torch.cuda.amp.autocast(
                enabled=(config.mixed_precision != 'fp32'),
                dtype=torch.bfloat16 if config.mixed_precision == 'bf16' else torch.float16,
            ):
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                    pixel_values=pixel_values,
                )

            total_loss += outputs['loss'].item()
            num_batches += 1

    return total_loss / num_batches if num_batches > 0 else 0


def save_checkpoint(model, tokenizer, optimizer, scheduler, config, output_dir, name, step, epoch):
    """Save checkpoint."""
    checkpoint_dir = os.path.join(output_dir, f'checkpoint-{name}')
    os.makedirs(checkpoint_dir, exist_ok=True)

    model_to_save = model.module if hasattr(model, 'module') else model
    model_to_save.save_pretrained(checkpoint_dir)

    state = {
        'optimizer': optimizer.state_dict(),
        'scheduler': scheduler.state_dict(),
        'global_step': step,
        'epoch': epoch,
        'config': vars(config) if hasattr(config, '__dict__') else config,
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
        logger.info("Stage 2 Domain-Specific QA Fine-tuning")
        logger.info(f"Distributed: {world_size} GPUs")
        logger.info(f"LLM: {config.llm_path}")
        logger.info(f"Projector: {config.projector_path}")
        logger.info(f"Vision Tower: {config.vision_tower}")
        logger.info(f"QA Dirs: {config.qa_dirs}")
        logger.info(f"PDF Base: {config.pdf_base_dir}")
        logger.info(f"Learning Rate: {config.learning_rate}")
        logger.info(f"Epochs: {config.epochs}")
        logger.info("=" * 60)

    device = torch.device(f'cuda:{local_rank}' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(config.seed + rank)

    if is_main:
        os.makedirs(config.output_dir, exist_ok=True)

    if world_size > 1:
        dist.barrier()

    run_name = config.run_name or f"stage2_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    metrics_logger = MetricsLogger(log_dir=config.output_dir, run_name=run_name) if is_main else None

    # Load tokenizer
    logger.info(f"Loading tokenizer from {config.llm_path}")

    # Check if loading from local path
    is_local_path = os.path.exists(config.llm_path)
    if is_local_path:
        logger.info("  (detected as local path)")

    tokenizer = AutoTokenizer.from_pretrained(
        config.llm_path,
        trust_remote_code=True,
        local_files_only=is_local_path,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Add special tokens
    special_tokens = {'additional_special_tokens': [IMAGE_TOKEN]}
    num_added = tokenizer.add_special_tokens(special_tokens)
    if num_added > 0:
        logger.info(f"Added {num_added} special tokens: {special_tokens}")

    # Load image processor
    is_local_vision = os.path.exists(config.vision_tower)
    image_processor = AutoImageProcessor.from_pretrained(
        config.vision_tower,
        local_files_only=is_local_vision,
        trust_remote_code=True,
    )

    # Build model
    logger.info("Building VLM model...")
    model = VLMStage2(
        llm_path=config.llm_path,
        projector_path=config.projector_path,
        vision_tower=config.vision_tower,
        tokenizer=tokenizer,
        freeze_vision=True,
    )

    if config.gradient_checkpointing and hasattr(model.llm, 'gradient_checkpointing_enable'):
        model.llm.gradient_checkpointing_enable()
        logger.info("Gradient checkpointing enabled")

    model = model.to(device)

    if world_size > 1:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)

    # Load dataset
    full_dataset = MultiDomainQADataset(
        qa_dirs=config.qa_dirs,
        pdf_base_dir=config.pdf_base_dir,
        tokenizer=tokenizer,
        image_processor=image_processor,
        max_seq_length=config.max_seq_length,
        dpi=config.dpi,
    )

    if len(full_dataset) == 0:
        logger.error("No data found in dataset. Exiting.")
        cleanup_distributed()
        return

    # Split dataset
    import random
    random.seed(config.seed)
    indices = list(range(len(full_dataset)))
    random.shuffle(indices)

    val_size = int(len(indices) * config.val_split_ratio)
    val_indices = indices[:val_size]
    train_indices = indices[val_size:]

    train_dataset = Subset(full_dataset, train_indices)
    val_dataset = Subset(full_dataset, val_indices)

    logger.info(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}")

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
        **_dl_kwargs,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=config.batch_size, shuffle=False,
        sampler=val_sampler, num_workers=config.num_workers, pin_memory=True,
        **_dl_kwargs,
    )

    # Optimizer and scheduler (fresh optimizer - learning rate reset)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=config.learning_rate,
        weight_decay=config.weight_decay
    )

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
        logger.info(f"Effective batch: {config.batch_size} x {config.gradient_accumulation_steps} x {world_size} = {config.batch_size * config.gradient_accumulation_steps * world_size}")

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

        if is_main:
            logger.info(f"Epoch {epoch + 1} val loss: {val_loss:.4f}")

            if metrics_logger:
                metrics_logger.log_eval(global_step, epoch + 1, val_loss)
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
    parser = argparse.ArgumentParser(description="Stage 2 Domain-Specific QA Fine-tuning")

    # Model paths
    parser.add_argument('--llm_path', type=str, required=True, help='Path to LLM weights')
    parser.add_argument('--projector_path', type=str, required=True, help='Path to mm_projector.bin')
    parser.add_argument('--vision_tower', type=str, default='google/siglip2-so400m-patch14-384')

    # Data paths
    parser.add_argument('--qa_dirs', type=str, nargs='+', required=True, help='QA JSON directories')
    parser.add_argument('--pdf_base_dir', type=str, default='./pdf_data',
                        help='Base directory containing PDF files')

    # Output
    parser.add_argument('--output_dir', type=str, default='./outputs/stage2')

    # Training
    parser.add_argument('--batch_size', type=int, default=2)
    parser.add_argument('--gradient_accumulation_steps', type=int, default=8)
    parser.add_argument('--gradient_checkpointing', action='store_true', default=False)
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--learning_rate', type=float, default=5e-6)
    parser.add_argument('--warmup_ratio', type=float, default=0.03)
    parser.add_argument('--weight_decay', type=float, default=0.01)

    # Sequence
    parser.add_argument('--max_seq_length', type=int, default=2048)
    parser.add_argument('--mixed_precision', type=str, default='bf16')

    # Logging
    parser.add_argument('--run_name', type=str, default=None)
    parser.add_argument('--save_steps', type=int, default=500)
    parser.add_argument('--eval_steps', type=int, default=250)
    parser.add_argument('--logging_steps', type=int, default=10)

    # Other
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--val_split_ratio', type=float, default=0.05)
    parser.add_argument('--dpi', type=int, default=150)

    args = parser.parse_args()

    return TrainingConfig(
        llm_path=args.llm_path,
        projector_path=args.projector_path,
        vision_tower=args.vision_tower,
        qa_dirs=args.qa_dirs,
        pdf_base_dir=args.pdf_base_dir,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        gradient_checkpointing=args.gradient_checkpointing,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        max_seq_length=args.max_seq_length,
        mixed_precision=args.mixed_precision,
        run_name=args.run_name,
        save_steps=args.save_steps,
        eval_steps=args.eval_steps,
        logging_steps=args.logging_steps,
        seed=args.seed,
        num_workers=args.num_workers,
        val_split_ratio=args.val_split_ratio,
        dpi=args.dpi,
    )


def main():
    config = parse_args()

    logger.info("=" * 60)
    logger.info("Stage 2 Domain-Specific QA Fine-tuning")
    logger.info(f"LLM: {config.llm_path}")
    logger.info(f"Projector: {config.projector_path}")
    logger.info(f"Vision Tower: {config.vision_tower}")
    logger.info(f"Output: {config.output_dir}")
    logger.info("=" * 60)

    train(config)
    logger.info("Done!")


if __name__ == '__main__':
    main()
