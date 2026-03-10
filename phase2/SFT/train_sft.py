#!/usr/bin/env python3
"""
train_sft.py (SFT版)

変換済みデータを使ってSFT学習

Features:
    - LoRA (QLoRA 4-bit) fine-tuning with SFTTrainer
    - Packing support for efficient training
    - Local CSV + plot logging via TrainerCallback
    - Post-training test evaluation with raw outputs
    - Local model path support (for Phase 1 checkpoints)
    - Model load / dataset / save verification
    - Gradient norm, GPU memory, NaN/Inf monitoring
    - Intermediate generation during training
    - Auto eval split when no eval_file provided
    - Checkpoint resume support
"""

import argparse
import csv
import json
import math
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import os

# Fix CUDA memory fragmentation: allow PyTorch to reuse reserved-but-unallocated segments
# This lets PyTorch use the ~13 GiB "reserved but unallocated" pool for large allocations
if "PYTORCH_CUDA_ALLOC_CONF" not in os.environ:
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import torch

# Compatibility patch: add set_submodule for PyTorch < 2.1
if not hasattr(torch.nn.Module, "set_submodule"):
    def _set_submodule(self, target: str, module: torch.nn.Module) -> None:
        atoms = target.split(".")
        mod = self
        for item in atoms[:-1]:
            mod = getattr(mod, item)
        setattr(mod, atoms[-1], module)
    torch.nn.Module.set_submodule = _set_submodule

from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    TrainerCallback,
)
from peft import LoraConfig, get_peft_model
from trl import SFTTrainer, SFTConfig

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


# ============================================================================
# Model Load Verification
# ============================================================================

def verify_model_load(
    base_model_path: str,
    model,
    tokenizer,
    is_local_path: bool,
) -> bool:
    """
    Verify model and tokenizer loaded correctly.
    Returns True if all checks pass.
    """
    print("\n" + "=" * 60)
    print("Model Load Verification")
    print("=" * 60)
    all_ok = True

    # [1/5] Base model directory check
    print("\n[1/5] Base model directory check...")
    if is_local_path:
        p = Path(base_model_path)
        config_ok = (p / "config.json").exists()
        has_safetensors = list(p.glob("*.safetensors"))
        has_bin = list(p.glob("*.bin"))
        model_files_ok = bool(has_safetensors or has_bin)
        print(f"  config.json: {'OK' if config_ok else 'MISSING'}")
        print(f"  Model weight files: {'OK' if model_files_ok else 'MISSING'}")
        if has_safetensors:
            total_size = sum(f.stat().st_size for f in has_safetensors)
            print(f"  Safetensors files: {len(has_safetensors)} ({total_size / 1e9:.2f} GB)")
        if has_bin:
            total_size = sum(f.stat().st_size for f in has_bin)
            print(f"  Bin files: {len(has_bin)} ({total_size / 1e9:.2f} GB)")
        if not (config_ok and model_files_ok):
            print("  WARNING: Missing essential files in model directory!")
            all_ok = False
    else:
        print(f"  HuggingFace model: {base_model_path} (remote, skipping file check)")

    # [2/5] Tokenizer verification
    print("\n[2/5] Tokenizer verification...")
    print(f"  Vocab size: {len(tokenizer)}")
    print(f"  Model max length: {tokenizer.model_max_length}")
    print(f"  Pad token: {repr(tokenizer.pad_token)} (id={tokenizer.pad_token_id})")
    print(f"  EOS token: {repr(tokenizer.eos_token)} (id={tokenizer.eos_token_id})")
    print(f"  BOS token: {repr(tokenizer.bos_token)} (id={tokenizer.bos_token_id})")
    has_chat_template = tokenizer.chat_template is not None
    print(f"  Chat template: {'OK' if has_chat_template else 'NOT FOUND'}")
    if not has_chat_template:
        print("  WARNING: No chat template found. SFTTrainer may not format messages correctly.")
        all_ok = False
    # Test chat template
    if has_chat_template:
        try:
            test_msgs = [{"role": "user", "content": "test"}]
            rendered = tokenizer.apply_chat_template(test_msgs, tokenize=False, add_generation_prompt=True)
            print(f"  Chat template test: OK (rendered {len(rendered)} chars)")
        except Exception as e:
            print(f"  Chat template test: FAILED ({e})")
            all_ok = False

    # [3/5] Model architecture summary
    print("\n[3/5] Model architecture summary...")
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Model type: {type(model).__name__}")
    print(f"  Total parameters: {total_params:,} ({total_params / 1e9:.2f}B)")
    print(f"  Trainable parameters: {trainable_params:,} ({trainable_params / 1e6:.2f}M)")
    if total_params > 0:
        print(f"  Trainable ratio: {trainable_params / total_params * 100:.2f}%")
    # dtype check
    dtypes = set()
    for p in model.parameters():
        dtypes.add(str(p.dtype))
    print(f"  Parameter dtypes: {dtypes}")

    # [4/5] Model structure check (pre-LoRA)
    print("\n[4/5] Model structure check...")
    has_lm_head = hasattr(model, 'lm_head')
    has_model_attr = hasattr(model, 'model')
    print(f"  Has lm_head: {has_lm_head}")
    print(f"  Has model attribute: {has_model_attr}")
    # Check target module existence
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    found_modules = set()
    for name, _ in model.named_modules():
        for target in target_modules:
            if target in name:
                found_modules.add(target)
    missing_modules = set(target_modules) - found_modules
    print(f"  LoRA target modules found: {sorted(found_modules)}")
    if missing_modules:
        print(f"  WARNING: LoRA target modules NOT found: {sorted(missing_modules)}")
        all_ok = False
    else:
        print(f"  All LoRA target modules present: OK")

    # [5/5] Dummy forward pass
    print("\n[5/5] Dummy forward pass...")
    try:
        test_text = "Hello, this is a test."
        inputs = tokenizer(test_text, return_tensors='pt')
        input_ids = inputs['input_ids'].to(model.device)
        attention_mask = inputs['attention_mask'].to(model.device)
        # Create labels (same as input_ids for causal LM)
        labels = input_ids.clone()
        with torch.no_grad():
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        loss_val = outputs.loss.item()
        logits_shape = outputs.logits.shape
        print(f"  Forward pass: OK")
        print(f"  Loss: {loss_val:.4f}")
        print(f"  Logits shape: {logits_shape}")
        if math.isnan(loss_val) or math.isinf(loss_val):
            print(f"  WARNING: Initial loss is NaN/Inf!")
            all_ok = False
    except Exception as e:
        print(f"  Forward pass: FAILED ({e})")
        all_ok = False

    # GPU memory after load
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1e9
        reserved = torch.cuda.memory_reserved() / 1e9
        print(f"\n  GPU memory: {allocated:.2f} GB allocated, {reserved:.2f} GB reserved")

    status = "PASSED" if all_ok else "PASSED WITH WARNINGS"
    print(f"\nModel Load Verification: {status}")
    print("=" * 60)
    return all_ok


# ============================================================================
# Dataset Validation
# ============================================================================

def validate_dataset(dataset, dataset_name: str) -> bool:
    """
    Validate dataset format for SFTTrainer.
    Returns True if dataset is valid.
    """
    print("\n" + "=" * 60)
    print(f"Dataset Validation: {dataset_name}")
    print("=" * 60)
    all_ok = True

    # [1/4] Column check
    print("\n[1/4] Column check...")
    columns = dataset.column_names
    print(f"  Columns: {columns}")
    has_messages = "messages" in columns
    print(f"  'messages' column: {'OK' if has_messages else 'MISSING'}")
    if not has_messages:
        print("  FATAL: Dataset must have 'messages' column for SFTTrainer!")
        return False

    # [2/4] Format check (first 20 samples)
    print("\n[2/4] Format check (first 20 samples)...")
    n_check = min(20, len(dataset))
    format_errors = 0
    empty_messages = 0
    role_counts = {"user": 0, "assistant": 0, "system": 0, "other": 0}

    for i in range(n_check):
        messages = dataset[i].get("messages", [])
        if not messages:
            empty_messages += 1
            format_errors += 1
            continue
        for msg in messages:
            if not isinstance(msg, dict):
                format_errors += 1
                continue
            if "role" not in msg or "content" not in msg:
                format_errors += 1
                continue
            role = msg["role"]
            if role in role_counts:
                role_counts[role] += 1
            else:
                role_counts["other"] += 1

    print(f"  Format errors in first {n_check} samples: {format_errors}")
    print(f"  Empty messages: {empty_messages}")
    print(f"  Role distribution (first {n_check}): {role_counts}")
    if format_errors > n_check // 2:
        print("  FATAL: More than half of checked samples have format errors!")
        return False
    if format_errors > 0:
        print("  WARNING: Some samples have format issues")
        all_ok = False

    # [3/4] Statistics
    print("\n[3/4] Dataset statistics...")
    print(f"  Total samples: {len(dataset)}")
    n_stat = min(200, len(dataset))
    msg_counts = []
    content_lengths = []
    for i in range(n_stat):
        messages = dataset[i].get("messages", [])
        msg_counts.append(len(messages))
        for msg in messages:
            if isinstance(msg, dict) and "content" in msg:
                content_lengths.append(len(msg["content"]))

    if msg_counts:
        print(f"  Messages per sample (first {n_stat}): "
              f"min={min(msg_counts)}, max={max(msg_counts)}, "
              f"avg={sum(msg_counts)/len(msg_counts):.1f}")
    if content_lengths:
        print(f"  Content length (chars, first {n_stat}): "
              f"min={min(content_lengths)}, max={max(content_lengths)}, "
              f"avg={sum(content_lengths)/len(content_lengths):.0f}")

    # [4/4] Sample display
    print("\n[4/4] Sample display (first 3)...")
    for i in range(min(3, len(dataset))):
        messages = dataset[i].get("messages", [])
        print(f"\n  --- Sample {i+1} ({len(messages)} messages) ---")
        for msg in messages:
            if isinstance(msg, dict):
                role = msg.get("role", "?")
                content = msg.get("content", "")
                content_preview = content[:150].replace('\n', ' ')
                print(f"    [{role}]: {content_preview}{'...' if len(content) > 150 else ''}")

    status = "PASSED" if all_ok else "PASSED WITH WARNINGS"
    print(f"\nDataset Validation: {status}")
    print("=" * 60)
    return all_ok


# ============================================================================
# Model Save Verification
# ============================================================================

def verify_model_save(output_dir: str) -> bool:
    """Verify model was saved correctly."""
    print("\n" + "=" * 60)
    print("Model Save Verification")
    print("=" * 60)
    all_ok = True
    p = Path(output_dir)

    # [1/3] Adapter files
    print("\n[1/3] Adapter files...")
    adapter_safetensors = p / "adapter_model.safetensors"
    adapter_bin = p / "adapter_model.bin"
    adapter_config = p / "adapter_config.json"

    has_adapter_weights = adapter_safetensors.exists() or adapter_bin.exists()
    has_adapter_config = adapter_config.exists()

    if adapter_safetensors.exists():
        size = adapter_safetensors.stat().st_size
        print(f"  adapter_model.safetensors: OK ({size / 1e6:.1f} MB)")
        if size == 0:
            print("  WARNING: adapter_model.safetensors is empty!")
            all_ok = False
    elif adapter_bin.exists():
        size = adapter_bin.stat().st_size
        print(f"  adapter_model.bin: OK ({size / 1e6:.1f} MB)")
        if size == 0:
            print("  WARNING: adapter_model.bin is empty!")
            all_ok = False
    else:
        print("  WARNING: No adapter weight file found!")
        all_ok = False

    print(f"  adapter_config.json: {'OK' if has_adapter_config else 'MISSING'}")
    if not has_adapter_config:
        all_ok = False

    # [2/3] File sizes
    print("\n[2/3] All saved files...")
    total_size = 0
    for f in sorted(p.iterdir()):
        if f.is_file():
            fsize = f.stat().st_size
            total_size += fsize
            print(f"  {f.name}: {fsize / 1e6:.2f} MB")
    print(f"  Total: {total_size / 1e6:.1f} MB")

    # [3/3] Tokenizer files
    print("\n[3/3] Tokenizer files...")
    tokenizer_config = p / "tokenizer_config.json"
    has_tokenizer = tokenizer_config.exists()
    print(f"  tokenizer_config.json: {'OK' if has_tokenizer else 'MISSING'}")
    if not has_tokenizer:
        print("  WARNING: Tokenizer config not saved!")
        all_ok = False

    status = "PASSED" if all_ok else "PASSED WITH WARNINGS"
    print(f"\nModel Save Verification: {status}")
    print("=" * 60)
    return all_ok


# ============================================================================
# Metrics Logger Callback (Enhanced)
# ============================================================================

class SFTMetricsCallback(TrainerCallback):
    """CSV + plot logging callback with gradient norm, memory, and anomaly detection."""

    NAN_THRESHOLD = 5  # Stop training after this many consecutive NaN losses

    def __init__(self, output_dir: str, run_name: str):
        self.output_dir = Path(output_dir)
        self.run_name = run_name

        self.metrics_dir = self.output_dir / "metrics"
        self.plots_dir = self.output_dir / "plots"
        self.eval_dir = self.output_dir / "eval_outputs"
        self.metrics_dir.mkdir(parents=True, exist_ok=True)
        self.plots_dir.mkdir(parents=True, exist_ok=True)
        self.eval_dir.mkdir(parents=True, exist_ok=True)

        self.train_csv = self.metrics_dir / f"{run_name}_train.csv"
        self.eval_csv = self.metrics_dir / f"{run_name}_eval.csv"
        self.test_csv = self.eval_dir / f"{run_name}_test_eval.csv"

        self._init_csv(self.train_csv, [
            "step", "loss", "lr", "grad_norm", "gpu_mem_gb", "epoch", "timestamp",
        ])
        self._init_csv(self.eval_csv, ["step", "eval_loss", "epoch", "timestamp"])
        self._init_csv(self.test_csv, ["step", "prompt", "model_response", "correct_answer"])

        self.train_metrics = []
        self.eval_metrics = []
        self._consecutive_nan = 0
        self._prev_loss = None

    def _init_csv(self, path: Path, headers: List[str]):
        with open(path, 'w', newline='', encoding='utf-8') as f:
            csv.writer(f).writerow(headers)

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs:
            return

        now = datetime.now().isoformat()

        if 'loss' in logs:
            loss = logs['loss']
            lr = logs.get('learning_rate', 0)
            grad_norm = logs.get('grad_norm', 0)
            epoch = logs.get('epoch', 0)

            # GPU memory
            gpu_mem = 0.0
            if torch.cuda.is_available():
                gpu_mem = torch.cuda.max_memory_allocated() / 1e9

            row = [state.global_step, loss, lr, grad_norm, gpu_mem, epoch, now]
            with open(self.train_csv, 'a', newline='', encoding='utf-8') as f:
                csv.writer(f).writerow(row)

            self.train_metrics.append({
                "step": state.global_step,
                "loss": loss,
                "lr": lr,
                "grad_norm": grad_norm,
                "gpu_mem_gb": gpu_mem,
                "epoch": epoch,
            })

            # --- NaN/Inf detection ---
            if math.isnan(loss) or math.isinf(loss):
                self._consecutive_nan += 1
                print(f"\n  WARNING [step {state.global_step}]: "
                      f"Loss is {'NaN' if math.isnan(loss) else 'Inf'}! "
                      f"(consecutive: {self._consecutive_nan}/{self.NAN_THRESHOLD})")
                if self._consecutive_nan >= self.NAN_THRESHOLD:
                    print(f"  FATAL: {self.NAN_THRESHOLD} consecutive NaN/Inf losses. "
                          f"Stopping training.")
                    control.should_training_stop = True
            else:
                self._consecutive_nan = 0

            # --- Loss anomaly detection ---
            if self._prev_loss is not None and not math.isnan(loss) and not math.isnan(self._prev_loss):
                if self._prev_loss > 0 and loss > self._prev_loss * 10:
                    print(f"\n  WARNING [step {state.global_step}]: "
                          f"Loss spike detected! {self._prev_loss:.4f} -> {loss:.4f} "
                          f"({loss/self._prev_loss:.1f}x increase)")

            # --- Loss plateau detection (every 100 steps) ---
            if len(self.train_metrics) >= 100 and state.global_step % 100 == 0:
                recent = self.train_metrics[-100:]
                recent_losses = [m["loss"] for m in recent if not math.isnan(m["loss"])]
                if recent_losses:
                    first_half = recent_losses[:len(recent_losses)//2]
                    second_half = recent_losses[len(recent_losses)//2:]
                    if first_half and second_half:
                        avg_first = sum(first_half) / len(first_half)
                        avg_second = sum(second_half) / len(second_half)
                        improvement = (avg_first - avg_second) / avg_first if avg_first > 0 else 0
                        if abs(improvement) < 0.001:
                            print(f"\n  INFO [step {state.global_step}]: "
                                  f"Loss plateau detected. "
                                  f"avg(first 50)={avg_first:.4f}, avg(last 50)={avg_second:.4f}, "
                                  f"improvement={improvement*100:.2f}%")

            if not math.isnan(loss):
                self._prev_loss = loss

        if 'eval_loss' in logs:
            row = [state.global_step, logs['eval_loss'], logs.get('epoch', 0), now]
            with open(self.eval_csv, 'a', newline='', encoding='utf-8') as f:
                csv.writer(f).writerow(row)
            self.eval_metrics.append({
                "step": state.global_step,
                "eval_loss": logs['eval_loss'],
                "epoch": logs.get('epoch', 0),
            })

    def log_test_eval(self, step: int, prompt: str, response: str, answer: str):
        p = prompt.replace('\n', ' ').replace('\r', '')
        r = response.replace('\n', ' ').replace('\r', '')
        a = answer.replace('\n', ' ').replace('\r', '')
        with open(self.test_csv, 'a', newline='', encoding='utf-8') as f:
            csv.writer(f).writerow([step, p, r, a])

    def save_test_json(self, step: int, evals: list):
        with open(self.eval_dir / f"{self.run_name}_step{step}.json", 'w', encoding='utf-8') as f:
            json.dump({"step": step, "evaluations": evals}, f, indent=2, ensure_ascii=False)

    def on_train_end(self, args, state, control, **kwargs):
        self._plot_dashboard()
        self._save_summary()

    def _plot_dashboard(self):
        if not self.train_metrics:
            return

        fig, axes = plt.subplots(2, 3, figsize=(20, 10))
        fig.suptitle(f"SFT Training Dashboard - {self.run_name}", fontsize=14)

        steps = [m["step"] for m in self.train_metrics]
        losses = [m["loss"] for m in self.train_metrics]
        lrs = [m["lr"] for m in self.train_metrics]
        grad_norms = [m["grad_norm"] for m in self.train_metrics]
        gpu_mems = [m["gpu_mem_gb"] for m in self.train_metrics]

        # [0,0] Training loss
        valid_losses = [(s, l) for s, l in zip(steps, losses) if not math.isnan(l) and not math.isinf(l)]
        if valid_losses:
            vs, vl = zip(*valid_losses)
            axes[0, 0].plot(vs, vl, 'r-', alpha=0.7)
        axes[0, 0].set_xlabel("Step")
        axes[0, 0].set_ylabel("Loss")
        axes[0, 0].set_title("Training Loss")
        axes[0, 0].grid(True, alpha=0.3)

        # [0,1] Learning rate
        axes[0, 1].plot(steps, lrs, 'g-')
        axes[0, 1].set_xlabel("Step")
        axes[0, 1].set_ylabel("Learning Rate")
        axes[0, 1].set_title("Learning Rate Schedule")
        axes[0, 1].grid(True, alpha=0.3)

        # [0,2] Gradient norm
        valid_gn = [(s, g) for s, g in zip(steps, grad_norms) if g > 0]
        if valid_gn:
            gs, gn = zip(*valid_gn)
            axes[0, 2].plot(gs, gn, 'b-', alpha=0.7)
        axes[0, 2].set_xlabel("Step")
        axes[0, 2].set_ylabel("Gradient Norm")
        axes[0, 2].set_title("Gradient Norm")
        axes[0, 2].grid(True, alpha=0.3)

        # [1,0] Loss distribution
        clean_losses = [l for l in losses if not math.isnan(l) and not math.isinf(l)]
        if clean_losses:
            axes[1, 0].hist(clean_losses, bins=50, alpha=0.7, color='blue')
        axes[1, 0].set_xlabel("Loss")
        axes[1, 0].set_title("Loss Distribution")
        axes[1, 0].grid(True, alpha=0.3)

        # [1,1] Eval loss
        if self.eval_metrics:
            eval_steps = [m["step"] for m in self.eval_metrics]
            eval_losses = [m["eval_loss"] for m in self.eval_metrics]
            axes[1, 1].plot(eval_steps, eval_losses, 'o-', color='orange', label="Eval Loss")
            axes[1, 1].legend()
        axes[1, 1].set_xlabel("Step")
        axes[1, 1].set_title("Evaluation Loss")
        axes[1, 1].grid(True, alpha=0.3)

        # [1,2] GPU memory
        if any(m > 0 for m in gpu_mems):
            axes[1, 2].plot(steps, gpu_mems, 'm-', alpha=0.7)
            axes[1, 2].set_ylabel("GPU Memory (GB)")
        axes[1, 2].set_xlabel("Step")
        axes[1, 2].set_title("GPU Memory Usage")
        axes[1, 2].grid(True, alpha=0.3)

        plt.tight_layout()
        fig.savefig(self.plots_dir / f"{self.run_name}_dashboard.png", dpi=150)
        plt.close(fig)

    def _save_summary(self):
        if not self.train_metrics:
            return
        clean_losses = [m["loss"] for m in self.train_metrics
                        if not math.isnan(m["loss"]) and not math.isinf(m["loss"])]
        summary = {
            "run_name": self.run_name,
            "total_steps": len(self.train_metrics),
            "final_loss": self.train_metrics[-1]["loss"],
            "min_loss": min(clean_losses) if clean_losses else None,
            "avg_loss": sum(clean_losses) / len(clean_losses) if clean_losses else None,
            "nan_count": sum(1 for m in self.train_metrics if math.isnan(m["loss"])),
            "max_gpu_mem_gb": max((m["gpu_mem_gb"] for m in self.train_metrics), default=0),
        }
        if self.eval_metrics:
            eval_losses = [m["eval_loss"] for m in self.eval_metrics
                           if not math.isnan(m["eval_loss"])]
            if eval_losses:
                summary["best_eval_loss"] = min(eval_losses)
                summary["final_eval_loss"] = self.eval_metrics[-1]["eval_loss"]
        with open(self.metrics_dir / f"{self.run_name}_summary.json", 'w') as f:
            json.dump(summary, f, indent=2)


# ============================================================================
# Intermediate Evaluation Callback
# ============================================================================

class IntermediateEvalCallback(TrainerCallback):
    """Generate sample outputs during training at fixed intervals."""

    def __init__(
        self,
        tokenizer,
        eval_dataset,
        output_dir: str,
        run_name: str,
        eval_steps: int = 500,
        num_samples: int = 3,
        max_new_tokens: int = 256,
    ):
        self.tokenizer = tokenizer
        self.eval_dataset = eval_dataset
        self.output_dir = Path(output_dir) / "eval_outputs"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.run_name = run_name
        self.eval_steps = eval_steps
        self.num_samples = min(num_samples, len(eval_dataset)) if eval_dataset else 0
        self.max_new_tokens = max_new_tokens

        # Pre-select fixed samples for consistency
        self._fixed_samples = []
        if eval_dataset and self.num_samples > 0:
            for i in range(self.num_samples):
                sample = eval_dataset[i]
                messages = sample.get("messages", [])
                if not messages:
                    continue
                prompt_messages = []
                correct_answer = ""
                for msg in messages:
                    if msg["role"] == "assistant":
                        correct_answer = msg["content"]
                    else:
                        prompt_messages.append(msg)
                if prompt_messages:
                    self._fixed_samples.append({
                        "prompt_messages": prompt_messages,
                        "correct_answer": correct_answer,
                    })

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if not self._fixed_samples:
            return
        if state.global_step == 0:
            return
        if state.global_step % self.eval_steps != 0:
            return

        print(f"\n--- Intermediate Generation [step {state.global_step}] ---")
        model.eval()
        evals = []

        for i, sample in enumerate(self._fixed_samples):
            try:
                prompt = self.tokenizer.apply_chat_template(
                    sample["prompt_messages"],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                inputs = self.tokenizer(
                    prompt, return_tensors='pt', truncation=True, max_length=2048,
                )
                inputs = {k: v.to(model.device) for k, v in inputs.items()}

                with torch.no_grad():
                    outputs = model.generate(
                        **inputs,
                        max_new_tokens=self.max_new_tokens,
                        do_sample=False,
                        pad_token_id=self.tokenizer.pad_token_id,
                    )

                response = self.tokenizer.decode(
                    outputs[0][inputs['input_ids'].shape[1]:],
                    skip_special_tokens=True,
                )

                print(f"  Sample {i+1}:")
                print(f"    Prompt: {prompt[:120]}...")
                print(f"    Model:  {response[:200]}")
                print(f"    Answer: {sample['correct_answer'][:200]}")

                evals.append({
                    "sample_id": i,
                    "prompt": prompt[:500],
                    "model_response": response,
                    "correct_answer": sample["correct_answer"],
                })
            except Exception as e:
                print(f"  Sample {i+1}: generation failed ({e})")

        if evals:
            out_path = self.output_dir / f"{self.run_name}_step{state.global_step}_intermediate.json"
            with open(out_path, 'w', encoding='utf-8') as f:
                json.dump({
                    "step": state.global_step,
                    "evaluations": evals,
                }, f, indent=2, ensure_ascii=False)

        model.train()


# ============================================================================
# Post-training Test Evaluation
# ============================================================================

def run_test_evaluation(
    model,
    tokenizer,
    eval_dataset,
    metrics_callback: SFTMetricsCallback,
    num_samples: int = 10,
    max_new_tokens: int = 256,
):
    """Generate raw outputs from a small sample of the eval set."""
    print("\n" + "=" * 60)
    print("Post-Training Test Evaluation")
    print("=" * 60)

    model.eval()
    num_samples = min(num_samples, len(eval_dataset))
    evals = []

    for i in range(num_samples):
        sample = eval_dataset[i]
        messages = sample.get("messages", [])
        if not messages:
            continue

        # Build prompt from all messages except last assistant turn
        prompt_messages = []
        correct_answer = ""
        for msg in messages:
            if msg["role"] == "assistant":
                correct_answer = msg["content"]
            else:
                prompt_messages.append(msg)

        if not prompt_messages:
            continue

        prompt = tokenizer.apply_chat_template(
            prompt_messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        inputs = tokenizer(prompt, return_tensors='pt', truncation=True, max_length=3072)
        inputs = {k: v.to(model.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )

        response = tokenizer.decode(
            outputs[0][inputs['input_ids'].shape[1]:],
            skip_special_tokens=True,
        )

        print(f"\n--- Sample {i+1} ---")
        print(f"Prompt: {prompt[:200]}...")
        print(f"Model: {response[:200]}")
        print(f"Expected: {correct_answer[:200]}")

        metrics_callback.log_test_eval(0, prompt, response, correct_answer)
        evals.append({
            "prompt": prompt[:500],
            "model_response": response,
            "correct_answer": correct_answer,
        })

    if evals:
        metrics_callback.save_test_json(0, evals)
    print(f"\nTest evaluation complete: {len(evals)} samples")


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="SFT Training")
    parser.add_argument("--base_model", type=str,
                        required=True,
                        help="Base model path (HuggingFace name or local path)")
    parser.add_argument("--data_file", type=str, default="./output/train_sft.jsonl",
                        help="Training data file")
    parser.add_argument("--hf_dataset", type=str, default=None,
                        help="HuggingFace dataset name (例: Yana/ft-llm-2026-reasoning-sft)")
    parser.add_argument("--output_dir", type=str, default="./outputs/Phase2/SFT",
                        help="Output directory")
    parser.add_argument("--eval_file", type=str, default=None,
                        help="Optional: 検証用データファイル")

    # Hyperparameters
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--global_batch_size", type=int, default=64)
    parser.add_argument("--micro_batch_size", type=int, default=2)
    parser.add_argument("--num_epochs", type=int, default=1)
    parser.add_argument("--lora_r", type=int, default=32)
    parser.add_argument("--lora_alpha", type=int, default=64)
    parser.add_argument("--max_seq_length", type=int, default=2048)
    parser.add_argument("--num_gpus", type=int, default=4)
    parser.add_argument("--dataset_fraction", type=float, default=1.0,
                        help="Fraction of dataset to use (0.0-1.0, default: 1.0 = all)")
    parser.add_argument("--max_steps", type=int, default=-1, help="Max training steps (for testing)")
    parser.add_argument("--report_to", type=str, default="none",
                        choices=["none", "wandb", "tensorboard"],
                        help="ログ出力先")

    # Memory optimization
    parser.add_argument("--use_liger_kernel", action="store_true", default=True,
                        help="Use Liger Kernel chunked cross-entropy to reduce VRAM (default: True)")
    parser.add_argument("--no_liger_kernel", dest="use_liger_kernel", action="store_false",
                        help="Disable Liger Kernel")

    # Performance
    parser.add_argument("--packing", action="store_true", default=True,
                        help="Enable sequence packing (default: True)")
    parser.add_argument("--no_packing", dest="packing", action="store_false",
                        help="Disable sequence packing")
    parser.add_argument("--gradient_checkpointing", action="store_true", default=True,
                        help="Enable gradient checkpointing (default: True)")
    parser.add_argument("--no_gradient_checkpointing", dest="gradient_checkpointing",
                        action="store_false")
    parser.add_argument("--num_workers", type=int, default=4,
                        help="Dataloader workers")
    parser.add_argument("--dataset_num_proc", type=int, default=4,
                        help="Dataset preprocessing workers")
    parser.add_argument("--warmup_ratio", type=float, default=0.03)
    parser.add_argument("--weight_decay", type=float, default=0.01)

    # Save
    parser.add_argument("--save_steps", type=int, default=500)
    parser.add_argument("--save_total_limit", type=int, default=3)

    # Resume
    parser.add_argument("--resume_from_checkpoint", type=str, default=None,
                        help="Resume training from checkpoint directory")

    # Logging / Monitoring
    parser.add_argument("--run_name", type=str, default=None)
    parser.add_argument("--num_test_samples", type=int, default=10,
                        help="Number of samples for post-training test evaluation")
    parser.add_argument("--eval_generate_steps", type=int, default=500,
                        help="Generate sample outputs every N steps during training")
    parser.add_argument("--eval_split_ratio", type=float, default=0.05,
                        help="Auto eval split ratio when --eval_file not provided (default: 0.05)")

    args = parser.parse_args()

    grad_accum = args.global_batch_size // (args.micro_batch_size * args.num_gpus)
    run_name = args.run_name or f"sft_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    # Local model path detection
    is_local_path = os.path.exists(args.base_model)

    print("=" * 60)
    print("SFT Training")
    print("=" * 60)
    print(f"Base Model: {args.base_model} {'(local)' if is_local_path else '(HuggingFace)'}")
    print(f"Data Source: {args.hf_dataset or args.data_file}")
    print(f"Output Dir: {args.output_dir}")
    print(f"Run Name: {run_name}")
    print(f"Learning Rate: {args.learning_rate}")
    print(f"Global Batch Size: {args.global_batch_size}")
    print(f"Micro Batch Size: {args.micro_batch_size}")
    print(f"Gradient Accum: {grad_accum}")
    print(f"LoRA r={args.lora_r}, alpha={args.lora_alpha}")
    print(f"Max Seq Length: {args.max_seq_length}")
    print(f"Dataset Fraction: {args.dataset_fraction:.0%}")
    print(f"Packing: {args.packing}")
    print(f"Gradient Checkpointing: {args.gradient_checkpointing}")
    print(f"Liger Kernel: {args.use_liger_kernel}")
    if args.resume_from_checkpoint:
        print(f"Resume from: {args.resume_from_checkpoint}")
    print("=" * 60)

    os.makedirs(args.output_dir, exist_ok=True)

    # ================================================================
    # Tokenizer
    # ================================================================
    tokenizer = AutoTokenizer.from_pretrained(
        args.base_model,
        trust_remote_code=True,
        local_files_only=is_local_path,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    print(f"Tokenizer vocab size: {len(tokenizer)}")
    print(f"Chat template available: {tokenizer.chat_template is not None}")

    # ================================================================
    # Liger Kernel (chunked cross-entropy to reduce VRAM at large seq_len)
    # ================================================================
    if args.use_liger_kernel:
        try:
            from liger_kernel.transformers import apply_liger_kernel_to_llama
            # rms_norm=False: avoid AttributeError on torch.distributed.tensor.DTensor
            # fused_linear_cross_entropy=False: keep logits in output so TRL's
            #   entropy_from_logits() doesn't crash on None. cross_entropy=True
            #   (default) still uses chunked CE for VRAM savings.
            apply_liger_kernel_to_llama(rms_norm=False, fused_linear_cross_entropy=False)
            print("Liger Kernel applied (chunked cross-entropy, fused_lce off, rms_norm off)")
        except Exception as e:
            print(f"WARNING: liger_kernel failed ({e})")
            print("         Falling back to standard cross-entropy (may OOM at seq_len=4096)")

    # ================================================================
    # Model
    # ================================================================
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4"
    )

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
        local_files_only=is_local_path,
    )

    # ================================================================
    # Model Load Verification
    # ================================================================
    verify_model_load(args.base_model, model, tokenizer, is_local_path)

    # ================================================================
    # Dataset
    # ================================================================
    if args.hf_dataset:
        dataset = load_dataset(args.hf_dataset, split="train")
    else:
        dataset = load_dataset("json", data_files=args.data_file, split="train")
    print(f"\nLoaded {len(dataset)} training samples")

    # Subsample dataset if fraction < 1.0
    if 0.0 < args.dataset_fraction < 1.0:
        n_samples = int(len(dataset) * args.dataset_fraction)
        dataset = dataset.shuffle(seed=42).select(range(n_samples))
        print(f"Using {args.dataset_fraction:.0%} of dataset: {len(dataset)} samples")

    # Dataset Validation
    dataset_name = args.hf_dataset or args.data_file
    if not validate_dataset(dataset, dataset_name):
        print("\nFATAL: Dataset validation failed. Aborting.")
        sys.exit(1)

    # ================================================================
    # Auto eval split (if no eval_file provided)
    # ================================================================
    eval_dataset = None
    if args.eval_file:
        eval_dataset = load_dataset("json", data_files=args.eval_file, split="train")
        print(f"\nLoaded {len(eval_dataset)} evaluation samples from file")
    elif args.eval_split_ratio > 0 and len(dataset) > 100:
        split = dataset.train_test_split(test_size=args.eval_split_ratio, seed=42)
        dataset = split["train"]
        eval_dataset = split["test"]
        print(f"\nAuto eval split: {len(dataset)} train, {len(eval_dataset)} eval "
              f"({args.eval_split_ratio:.0%} ratio)")

    # ================================================================
    # LoRA
    # ================================================================
    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
        bias="none"
    )

    # ================================================================
    # Training config
    # ================================================================
    training_args = SFTConfig(
        output_dir=args.output_dir,
        run_name=run_name,
        num_train_epochs=args.num_epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.micro_batch_size,
        gradient_accumulation_steps=grad_accum,
        learning_rate=args.learning_rate,
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        logging_steps=5,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        max_length=args.max_seq_length,
        bf16=True,
        packing=args.packing,
        gradient_checkpointing=args.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False} if args.gradient_checkpointing else None,
        dataloader_num_workers=args.num_workers,
        dataset_num_proc=args.dataset_num_proc,
        optim="adamw_torch_fused",
        report_to=args.report_to,
        # Enable grad_norm logging in HF Trainer
        max_grad_norm=1.0,
        # include_tokens_per_second=True,  # removed: not supported in trl >= 0.16
    )

    # Eval setup
    if eval_dataset is not None:
        training_args.eval_strategy = "steps"
        training_args.eval_steps = min(args.save_steps, 200)

    # ================================================================
    # Save training config for reproducibility
    # ================================================================
    config_dict = {
        "args": vars(args),
        "grad_accum": grad_accum,
        "run_name": run_name,
        "total_train_samples": len(dataset),
        "total_eval_samples": len(eval_dataset) if eval_dataset else 0,
        "tokenizer_vocab_size": len(tokenizer),
        "lora_config": {
            "r": args.lora_r,
            "alpha": args.lora_alpha,
            "target_modules": list(peft_config.target_modules) if isinstance(peft_config.target_modules, set) else peft_config.target_modules,
        },
        "timestamp": datetime.now().isoformat(),
    }
    config_path = Path(args.output_dir) / "training_config.json"
    with open(config_path, 'w', encoding='utf-8') as f:
        json.dump(config_dict, f, indent=2, ensure_ascii=False)
    print(f"\nTraining config saved to: {config_path}")

    # ================================================================
    # Callbacks
    # ================================================================
    metrics_callback = SFTMetricsCallback(args.output_dir, run_name)

    callbacks = [metrics_callback]

    if eval_dataset is not None:
        intermediate_callback = IntermediateEvalCallback(
            tokenizer=tokenizer,
            eval_dataset=eval_dataset,
            output_dir=args.output_dir,
            run_name=run_name,
            eval_steps=args.eval_generate_steps,
            num_samples=3,
        )
        callbacks.append(intermediate_callback)

    # ================================================================
    # Trainer
    # ================================================================
    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=dataset,
        eval_dataset=eval_dataset,
        peft_config=peft_config,
        args=training_args,
        callbacks=callbacks,
    )

    # Print LoRA summary after SFTTrainer applies it
    print("\n" + "-" * 40)
    print("LoRA Applied - Parameter Summary")
    print("-" * 40)
    total_params = sum(p.numel() for p in trainer.model.parameters())
    trainable_params = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
    print(f"  Total parameters: {total_params:,} ({total_params / 1e9:.2f}B)")
    print(f"  Trainable parameters: {trainable_params:,} ({trainable_params / 1e6:.2f}M)")
    print(f"  Trainable ratio: {trainable_params / total_params * 100:.4f}%")
    print("-" * 40)

    # ================================================================
    # Train
    # ================================================================
    print("\nStarting SFT Training...")
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)

    # ================================================================
    # Save
    # ================================================================
    print("\nSaving model...")
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    # Model save verification
    verify_model_save(args.output_dir)

    # ================================================================
    # Post-training test evaluation
    # ================================================================
    if eval_dataset and args.num_test_samples > 0:
        run_test_evaluation(
            model=trainer.model,
            tokenizer=tokenizer,
            eval_dataset=eval_dataset,
            metrics_callback=metrics_callback,
            num_samples=args.num_test_samples,
        )

    print("\n" + "=" * 60)
    print("SFT Training Completed!")
    print(f"Model saved to: {args.output_dir}")
    print(f"Metrics saved to: {args.output_dir}/metrics/")
    print(f"Plots saved to: {args.output_dir}/plots/")
    print(f"Eval outputs saved to: {args.output_dir}/eval_outputs/")
    print(f"Training config: {args.output_dir}/training_config.json")
    print("=" * 60)


if __name__ == "__main__":
    main()
