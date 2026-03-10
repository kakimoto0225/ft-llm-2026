#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
merge_adapter.py

Merge a LoRA adapter (from Phase 2 SFT or DPO) into the base model
and save the fully-merged model for use in Phase 3.

Usage:
    python phase2/merge_adapter.py \
        --base_model llm-jp/llm-jp-4-8b \
        --adapter_path ./phase2/outputs/Phase2/DPO \
        --output_dir ./phase2/outputs/Phase2/merged
"""

import argparse
import logging
import os

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Merge LoRA adapter into base model")
    parser.add_argument(
        "--base_model", type=str, required=True,
        help="Path or HuggingFace ID of the base LLM (e.g., llm-jp/llm-jp-4-8b)",
    )
    parser.add_argument(
        "--adapter_path", type=str, required=True,
        help="Path to LoRA adapter directory (Phase 2 SFT or DPO output)",
    )
    parser.add_argument(
        "--output_dir", type=str, required=True,
        help="Directory to save the merged full model",
    )
    parser.add_argument(
        "--torch_dtype", type=str, default="bfloat16",
        choices=["bfloat16", "float16", "float32"],
        help="Data type for model loading (default: bfloat16)",
    )
    args = parser.parse_args()

    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    torch_dtype = dtype_map[args.torch_dtype]

    # Load tokenizer (prefer adapter's tokenizer, fallback to base)
    logger.info(f"Loading tokenizer from {args.adapter_path}")
    try:
        tokenizer = AutoTokenizer.from_pretrained(args.adapter_path)
    except Exception:
        logger.info(f"Adapter tokenizer not found, loading from {args.base_model}")
        tokenizer = AutoTokenizer.from_pretrained(args.base_model)

    # Load base model (full precision, no quantization for clean merge)
    logger.info(f"Loading base model from {args.base_model} (dtype={args.torch_dtype})")
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch_dtype,
        device_map="cpu",
        trust_remote_code=True,
    )

    # Resize embeddings if tokenizer was extended
    model.resize_token_embeddings(len(tokenizer))

    # Load LoRA adapter
    logger.info(f"Loading LoRA adapter from {args.adapter_path}")
    model = PeftModel.from_pretrained(model, args.adapter_path)

    # Merge adapter weights into the base model
    logger.info("Merging adapter into base model...")
    model = model.merge_and_unload()

    # Save merged model
    os.makedirs(args.output_dir, exist_ok=True)
    logger.info(f"Saving merged model to {args.output_dir}")
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    logger.info("Done. Merged model saved successfully.")


if __name__ == "__main__":
    main()
