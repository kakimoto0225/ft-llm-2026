#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
upload_vlm.py

Merge all VLM components and upload to HuggingFace as a single repository.

Components merged:
  1. LLM (base + optional LoRA adapter)
  2. Vision Tower (SigLIP-v2 weights)
  3. Vision Projector (mm_projector.bin)
  4. Image Newline (image_newline.bin)
  5. VLM Config (vlm_config.json)
  6. Tokenizer

Usage:
    python phase2/upload_vlm.py \
        --base_model ./outputs/modelB/phase1/merged_llm \
        --vlm_checkpoint ./outputs/modelB/phase1/stage1-2/checkpoint-best \
        --repo_name compass-vlm \
        --hf_token hf_xxxxx

    # With Phase 2 LoRA adapter:
    python phase2/upload_vlm.py \
        --base_model ./outputs/modelB/phase1/merged_llm \
        --adapter_path ./outputs/modelB/phase2/SFT \
        --vlm_checkpoint ./outputs/modelB/phase1/stage1-2/checkpoint-best \
        --repo_name compass-vlm \
        --hf_token hf_xxxxx

    # Override vision tower path:
    python phase2/upload_vlm.py \
        --base_model ./outputs/modelB/phase1/merged_llm \
        --vlm_checkpoint ./outputs/modelB/phase1/stage1-2/checkpoint-best \
        --vision_tower_dir ./outputs/modelB/phase1/stage1-2/checkpoint-best/vision_tower \
        --repo_name compass-vlm \
        --hf_token hf_xxxxx
"""

import argparse
import json
import logging
import os
import shutil

import torch
from huggingface_hub import HfApi, login
from transformers import AutoModelForCausalLM, AutoTokenizer

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Merge VLM components and upload to HuggingFace")
    parser.add_argument(
        "--base_model", type=str, required=True,
        help="Path to base LLM (or already-merged LLM from merge_adapter.py)",
    )
    parser.add_argument(
        "--adapter_path", type=str, default=None,
        help="Path to LoRA adapter directory (e.g., Phase 2 SFT output). "
             "If provided, merges adapter into base_model before upload.",
    )
    parser.add_argument(
        "--vlm_checkpoint", type=str, required=True,
        help="Path to Phase 1 checkpoint containing mm_projector.bin, "
             "image_newline.bin, vlm_config.json (e.g., stage1-2/checkpoint-best)",
    )
    parser.add_argument(
        "--vision_tower_dir", type=str, default=None,
        help="Path to vision tower directory (model.safetensors + config.json). "
             "Defaults to {vlm_checkpoint}/vision_tower/ if it exists.",
    )
    parser.add_argument(
        "--output_dir", type=str, default="./outputs/vlm_merged",
        help="Local directory to stage the merged model before upload",
    )
    parser.add_argument(
        "--repo_name", type=str, default="compass-vlm",
        help="HuggingFace repository name (default: compass-vlm)",
    )
    parser.add_argument(
        "--hf_token", type=str, required=True,
        help="HuggingFace API token",
    )
    parser.add_argument(
        "--torch_dtype", type=str, default="bfloat16",
        choices=["bfloat16", "float16", "float32"],
        help="Data type for model loading (default: bfloat16)",
    )
    parser.add_argument(
        "--private", action="store_true", default=True,
        help="Create private repository (default: True)",
    )
    parser.add_argument(
        "--no_private", action="store_true",
        help="Create public repository",
    )
    args = parser.parse_args()

    if args.no_private:
        args.private = False

    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    torch_dtype = dtype_map[args.torch_dtype]

    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    # ================================================================
    # 1. Merge LLM (base + optional LoRA adapter)
    # ================================================================
    logger.info(f"Loading base LLM from {args.base_model}")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch_dtype,
        device_map="cpu",
        trust_remote_code=True,
    )

    if args.adapter_path:
        from peft import PeftModel
        logger.info(f"Loading LoRA adapter from {args.adapter_path}")

        # Use adapter's tokenizer if available (may have extended vocab)
        try:
            adapter_tokenizer = AutoTokenizer.from_pretrained(args.adapter_path)
            if len(adapter_tokenizer) > len(tokenizer):
                tokenizer = adapter_tokenizer
                model.resize_token_embeddings(len(tokenizer))
                logger.info(f"Resized embeddings to {len(tokenizer)} (from adapter tokenizer)")
        except Exception:
            pass

        model = PeftModel.from_pretrained(model, args.adapter_path)
        logger.info("Merging LoRA adapter into base model...")
        model = model.merge_and_unload()

    logger.info(f"Saving merged LLM to {output_dir}")
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    del model
    torch.cuda.empty_cache() if torch.cuda.is_available() else None

    # ================================================================
    # 2. Copy Vision Projector (mm_projector.bin)
    # ================================================================
    projector_src = os.path.join(args.vlm_checkpoint, "mm_projector.bin")
    if os.path.exists(projector_src):
        shutil.copy2(projector_src, os.path.join(output_dir, "mm_projector.bin"))
        logger.info(f"Copied mm_projector.bin from {projector_src}")
    else:
        logger.warning(f"mm_projector.bin not found at {projector_src}")

    # ================================================================
    # 3. Copy Image Newline (image_newline.bin)
    # ================================================================
    newline_src = os.path.join(args.vlm_checkpoint, "image_newline.bin")
    if os.path.exists(newline_src):
        shutil.copy2(newline_src, os.path.join(output_dir, "image_newline.bin"))
        logger.info(f"Copied image_newline.bin from {newline_src}")
    else:
        logger.warning(f"image_newline.bin not found at {newline_src}")

    # ================================================================
    # 4. Copy VLM Config (vlm_config.json)
    # ================================================================
    vlm_config_src = os.path.join(args.vlm_checkpoint, "vlm_config.json")
    if os.path.exists(vlm_config_src):
        shutil.copy2(vlm_config_src, os.path.join(output_dir, "vlm_config.json"))
        logger.info(f"Copied vlm_config.json from {vlm_config_src}")
    else:
        logger.warning(f"vlm_config.json not found at {vlm_config_src}")

    # ================================================================
    # 5. Copy Vision Tower
    # ================================================================
    vision_tower_dir = args.vision_tower_dir
    if vision_tower_dir is None:
        # Default: look inside vlm_checkpoint
        candidate = os.path.join(args.vlm_checkpoint, "vision_tower")
        if os.path.isdir(candidate):
            vision_tower_dir = candidate

    if vision_tower_dir and os.path.isdir(vision_tower_dir):
        dest_vision = os.path.join(output_dir, "vision_tower")
        os.makedirs(dest_vision, exist_ok=True)
        for fname in os.listdir(vision_tower_dir):
            src = os.path.join(vision_tower_dir, fname)
            if os.path.isfile(src):
                shutil.copy2(src, os.path.join(dest_vision, fname))
        logger.info(f"Copied vision tower from {vision_tower_dir}")
        # List what was copied
        copied = os.listdir(dest_vision)
        logger.info(f"  Files: {copied}")
    else:
        logger.warning(
            "No vision tower directory found. "
            "Specify --vision_tower_dir or ensure {vlm_checkpoint}/vision_tower/ exists."
        )

    # ================================================================
    # 6. Summary
    # ================================================================
    logger.info("\n" + "=" * 60)
    logger.info("Merged VLM contents:")
    for root, dirs, files in os.walk(output_dir):
        level = root.replace(output_dir, "").count(os.sep)
        indent = "  " * level
        reldir = os.path.relpath(root, output_dir)
        if reldir == ".":
            reldir = ""
        for f in sorted(files):
            fpath = os.path.join(root, f)
            size_mb = os.path.getsize(fpath) / (1024 * 1024)
            display = os.path.join(reldir, f) if reldir else f
            logger.info(f"  {display:50s} {size_mb:>10.1f} MB")
    logger.info("=" * 60)

    # ================================================================
    # 7. Upload to HuggingFace
    # ================================================================
    logger.info(f"Logging in to HuggingFace...")
    login(token=args.hf_token)

    api = HfApi()

    # Get username
    user_info = api.whoami(token=args.hf_token)
    username = user_info["name"]
    repo_id = f"{username}/{args.repo_name}"

    logger.info(f"Creating repository: {repo_id} (private={args.private})")
    api.create_repo(
        repo_id=repo_id,
        private=args.private,
        exist_ok=True,
    )

    logger.info(f"Uploading to {repo_id}...")
    api.upload_folder(
        folder_path=output_dir,
        repo_id=repo_id,
        commit_message="Upload merged VLM (LLM + Vision Tower + Projector)",
    )

    logger.info(f"Done! Model uploaded to https://huggingface.co/{repo_id}")


if __name__ == "__main__":
    main()
