#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
constants.py

Constants used throughout the VLM training codebase.
All special tokens, indices, and default values are defined here.
"""

# ============================================================================
# Special Token Definitions
# ============================================================================

# Image placeholder tokens following LLaVA convention
# <image> marks where image embeddings will be inserted
# </image> marks the end of image tokens (optional, for clarity)
IMAGE_TOKEN = "<image>"
IMAGE_END_TOKEN = "</image>"

# Special token index used in tokenizer for image placeholder
# This value is typically set after adding special tokens to the tokenizer
# -200 is a common sentinel value before proper initialization
IMAGE_TOKEN_INDEX = -200

# Ignore index for cross-entropy loss computation
# PyTorch's CrossEntropyLoss ignores targets with this value
IGNORE_INDEX = -100

# ============================================================================
# Default Prompts
# ============================================================================

# Stage 1-1: Image captioning prompt
# Asks the model to describe the image in detail
DEFAULT_CAPTION_PROMPT = "この画像を端的に説明してください。"

# Stage 1-2: Visual instruction tuning
# These are template prompts; actual prompts come from dataset
DEFAULT_INSTRUCTION_PROMPT = "この画像を見て、質問に答えてください。"

# System message for conversation format
# Must match the original model's chat_template in tokenizer_config.json
DEFAULT_SYSTEM_MESSAGE = "以下は、タスクを説明する指示です。要求を適切に満たす応答を書きなさい。"

# End-of-turn token for llm-jp-4 (token id=2)
END_OF_TURN_TOKEN = "<|eos|>"

# ============================================================================
# Model Configuration Defaults
# ============================================================================

# SigLIP-v2 model parameters
# These are used when computing expected output dimensions
# Default: Giant-Opt model for better performance
SIGLIP2_GIANT_OPT_PATCH16_384_CONFIG = {
    "hidden_size": 1536,
    "patch_size": 16,
    "image_size": 384,
    "num_patches": 576,  # (384/16) * (384/16) = 24 * 24 = 576
}

# SO400M model config (LLaVA-OneVision standard)
SIGLIP2_SO400M_PATCH14_384_CONFIG = {
    "hidden_size": 1152,
    "patch_size": 14,
    "image_size": 384,
    "num_patches": 729,  # (384/14) rounded -> 27 * 27 = 729
}

# Legacy base model config (for reference)
SIGLIP2_BASE_PATCH32_256_CONFIG = {
    "hidden_size": 768,
    "patch_size": 32,
    "image_size": 256,
    "num_patches": 64,  # (256/32) * (256/32) = 8 * 8 = 64
}

# Default vision encoder (SO400M: LLaVA-OneVision standard, hidden=1152, patch14, 729 patches)
DEFAULT_VISION_TOWER = "google/siglip2-so400m-patch14-384"
DEFAULT_VISION_IMAGE_SIZE = 384
DEFAULT_VISION_PATCH_SIZE = 14

# AnyRes-9 configuration (legacy: fixed 8-corner/edge + 1 global)
ANYRES_9_CONFIG = {
    "num_crops": 9,
    "grid_size": 3,
    "global_weight": 1.0,
    "local_weight": 1.0,
}

# ============================================================================
# LLaVA-OneVision AnyRes Grid Configuration
# ============================================================================

# Default grid pinpoints for dynamic AnyRes (official LLaVA-OneVision)
# Base resolution 384, 6x6 grid = 36 pinpoints up to 2304x2304
DEFAULT_GRID_PINPOINTS = [
    (384, 384), (384, 768), (384, 1152), (384, 1536), (384, 1920), (384, 2304),
    (768, 384), (768, 768), (768, 1152), (768, 1536), (768, 1920), (768, 2304),
    (1152, 384), (1152, 768), (1152, 1152), (1152, 1536), (1152, 1920), (1152, 2304),
    (1536, 384), (1536, 768), (1536, 1152), (1536, 1536), (1536, 1920), (1536, 2304),
    (1920, 384), (1920, 768), (1920, 1152), (1920, 1536), (1920, 1920), (1920, 2304),
    (2304, 384), (2304, 768), (2304, 1152), (2304, 1536), (2304, 1920), (2304, 2304),
]

# Maximum number of grid tiles before feature downsampling (anyres_max_9)
ANYRES_MAX_GRID_TILES = 9

# Default training hyperparameters
# Based on LLaVA-1.5, LLaVA-JP, and other VLM implementations
DEFAULT_TRAIN_CONFIG = {
    # Stage 1-1: Caption pretraining
    "stage1_1": {
        "lr": 1e-3,          # Higher LR for randomly initialized MLP
        "epochs": 1,         # Standard for Stage 1
        "batch_size": 128,   # Effective batch size (reduced from 256 for more optimization steps)
        "warmup_ratio": 0.03,
        "weight_decay": 0.0,
    },
    # Stage 1-2: Instruction tuning
    "stage1_2": {
        "lr": 2e-5,          # Lower LR for fine-tuning
        "epochs": 1,         # 1 epoch is typical
        "batch_size": 128,   # Effective batch size (reduced from 256)
        "warmup_ratio": 0.03,
        "weight_decay": 0.0,
    },
}

# ============================================================================
# Conversation Role Names
# ============================================================================

# Role names for conversation format
# Must match the original model's chat_template: ### 指示 / ### 応答
ROLE_USER = "### 指示"
ROLE_ASSISTANT = "### 応答"
ROLE_SYSTEM = "system"

# Role names for LLaVA-style format (English)
ROLE_HUMAN = "human"
ROLE_GPT = "gpt"

# ============================================================================
# Dataset-specific Constants
# ============================================================================

# STAIR Captions license IDs that are usable for training
# License ID 4: CC BY 2.0 (commercially usable, allows derivatives)
# License ID 5: CC BY-ND 2.0 (NO DERIVATIVES - excluded from training)
STAIR_USABLE_LICENSE_IDS = [4]

# License IDs for evaluation only (ND = No Derivatives, so cannot train but can evaluate)
STAIR_EVAL_LICENSE_IDS = [5]

# Maximum sequence lengths
MAX_SEQ_LENGTH_CAPTION = 512     # For image captioning (shorter captions)
MAX_SEQ_LENGTH_INSTRUCTION = 2048  # For instruction tuning (longer conversations)
