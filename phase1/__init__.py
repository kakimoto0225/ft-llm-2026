# Phase 1: Japanese VLM Pre-training
#
# This package contains a complete pre-training codebase for Japanese VLM training
# using a LLaVA-OneVision-style architecture with:
#
# - Base LLM: llm-jp-4-8b (decoder-only model)
# - Vision Encoder: SigLIP-v2 (google/siglip2-giant-opt-patch16-384)
# - Projector: 2-layer MLP (Linear -> GELU -> Linear)
# - Image Processing: AnyRes-9 (1 global + 8 local crops)
#
# Training Stages:
# - Stage 1-1: Image Caption Pretraining (align vision tokens with LLM)
#     python train_stage1_1.py --llm_path llm-jp/llm-jp-4-8b ...
#     python train_stage1_1_two_phase.py --llm_path llm-jp/llm-jp-4-8b ...
# - Stage 1-2: Visual Instruction Tuning (enable VQA and instruction following)
#     python train_stage1_2.py --llm_path ./outputs/phase1/stage1-1/checkpoint-best ...
#
# References:
# - LLaVA-1.5: https://arxiv.org/abs/2310.03744
# - LLaVA-JP: https://github.com/tosiyuki/LLaVA-JP
# - Training strategy: https://aclanthology.org/2025.findings-emnlp.666.pdf

__version__ = "2.0.0"

# Expose main components
from .models import JapaneseVLM, SigLIP2VisionTower, VisionProjector
from .data import AnyResImageProcessor, CaptionDataset, InstructionDataset
from .utils import IMAGE_TOKEN, IMAGE_END_TOKEN, IGNORE_INDEX
