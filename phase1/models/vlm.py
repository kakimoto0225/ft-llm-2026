#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
vlm.py

Complete Vision-Language Model implementation for Japanese VLM training.

Architecture:
1. Vision Encoder: SigLIP-v2 (optionally with S2-Wrapper or AnyRes)
2. Vision Projector: 2-layer MLP (Linear -> GELU -> Linear)
3. Language Model: llm-jp-4 family LLM

The forward pass:
1. Encode images into patch embeddings using the vision encoder
2. Project embeddings to LLM space using the MLP projector
3. Replace <image> token positions with projected image embeddings
4. Feed the combined sequence to the LLM for next-token prediction

References:
- LLaVA-1.5: https://arxiv.org/abs/2310.03744
- LLaVA-JP: https://github.com/tosiyuki/LLaVA-JP
- Training strategy: https://aclanthology.org/2025.findings-emnlp.666.pdf
"""

import logging
import math
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizer

# PEFT for LoRA support
try:
    from peft import LoraConfig, get_peft_model, TaskType, PeftModel
    PEFT_AVAILABLE = True
except ImportError:
    PEFT_AVAILABLE = False

from .vision_encoder import build_vision_encoder, SigLIP2VisionTower, S2WrapperVisionEncoder
from .projector import build_projector, VisionProjector

try:
    from ..utils.constants import (
        IMAGE_TOKEN, IMAGE_END_TOKEN, IGNORE_INDEX,
        DEFAULT_GRID_PINPOINTS, ANYRES_MAX_GRID_TILES,
    )
    from ..utils.conversation import get_conversation_template
    from ..data.preprocessing import select_best_resolution
except (ImportError, ValueError):
    from utils.constants import (
        IMAGE_TOKEN, IMAGE_END_TOKEN, IGNORE_INDEX,
        DEFAULT_GRID_PINPOINTS, ANYRES_MAX_GRID_TILES,
    )
    from utils.conversation import get_conversation_template
    try:
        from data.preprocessing import select_best_resolution
    except ImportError:
        select_best_resolution = None

logger = logging.getLogger(__name__)


def unpad_image(
    tensor: torch.Tensor,
    original_size: Tuple[int, int],
) -> torch.Tensor:
    """
    Remove padding from a feature map based on the original image's aspect ratio.

    When an image is resized and padded to fit a target grid resolution, the
    padded regions create meaningless features. This function crops the feature
    map to retain only the valid (non-padded) region.

    Follows the official LLaVA-OneVision implementation.

    Args:
        tensor: Feature map in channels-first format [C, H, W]
        original_size: (height, width) of the original image before padding

    Returns:
        Cropped feature map [C, H', W'] with padding removed
    """
    original_height, original_width = original_size
    current_height, current_width = tensor.shape[1], tensor.shape[2]

    original_aspect = original_width / original_height
    current_aspect = current_width / current_height

    if original_aspect > current_aspect:
        # Original is wider: padding was added top/bottom
        scale_factor = current_width / original_width
        new_height = int(round(original_height * scale_factor, 7))
        padding = (current_height - new_height) // 2
        tensor = tensor[:, padding:padding + new_height, :]
    else:
        # Original is taller: padding was added left/right
        scale_factor = current_height / original_height
        new_width = int(round(original_width * scale_factor, 7))
        padding = (current_width - new_width) // 2
        tensor = tensor[:, :, padding:padding + new_width]

    return tensor


class JapaneseVLM(nn.Module):
    """
    Japanese Vision-Language Model combining SigLIP-v2, MLP projector, and llm-jp LLM.

    This model implements a LLaVA-style architecture with:
    - SigLIP-v2 as the vision encoder (frozen by default)
    - 2-layer MLP projector for vision-language alignment
    - llm-jp-4-8b as the language model backbone

    Training modes:
    - Stage 1-1 (Caption Pretraining): Train only projector
    - Stage 1-2 (Instruction Tuning): Train projector + optionally LLM

    The model supports both standard and AnyRes image inputs:
    - Standard: Single image per sample [B, C, H, W]
    - AnyRes-9: Multiple crops per sample [B, 9, C, H, W]
    """

    def __init__(
        self,
        llm_name_or_path: str = "llm-jp/llm-jp-4-8b",
        vision_tower_name: str = "google/siglip2-giant-opt-patch16-384",
        projector_type: str = "mlp2x_gelu",
        tokenizer: Optional[PreTrainedTokenizer] = None,
        freeze_vision_tower: bool = True,
        freeze_llm: bool = True,
        use_s2_wrapper: bool = False,
        s2_scales: Optional[List[float]] = None,
        use_anyres: bool = True,
        num_anyres_crops: int = 9,
        device_map: Optional[str] = None,
        # LoRA parameters for memory-efficient fine-tuning
        use_lora: bool = False,
        lora_r: int = 64,
        lora_alpha: int = 128,
        lora_dropout: float = 0.05,
        lora_target_modules: Optional[List[str]] = None,
        # Pretrained projector path (for Stage 1-2 loading Stage 1-1 checkpoint)
        pretrained_projector_path: Optional[str] = None,
        # Attention implementation for LLM (flash_attention_2, sdpa, eager, or auto)
        attn_implementation: Optional[str] = "auto",
        # Vision encoder layer selection (-2 = second-to-last, per LLaVA-OneVision)
        select_layer: int = -2,
        # Pool vision tokens to this grid size (e.g. 8 -> 8x8=64 tokens). 0 = no pooling.
        vision_pool_size: int = 0,
    ):
        """
        Initialize the VLM.

        Args:
            llm_name_or_path: HuggingFace model ID or path for the LLM
            vision_tower_name: HuggingFace model ID or path for vision encoder
            projector_type: Type of vision projector ("mlp2x_gelu", "linear", etc.)
            tokenizer: Pre-initialized tokenizer (will add special tokens)
            freeze_vision_tower: Whether to freeze vision encoder
            freeze_llm: Whether to freeze LLM backbone
            use_s2_wrapper: Whether to use S2-Wrapper for multi-scale encoding
            s2_scales: Scales for S2-Wrapper
            use_anyres: Whether to expect AnyRes input format
            num_anyres_crops: Number of crops for AnyRes (default 9)
            device_map: Device mapping for model loading
            use_lora: Whether to use LoRA for LLM fine-tuning
            lora_r: LoRA rank (default 64)
            lora_alpha: LoRA alpha scaling factor (default 128)
            lora_dropout: LoRA dropout rate (default 0.05)
            lora_target_modules: Target modules for LoRA (default: all attention + MLP)
            pretrained_projector_path: Path to pretrained projector weights (for Stage 1-2)
            attn_implementation: Attention implementation for LLM. Options:
                - "auto": Try flash_attention_2 → sdpa → eager (recommended)
                - "flash_attention_2": Use Flash Attention 2 (requires flash-attn package)
                - "sdpa": Use PyTorch native Scaled Dot Product Attention (PyTorch 2.0+)
                - "eager": Use standard attention (slowest, always works)
        """
        super().__init__()

        self.pretrained_projector_path = pretrained_projector_path

        self.freeze_vision_tower = freeze_vision_tower
        self.freeze_llm = freeze_llm
        self.use_s2_wrapper = use_s2_wrapper
        self.use_anyres = use_anyres
        self.num_anyres_crops = num_anyres_crops
        self.use_lora = use_lora

        # Store tokenizer
        self.tokenizer = tokenizer

        # ================================================================
        # 1. Load Vision Encoder
        # ================================================================
        logger.info(f"Loading vision encoder: {vision_tower_name}")
        self.vision_tower = build_vision_encoder(
            model_name_or_path=vision_tower_name,
            select_layer=select_layer,
            freeze=freeze_vision_tower,
            use_s2_wrapper=use_s2_wrapper,
            s2_scales=s2_scales,
            device_map=device_map,
        )

        # Get vision hidden size
        if isinstance(self.vision_tower, S2WrapperVisionEncoder):
            vision_hidden_size = self.vision_tower.hidden_size
        else:
            vision_hidden_size = self.vision_tower.hidden_size

        # Log SigLIP loading confirmation
        logger.info(f"✓ Vision encoder loaded successfully: {vision_tower_name}")
        logger.info(f"  - Hidden size: {vision_hidden_size}")
        logger.info(f"  - Frozen: {freeze_vision_tower}")
        if hasattr(self.vision_tower, 'image_size'):
            logger.info(f"  - Image size: {self.vision_tower.image_size}")
        if hasattr(self.vision_tower, 'patch_size'):
            logger.info(f"  - Patch size: {self.vision_tower.patch_size}")

        # ================================================================
        # 2. Load Language Model
        # ================================================================
        logger.info(f"Loading LLM: {llm_name_or_path}")
        self.llm = self._load_llm_with_best_attention(
            llm_name_or_path, device_map, attn_implementation,
        )

        llm_hidden_size = self.llm.config.hidden_size

        # Disable KV cache for training (incompatible with gradient checkpointing
        # and unnecessary overhead during training)
        self.llm.config.use_cache = False

        # Resize embeddings for special tokens (must happen BEFORE LoRA)
        if tokenizer is not None:
            original_vocab_size = self.llm.config.vocab_size
            new_vocab_size = len(tokenizer)
            if original_vocab_size != new_vocab_size:
                logger.info(f"Resizing LLM embeddings: {original_vocab_size} -> {new_vocab_size}")
                self.llm.resize_token_embeddings(new_vocab_size)
                logger.info(f"✓ Embedding resize complete")
            self.image_token_id = tokenizer.convert_tokens_to_ids(IMAGE_TOKEN)
            logger.info(f"Image token ID: {self.image_token_id}")
        else:
            self.image_token_id = None
            logger.warning("No tokenizer provided - embedding resize skipped")

        # Apply LoRA if requested (must be done before freezing decision)
        if use_lora and not freeze_llm:
            if not PEFT_AVAILABLE:
                raise ImportError(
                    "PEFT library is required for LoRA. Install with: pip install peft"
                )

            # Default target modules for common LLM architectures
            if lora_target_modules is None:
                lora_target_modules = [
                    "q_proj", "k_proj", "v_proj", "o_proj",  # Attention
                    "gate_proj", "up_proj", "down_proj",     # MLP (Llama-style)
                ]

            logger.info(f"Applying LoRA to LLM with r={lora_r}, alpha={lora_alpha}")
            logger.info(f"LoRA target modules: {lora_target_modules}")

            lora_config = LoraConfig(
                r=lora_r,
                lora_alpha=lora_alpha,
                target_modules=lora_target_modules,
                lora_dropout=lora_dropout,
                task_type=TaskType.CAUSAL_LM,
                bias="none",
            )

            self.llm = get_peft_model(self.llm, lora_config)

            # Log trainable LoRA parameters
            lora_trainable = sum(p.numel() for p in self.llm.parameters() if p.requires_grad)
            logger.info(f"LoRA trainable parameters: {lora_trainable:,}")

        # Freeze LLM if requested (and not using LoRA)
        elif freeze_llm:
            logger.info("Freezing LLM backbone")
            for param in self.llm.parameters():
                param.requires_grad = False

        # ================================================================
        # 3. Initialize Vision Projector
        # ================================================================
        logger.info(f"Initializing {projector_type} projector: "
                   f"{vision_hidden_size} -> {llm_hidden_size}")
        self.vision_projector = build_projector(
            projector_type=projector_type,
            vision_hidden_size=vision_hidden_size,
            llm_hidden_size=llm_hidden_size,
        )

        # Load pretrained projector weights if provided (for Stage 1-2)
        if pretrained_projector_path is not None:
            import os
            if os.path.exists(pretrained_projector_path):
                logger.info(f"Loading pretrained projector from: {pretrained_projector_path}")
                projector_state = torch.load(pretrained_projector_path, map_location="cpu")
                self.vision_projector.load_state_dict(projector_state)
                logger.info(f"✓ Pretrained projector loaded successfully")
            else:
                logger.warning(f"Pretrained projector path not found: {pretrained_projector_path}")

        # Store dimensions
        self.vision_hidden_size = vision_hidden_size
        self.llm_hidden_size = llm_hidden_size

        # LLaVA-OneVision: learned newline token for spatial row separation
        embed_std = 1.0 / math.sqrt(llm_hidden_size)
        self.image_newline = nn.Parameter(
            torch.randn(llm_hidden_size) * embed_std
        )

        # AnyRes grid configuration
        self.anyres_max_grid_tiles = num_anyres_crops  # reuse existing param as max tiles
        self.grid_pinpoints = DEFAULT_GRID_PINPOINTS

        # Vision token pooling (optional, not used in standard pipeline)
        self.vision_pool_size = vision_pool_size
        if vision_pool_size > 0:
            self.vision_pool = nn.AdaptiveAvgPool2d(vision_pool_size)
            logger.info(f"Vision token pooling enabled: {self.vision_tower.num_patches} -> {vision_pool_size**2} tokens")

        # Log trainable parameters
        self._log_trainable_params()

    @staticmethod
    def _load_llm_with_best_attention(
        llm_name_or_path: str,
        device_map: Optional[str],
        attn_implementation: Optional[str] = "auto",
    ):
        """Load LLM with the best available attention implementation.

        Tries flash_attention_2 → sdpa → eager, logging which one was selected.
        This significantly speeds up training with long sequences (e.g. AnyRes-9).
        """
        base_kwargs = dict(
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
            device_map=device_map,
        )

        if attn_implementation and attn_implementation != "auto":
            # User explicitly requested a specific implementation
            logger.info(f"Loading LLM with attn_implementation={attn_implementation}")
            return AutoModelForCausalLM.from_pretrained(
                llm_name_or_path,
                attn_implementation=attn_implementation,
                **base_kwargs,
            )

        # Auto mode: try best available
        for impl in ["flash_attention_2", "sdpa"]:
            try:
                model = AutoModelForCausalLM.from_pretrained(
                    llm_name_or_path,
                    attn_implementation=impl,
                    **base_kwargs,
                )
                logger.info(f"LLM loaded with attn_implementation={impl}")
                return model
            except Exception as e:
                logger.info(f"attn_implementation={impl} not available: {e}")
                continue

        # Fallback to default (eager)
        logger.info("Loading LLM with default (eager) attention")
        return AutoModelForCausalLM.from_pretrained(
            llm_name_or_path,
            **base_kwargs,
        )

    def _log_trainable_params(self):
        """Log information about trainable parameters."""
        vision_params = sum(p.numel() for p in self.vision_tower.parameters() if p.requires_grad)
        projector_params = sum(p.numel() for p in self.vision_projector.parameters() if p.requires_grad)
        llm_params = sum(p.numel() for p in self.llm.parameters() if p.requires_grad)

        logger.info(f"Trainable parameters:")
        logger.info(f"  Vision encoder: {vision_params:,}")
        logger.info(f"  Projector: {projector_params:,}")
        logger.info(f"  LLM: {llm_params:,}")
        logger.info(f"  Total: {vision_params + projector_params + llm_params:,}")

    def encode_images(self, images: torch.Tensor) -> torch.Tensor:
        """
        Encode images using vision encoder and projector.

        Args:
            images: Input images
                   - Standard: [B, C, H, W]
                   - AnyRes: [B, num_crops, C, H, W]

        Returns:
            Projected image features [B, num_tokens, llm_hidden_size]
        """
        # Forward through vision encoder
        # When frozen (Stage 1-1): use no_grad for memory efficiency
        # When trainable (Stage 1-2 with vision_lr > 0): allow gradients to flow
        if self.freeze_vision_tower:
            with torch.no_grad():
                image_features = self.vision_tower(images)
        else:
            image_features = self.vision_tower(images)

        # Cast to projector's dtype before projection (handles float32 -> bfloat16)
        projector_dtype = next(self.vision_projector.parameters()).dtype
        image_features = image_features.to(projector_dtype)

        # Project to LLM embedding space
        image_features = self.vision_projector(image_features)

        # Pool vision tokens to reduce sequence length (e.g. 729 -> 64)
        if self.vision_pool_size > 0 and image_features.dim() == 3:
            B, N, D = image_features.shape
            H = W = int(N ** 0.5)
            if H * W == N:
                image_features = image_features.view(B, H, W, D).permute(0, 3, 1, 2)  # [B, D, H, W]
                image_features = self.vision_pool(image_features)  # [B, D, pool, pool]
                image_features = image_features.permute(0, 2, 3, 1).reshape(B, -1, D)  # [B, pool^2, D]

        return image_features

    def encode_images_variable(
        self,
        images: torch.Tensor,
        num_image_patches: List[int],
    ) -> List[torch.Tensor]:
        """
        Encode images with variable crop counts per image (LLaVA-OneVision style).

        Instead of assuming all images have the same number of crops, this method
        handles per-image variable crop counts by flattening valid crops, processing
        them in one batch, and splitting the results.

        Args:
            images: Padded tensor [B, max_crops, C, H, W]
            num_image_patches: Actual crop count per image (length B)

        Returns:
            List of [num_crops_i, num_vision_patches, llm_hidden_size] per image
        """
        batch_size = images.shape[0]

        # Collect only valid crops into a single flat tensor
        valid_crops = []
        for i in range(batch_size):
            valid_crops.append(images[i, :num_image_patches[i]])
        all_crops = torch.cat(valid_crops, dim=0)  # [total_crops, C, H, W]

        # Forward through vision encoder (4D input path)
        if self.freeze_vision_tower:
            with torch.no_grad():
                features = self.vision_tower(all_crops)
        else:
            features = self.vision_tower(all_crops)

        # Project to LLM embedding space
        projector_dtype = next(self.vision_projector.parameters()).dtype
        features = features.to(projector_dtype)
        features = self.vision_projector(features)  # [total_crops, num_patches, llm_hidden]

        # Split back into per-image lists
        result = []
        offset = 0
        for n in num_image_patches:
            result.append(features[offset:offset + n])  # [n_i, num_patches, llm_hidden]
            offset += n

        return result

    def pack_image_features(
        self,
        image_features_list: List[torch.Tensor],
        image_sizes: List[Tuple[int, int]],
    ) -> List[torch.Tensor]:
        """
        Pack per-image features with spatial coherence (LLaVA-OneVision style).

        For each image:
        1. Separate base (global thumbnail) from grid (local tile) features
        2. Reshape grid features into a 2D spatial map
        3. Remove padding artifacts via unpad_image()
        4. Downsample if grid exceeds anyres_max_grid_tiles
        5. Append learned image_newline token at end of each spatial row
        6. Flatten and prepend base features

        Args:
            image_features_list: List of [num_crops_i, num_patches, hidden] per image
            image_sizes: List of (height, width) original sizes per image

        Returns:
            List of [variable_seq_len, hidden] per image
        """
        num_patches_per_side = int(math.sqrt(image_features_list[0].shape[1]))
        patch_size = self.vision_tower.image_size  # 384

        packed = []

        for features, orig_size in zip(image_features_list, image_sizes):
            num_crops = features.shape[0]
            hidden_size = features.shape[-1]

            if num_crops == 1:
                # Only global thumbnail: return as-is
                packed.append(features[0])  # [num_patches, hidden]
                continue

            # Separate base (index 0) from grid tiles (index 1..N)
            base_features = features[0]  # [num_patches, hidden]
            grid_features = features[1:]  # [num_grid_tiles, num_patches, hidden]

            # Determine grid shape from original image size
            orig_h, orig_w = orig_size
            # select_best_resolution expects (width, height)
            best_resolution = select_best_resolution(
                (orig_w, orig_h), self.grid_pinpoints
            )
            grid_w = best_resolution[0] // patch_size  # num tile columns
            grid_h = best_resolution[1] // patch_size  # num tile rows

            # Reshape grid features into 2D spatial layout
            # [grid_h * grid_w, patches_per_side^2, hidden]
            # -> [grid_h, grid_w, patches_per_side, patches_per_side, hidden]
            grid_features = grid_features.view(
                grid_h, grid_w, num_patches_per_side, num_patches_per_side, hidden_size
            )
            # Permute: [hidden, grid_h, patches_per_side, grid_w, patches_per_side]
            grid_features = grid_features.permute(4, 0, 2, 1, 3).contiguous()
            # Flatten spatial: [hidden, grid_h*patches_per_side, grid_w*patches_per_side]
            grid_features = grid_features.flatten(1, 2).flatten(2, 3)

            # Unpad: remove features corresponding to padding
            grid_features = unpad_image(grid_features, (orig_h, orig_w))

            # Downsample if grid tiles exceed max
            num_grid_tiles = grid_w * grid_h
            if num_grid_tiles > self.anyres_max_grid_tiles:
                curr_h, curr_w = grid_features.shape[1], grid_features.shape[2]
                max_tokens = self.anyres_max_grid_tiles * (num_patches_per_side ** 2)
                ratio = math.sqrt(curr_h * curr_w / max_tokens)
                if ratio > 1.1:
                    target_h = max(1, int(curr_h / ratio))
                    target_w = max(1, int(curr_w / ratio))
                    grid_features = F.interpolate(
                        grid_features.unsqueeze(0).float(),
                        size=(target_h, target_w),
                        mode='bilinear',
                        align_corners=False,
                    ).to(features.dtype).squeeze(0)

            # Add image_newline at end of each row (extra column)
            h, w = grid_features.shape[1], grid_features.shape[2]
            newline = self.image_newline[:, None, None].expand(hidden_size, h, 1)
            grid_features = torch.cat([grid_features, newline], dim=2)  # [hidden, h, w+1]

            # Flatten to sequence: [h*(w+1), hidden]
            grid_flat = grid_features.flatten(1, 2).transpose(0, 1)

            # Prepend base features (no newline for base)
            packed.append(torch.cat([base_features, grid_flat], dim=0))

        return packed

    def _get_text_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        Get word embeddings from the LLM.

        Args:
            input_ids: Token IDs [B, L]

        Returns:
            Word embeddings [B, L, hidden_size]
        """
        return self.llm.get_input_embeddings()(input_ids)

    def _prepare_inputs_labels_for_multimodal(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor,
        images: torch.Tensor,
        image_sizes: Optional[List[Tuple[int, int]]] = None,
        num_image_patches: Optional[List[int]] = None,
        max_seq_length: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Prepare inputs by replacing <image> tokens with image embeddings.

        Supports two paths:
        - LLaVA-OneVision path (when image_sizes and num_image_patches are provided):
          Variable crops per image, spatial feature packing with unpad + newline.
        - Legacy path (when image_sizes is None):
          Flat concatenation of all crop features (backward compatible).

        Args:
            input_ids: Input token IDs [B, L]
            attention_mask: Attention mask [B, L]
            labels: Target labels [B, L]
            images: Input images [B, max_crops, C, H, W] or [B, C, H, W]
            image_sizes: List of (height, width) per image (LLaVA-OneVision path)
            num_image_patches: List of actual crop counts per image

        Returns:
            Tuple of (inputs_embeds, attention_mask, labels) with image tokens replaced
        """
        batch_size = input_ids.shape[0]
        device = input_ids.device
        dtype = self.llm.dtype

        # Get text embeddings
        text_embeddings = self._get_text_embeddings(input_ids)

        # Encode images and get per-sample features
        if image_sizes is not None and num_image_patches is not None:
            # LLaVA-OneVision path: variable crops with spatial packing
            features_list = self.encode_images_variable(images, num_image_patches)
            packed_features = self.pack_image_features(features_list, image_sizes)
            # packed_features: List of [variable_len, hidden] per image
        else:
            # Legacy path: flat concatenation
            image_features = self.encode_images(images)  # [B, num_tokens, hidden_size]
            packed_features = [image_features[i] for i in range(batch_size)]

        # Process each sample in batch
        new_embeddings_list = []
        new_labels_list = []
        new_attention_mask_list = []

        for batch_idx in range(batch_size):
            cur_input_ids = input_ids[batch_idx]
            cur_embeddings = text_embeddings[batch_idx]
            cur_labels = labels[batch_idx]
            cur_attention_mask = attention_mask[batch_idx]
            cur_image_features = packed_features[batch_idx]  # [var_len, hidden_size]
            num_image_tokens = cur_image_features.shape[0]

            # Find <image> token position
            image_token_positions = (cur_input_ids == self.image_token_id).nonzero(as_tuple=True)[0]

            if len(image_token_positions) == 0:
                # No image token - use text embeddings as-is
                new_embeddings_list.append(cur_embeddings)
                new_labels_list.append(cur_labels)
                new_attention_mask_list.append(cur_attention_mask)
                continue

            # Get first <image> token position
            image_pos = image_token_positions[0].item()

            # Split embeddings at image position
            before_image = cur_embeddings[:image_pos]
            after_image = cur_embeddings[image_pos + 1:]

            # Concatenate: before + image_features + after
            new_embeddings = torch.cat([
                before_image,
                cur_image_features.to(dtype),
                after_image,
            ], dim=0)
            new_embeddings_list.append(new_embeddings)

            # Update labels: use IGNORE_INDEX for image positions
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

            # Update attention mask
            before_mask = cur_attention_mask[:image_pos]
            after_mask = cur_attention_mask[image_pos + 1:]
            image_mask = torch.ones(num_image_tokens, dtype=cur_attention_mask.dtype, device=device)
            new_attention_mask = torch.cat([before_mask, image_mask, after_mask], dim=0)
            new_attention_mask_list.append(new_attention_mask)

        # Truncate sequences that exceed max_seq_length (after image token expansion)
        if max_seq_length is not None:
            for i in range(len(new_embeddings_list)):
                if new_embeddings_list[i].shape[0] > max_seq_length:
                    new_embeddings_list[i] = new_embeddings_list[i][:max_seq_length]
                    new_labels_list[i] = new_labels_list[i][:max_seq_length]
                    new_attention_mask_list[i] = new_attention_mask_list[i][:max_seq_length]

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

        # Stack into batched tensors
        inputs_embeds = torch.stack(padded_embeddings, dim=0)
        labels = torch.stack(padded_labels, dim=0)
        attention_mask = torch.stack(padded_attention_mask, dim=0)

        return inputs_embeds, attention_mask, labels

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor,
        pixel_values: torch.Tensor,
        image_sizes: Optional[List[Tuple[int, int]]] = None,
        num_image_patches: Optional[List[int]] = None,
        max_seq_length: Optional[int] = None,
        return_dict: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass for training.

        Args:
            input_ids: Input token IDs [B, L]
            attention_mask: Attention mask [B, L]
            labels: Target labels [B, L]
            pixel_values: Images [B, max_crops, C, H, W] or [B, C, H, W]
            image_sizes: List of (height, width) per image for LLaVA-OneVision packing
            num_image_patches: List of actual crop counts per image
            max_seq_length: Maximum sequence length after image token expansion.
                If None, no truncation is applied.
            return_dict: Whether to return a dict

        Returns:
            Dict with 'loss' and 'logits' keys
        """
        # Prepare multimodal inputs
        inputs_embeds, attention_mask, labels = self._prepare_inputs_labels_for_multimodal(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            images=pixel_values,
            image_sizes=image_sizes,
            num_image_patches=num_image_patches,
            max_seq_length=max_seq_length,
        )

        # Forward through LLM
        outputs = self.llm(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            labels=labels,
            return_dict=True,
        )

        if return_dict:
            return {
                'loss': outputs.loss,
                'logits': outputs.logits,
            }
        return outputs.loss, outputs.logits

    @torch.no_grad()
    def generate(
        self,
        pixel_values: torch.Tensor,
        prompt: str,
        max_new_tokens: int = 256,
        repetition_penalty: float = 1.2,
        no_repeat_ngram_size: int = 3,
        image_sizes: Optional[List[Tuple[int, int]]] = None,
        num_image_patches: Optional[List[int]] = None,
        **generate_kwargs,
    ) -> str:
        """
        Generate text for an image.

        Args:
            pixel_values: Processed image tensor [1, num_crops, C, H, W] or [1, C, H, W]
            prompt: Text prompt for generation
            max_new_tokens: Maximum tokens to generate
            repetition_penalty: Penalty for repeating tokens (>1.0 reduces repetition)
            no_repeat_ngram_size: Prevent repetition of n-grams of this size
            image_sizes: List of (height, width) per image for LLaVA-OneVision packing
            num_image_patches: List of actual crop counts per image
            **generate_kwargs: Additional generation arguments

        Returns:
            Generated text string
        """
        device = next(self.parameters()).device

        # Format prompt using the same conversation template as training
        conv = get_conversation_template("llm-jp")
        conv.append_message(conv.roles[0], f"{IMAGE_TOKEN}\n{prompt}")
        conv.append_message(conv.roles[1], None)  # Empty assistant turn for generation
        prompt_with_image = conv.get_prompt()

        inputs = self.tokenizer(
            prompt_with_image,
            return_tensors="pt",
            padding=True,
        ).to(device)

        # Get text embeddings
        text_embeddings = self._get_text_embeddings(inputs.input_ids)
        dtype = text_embeddings.dtype

        # Encode image: use LLaVA-OneVision path if metadata provided
        if image_sizes is not None and num_image_patches is not None:
            features_list = self.encode_images_variable(
                pixel_values.to(device), num_image_patches
            )
            packed = self.pack_image_features(features_list, image_sizes)
            image_features_flat = packed[0].to(dtype)  # [var_len, hidden]
        else:
            image_features = self.encode_images(pixel_values.to(device))
            image_features_flat = image_features[0].to(dtype)

        num_image_tokens = image_features_flat.shape[0]

        # Find and replace image token
        image_token_positions = (inputs.input_ids[0] == self.image_token_id).nonzero(as_tuple=True)[0]
        if image_token_positions.numel() == 0:
            logger.warning(
                f"<image> token (id={self.image_token_id}) not found in input_ids. "
                f"Falling back to text-only generation."
            )
            outputs = self.llm.generate(
                input_ids=inputs.input_ids,
                attention_mask=inputs.attention_mask,
                max_new_tokens=max_new_tokens,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
            prompt_len = inputs.input_ids.shape[1]
            gen_ids = outputs[0][prompt_len:]
            return self.tokenizer.decode(gen_ids, skip_special_tokens=True)

        image_pos = image_token_positions[0].item()

        before_image = text_embeddings[0, :image_pos]
        after_image = text_embeddings[0, image_pos + 1:]

        new_embeddings = torch.cat([
            before_image,
            image_features_flat,
            after_image,
        ], dim=0).unsqueeze(0)

        # Update attention mask
        before_mask = inputs.attention_mask[0, :image_pos]
        after_mask = inputs.attention_mask[0, image_pos + 1:]
        image_mask = torch.ones(num_image_tokens, dtype=inputs.attention_mask.dtype, device=device)
        new_attention_mask = torch.cat([before_mask, image_mask, after_mask], dim=0).unsqueeze(0)

        # Generate with repetition penalty to prevent loops
        gen_config = {
            'repetition_penalty': repetition_penalty,
            'no_repeat_ngram_size': no_repeat_ngram_size,
        }
        gen_config.update(generate_kwargs)

        outputs = self.llm.generate(
            inputs_embeds=new_embeddings,
            attention_mask=new_attention_mask,
            max_new_tokens=max_new_tokens,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
            **gen_config,
        )

        # When using inputs_embeds, HF generate() returns only the newly
        # generated tokens (no prompt echo). Decode everything returned.
        return self.tokenizer.decode(outputs[0], skip_special_tokens=True)

    def generate_from_ids(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        pixel_values: torch.Tensor,
        max_new_tokens: int = 256,
        repetition_penalty: float = 1.2,
        no_repeat_ngram_size: int = 3,
        image_sizes: Optional[List[Tuple[int, int]]] = None,
        num_image_patches: Optional[List[int]] = None,
        **generate_kwargs,
    ) -> str:
        """
        Generate text from pre-tokenized input_ids (already templated).

        Unlike generate(), this method does NOT re-apply the conversation
        template. Use this when input_ids already contain the full prompt
        with <image> token and template formatting.

        Args:
            input_ids: Pre-tokenized prompt [1, seq_len] (must contain <image> token)
            attention_mask: Attention mask [1, seq_len]
            pixel_values: Processed image tensor [1, num_crops, C, H, W] or [1, C, H, W]
            max_new_tokens: Maximum tokens to generate
            image_sizes: List of (height, width) per image for LLaVA-OneVision packing
            num_image_patches: List of actual crop counts per image

        Returns:
            Generated text string
        """
        device = next(self.parameters()).device
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)

        # Get text embeddings
        text_embeddings = self._get_text_embeddings(input_ids)
        dtype = text_embeddings.dtype

        # Encode image: use LLaVA-OneVision path if metadata provided
        if image_sizes is not None and num_image_patches is not None:
            features_list = self.encode_images_variable(
                pixel_values.to(device), num_image_patches
            )
            packed = self.pack_image_features(features_list, image_sizes)
            image_features_flat = packed[0].to(dtype)
        else:
            image_features = self.encode_images(pixel_values.to(device))
            image_features_flat = image_features[0].to(dtype)

        num_image_tokens = image_features_flat.shape[0]

        # Find <image> token position
        image_token_positions = (input_ids[0] == self.image_token_id).nonzero(as_tuple=True)[0]
        if image_token_positions.numel() == 0:
            outputs = self.llm.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
            gen_ids = outputs[0][input_ids.shape[1]:]
            return self.tokenizer.decode(gen_ids, skip_special_tokens=True)

        image_pos = image_token_positions[0].item()

        # Replace <image> token with image features
        before_image = text_embeddings[0, :image_pos]
        after_image = text_embeddings[0, image_pos + 1:]
        new_embeddings = torch.cat([
            before_image, image_features_flat, after_image,
        ], dim=0).unsqueeze(0)

        before_mask = attention_mask[0, :image_pos]
        after_mask = attention_mask[0, image_pos + 1:]
        image_mask = torch.ones(num_image_tokens, dtype=attention_mask.dtype, device=device)
        new_attention_mask = torch.cat([before_mask, image_mask, after_mask], dim=0).unsqueeze(0)

        gen_config = {
            'repetition_penalty': repetition_penalty,
            'no_repeat_ngram_size': no_repeat_ngram_size,
        }
        gen_config.update(generate_kwargs)

        outputs = self.llm.generate(
            inputs_embeds=new_embeddings,
            attention_mask=new_attention_mask,
            max_new_tokens=max_new_tokens,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
            **gen_config,
        )

        # When using inputs_embeds, generate() returns ONLY the newly generated
        # tokens (no prompt echo). Decode everything returned.
        return self.tokenizer.decode(outputs[0], skip_special_tokens=True)

    def save_pretrained(self, save_directory: str):
        """
        Save the model components.

        Saves:
        - Vision projector weights
        - Tokenizer
        - LLM (if not frozen during training, including LoRA adapters)
        - Configuration
        """
        import os
        import json

        os.makedirs(save_directory, exist_ok=True)

        # Save projector
        projector_path = os.path.join(save_directory, "mm_projector.bin")
        torch.save(self.vision_projector.state_dict(), projector_path)

        # Save image_newline parameter
        newline_path = os.path.join(save_directory, "image_newline.bin")
        torch.save({"image_newline": self.image_newline.data}, newline_path)

        # Save tokenizer
        if self.tokenizer is not None:
            self.tokenizer.save_pretrained(save_directory)

        # Save vision encoder if it was trained
        if not self.freeze_vision_tower:
            vision_dir = os.path.join(save_directory, "vision_tower")
            self.vision_tower.vision_tower.save_pretrained(vision_dir)
            logger.info(f"Vision encoder saved to {vision_dir}")

        # Save LLM if it was trained (includes LoRA adapters if used)
        if not self.freeze_llm:
            # For LoRA models, save_pretrained saves only the LoRA weights
            self.llm.save_pretrained(save_directory)
            if self.use_lora:
                logger.info(f"LoRA adapters saved to {save_directory}")

        # Save config
        config = {
            "vision_hidden_size": self.vision_hidden_size,
            "llm_hidden_size": self.llm_hidden_size,
            "use_s2_wrapper": self.use_s2_wrapper,
            "use_anyres": self.use_anyres,
            "num_anyres_crops": self.num_anyres_crops,
            "anyres_max_grid_tiles": self.anyres_max_grid_tiles,
            "freeze_vision_tower": self.freeze_vision_tower,
            "freeze_llm": self.freeze_llm,
            "use_lora": self.use_lora,
        }
        with open(os.path.join(save_directory, "vlm_config.json"), "w") as f:
            json.dump(config, f, indent=2)

        logger.info(f"Model saved to {save_directory}")

    @classmethod
    def from_pretrained(
        cls,
        model_path: str,
        llm_name_or_path: str,
        vision_tower_name: str,
        tokenizer: PreTrainedTokenizer,
        **kwargs,
    ) -> "JapaneseVLM":
        """
        Load a pretrained VLM.

        Args:
            model_path: Path to saved model
            llm_name_or_path: LLM model ID (for loading base LLM)
            vision_tower_name: Vision encoder model ID
            tokenizer: Tokenizer instance
            **kwargs: Additional arguments

        Returns:
            Loaded JapaneseVLM instance
        """
        import os
        import json

        # Load config
        config_path = os.path.join(model_path, "vlm_config.json")
        if os.path.exists(config_path):
            with open(config_path, "r") as f:
                config = json.load(f)
            # Filter out non-init parameters (these are computed internally)
            init_params = {
                "use_s2_wrapper", "use_anyres", "num_anyres_crops",
                "freeze_vision_tower", "freeze_llm", "projector_type",
                "s2_scales", "device_map",
            }
            for key, value in config.items():
                if key in init_params and key not in kwargs:
                    kwargs[key] = value

        # Use local vision_tower if available (avoids redundant HF download)
        vision_dir = os.path.join(model_path, "vision_tower")
        if os.path.exists(vision_dir):
            logger.info(f"Using local vision encoder from {vision_dir}")
            vision_tower_name = vision_dir

        # Create model
        model = cls(
            llm_name_or_path=llm_name_or_path,
            vision_tower_name=vision_tower_name,
            tokenizer=tokenizer,
            **kwargs,
        )

        # Load projector weights
        projector_path = os.path.join(model_path, "mm_projector.bin")
        if os.path.exists(projector_path):
            projector_state = torch.load(projector_path, map_location="cpu")
            model.vision_projector.load_state_dict(projector_state)
            logger.info(f"Loaded projector from {projector_path}")

        # Load image_newline if available (backward compat: skip if not found)
        newline_path = os.path.join(model_path, "image_newline.bin")
        if os.path.exists(newline_path):
            state = torch.load(newline_path, map_location="cpu")
            model.image_newline.data = state["image_newline"]
            logger.info(f"Loaded image_newline from {newline_path}")

        return model
