#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
vision_encoder.py

Vision encoder wrapper for SigLIP-v2 with support for:
- Standard single-image encoding
- AnyRes multi-crop encoding
- S2-Wrapper multi-scale encoding

The vision encoder extracts visual features from images that are then
projected into the LLM's embedding space.

References:
- SigLIP: https://arxiv.org/abs/2303.15343
- SigLIP-v2: google/siglip2-base-patch32-256
"""

import logging
import math
from typing import List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import (
    AutoModel,
    AutoConfig,
    AutoImageProcessor,
)

logger = logging.getLogger(__name__)


class SigLIP2VisionTower(nn.Module):
    """
    Vision encoder wrapper for SigLIP-v2.

    This class wraps the Siglip2VisionModel and provides:
    - Standard forward pass for single images
    - Support for AnyRes multi-crop inputs
    - Feature extraction from specified layers

    The vision tower extracts patch embeddings from images which are then
    passed through a projector to align with the LLM's embedding space.

    Attributes:
        vision_tower: The underlying SigLIP-v2 vision model
        image_processor: Image preprocessing pipeline
        hidden_size: Dimension of output features
        select_layer: Which transformer layer to extract features from
    """

    def __init__(
        self,
        model_name_or_path: str = "google/siglip2-giant-opt-patch16-384",
        select_layer: int = -2,
        freeze: bool = True,
        device_map: Optional[str] = None,
    ):
        """
        Initialize the vision encoder.

        Args:
            model_name_or_path: HuggingFace model ID or local path
            select_layer: Which layer to extract features from
                         -1 = last layer, -2 = second to last, etc.
            freeze: Whether to freeze the vision encoder weights
            device_map: Device mapping for model loading
        """
        super().__init__()

        self.model_name_or_path = model_name_or_path
        self.select_layer = select_layer

        # Load vision model
        logger.info(f"Loading SigLIP-v2 vision encoder from {model_name_or_path}")

        self.config = AutoConfig.from_pretrained(
            model_name_or_path,
            trust_remote_code=True,
        )
        self.vision_tower = AutoModel.from_pretrained(
            model_name_or_path,
            torch_dtype=torch.bfloat16,
            device_map=device_map,
            ignore_mismatched_sizes=True,  # Handle SigLIP2 text head shape mismatch
            trust_remote_code=True,
        )
        try:
            self.image_processor = AutoImageProcessor.from_pretrained(
                model_name_or_path,
                trust_remote_code=True,
            )
        except Exception as e:
            logger.warning(f"AutoImageProcessor failed: {e}. Using CLIPImageProcessor fallback.")
            from transformers import CLIPImageProcessor
            img_size = self._detect_image_size_from_config()
            self.image_processor = CLIPImageProcessor(
                size={"height": img_size, "width": img_size},
                crop_size={"height": img_size, "width": img_size},
            )

        # Detect model type for different forward patterns
        # SigLIP2 models have get_image_features() but return patch-level features
        # (BaseModelOutputWithPooling with last_hidden_state), unlike true CLIP models
        # which return a single pooled embedding vector per image.
        self.is_clip_model = hasattr(self.vision_tower, 'get_image_features')
        # Detect SigLIP2 from path name, model config, or architecture class name
        model_type = getattr(self.config, 'model_type', '')
        arch_name = type(self.vision_tower).__name__.lower()
        self.is_siglip2 = (
            'siglip2' in model_name_or_path.lower()
            or 'siglip-v2' in model_name_or_path.lower()
            or 'siglip2' in model_type.lower()
            or 'siglip2' in arch_name
        )
        if self.is_clip_model:
            if self.is_siglip2:
                logger.info("Detected SigLIP2 model (uses get_image_features() but returns patch-level features)")
            else:
                logger.info("Detected CLIP-style model with get_image_features()")

        # Extract configuration (handle nested vision_config for SigLIP2 models)
        # SigLIP2 models have vision_config nested under the main config
        vision_config = getattr(self.config, 'vision_config', None)
        if vision_config is None:
            vision_config = self.config

        # Get hidden_size with multiple fallbacks for different model architectures
        self.hidden_size = getattr(vision_config, 'hidden_size', None)
        if self.hidden_size is None:
            # Try CLIP-specific: projection_dim or embed_dim
            self.hidden_size = getattr(self.config, 'projection_dim', None)
        if self.hidden_size is None:
            self.hidden_size = getattr(self.config, 'embed_dim', None)
        if self.hidden_size is None:
            # Try to get from vision_encoder config (Line Yahoo CLIP)
            if hasattr(self.config, 'vision_encoder_config'):
                vec = self.config.vision_encoder_config
                if hasattr(vec, 'embed_dim'):
                    self.hidden_size = vec.embed_dim
                elif hasattr(vec, 'neck_config') and hasattr(vec.neck_config, 'out_channels'):
                    self.hidden_size = vec.neck_config.out_channels
        if self.hidden_size is None:
            # Try to get from the actual vision model
            if hasattr(self.vision_tower, 'vision_model') and hasattr(self.vision_tower.vision_model, 'config'):
                self.hidden_size = self.vision_tower.vision_model.config.hidden_size
            else:
                raise ValueError(f"Cannot determine hidden_size from config: {self.config}")

        self.patch_size = getattr(vision_config, 'patch_size', None)
        self.image_size = getattr(vision_config, 'image_size', None)

        # Fallback: detect from backbone_config (e.g. CLYP models using timm)
        if self.patch_size is None or self.image_size is None:
            detected_size, detected_patch = self._parse_backbone_model_name()
            if self.image_size is None:
                self.image_size = detected_size
            if self.patch_size is None:
                self.patch_size = detected_patch

        # Calculate num_patches based on model type:
        # - True CLIP models: single embedding per image (num_patches=1)
        # - SigLIP/SigLIP2 models: patch-level features (num_patches = (image_size/patch_size)^2)
        if self.is_clip_model and not self.is_siglip2:
            self.num_patches = 1
        else:
            self.num_patches = (self.image_size // self.patch_size) ** 2

        logger.info(f"Vision encoder config: hidden_size={self.hidden_size}, "
                   f"patch_size={self.patch_size}, image_size={self.image_size}, "
                   f"num_patches={self.num_patches}, is_clip={self.is_clip_model}")

        # Freeze if requested
        if freeze:
            self.freeze()

    def _parse_backbone_model_name(self) -> Tuple[int, int]:
        """
        Parse image_size and patch_size from timm backbone model name.

        For CLYP models, the config has vision_encoder_config.backbone_config.model_name
        like 'eva02_base_patch16_clip_224' -> patch_size=16, image_size=224.

        Returns:
            (image_size, patch_size) tuple with defaults (384, 16) for unparseable names.
        """
        import re
        model_name = None
        if hasattr(self.config, 'vision_encoder_config'):
            vec = self.config.vision_encoder_config
            if hasattr(vec, 'backbone_config') and hasattr(vec.backbone_config, 'model_name'):
                model_name = vec.backbone_config.model_name

        image_size, patch_size = 384, 16  # defaults
        if model_name:
            # Match patterns like "patch16" and trailing "_224"
            patch_match = re.search(r'patch(\d+)', model_name)
            if patch_match:
                patch_size = int(patch_match.group(1))
            size_match = re.search(r'_(\d{3,4})$', model_name)
            if size_match:
                image_size = int(size_match.group(1))
            logger.info(f"Parsed backbone '{model_name}': image_size={image_size}, patch_size={patch_size}")

        return image_size, patch_size

    def _detect_image_size_from_config(self) -> int:
        """Detect image_size for CLIPImageProcessor fallback."""
        size, _ = self._parse_backbone_model_name()
        return size

    def freeze(self):
        """Freeze all parameters in the vision encoder."""
        for param in self.vision_tower.parameters():
            param.requires_grad = False
        logger.info("Vision encoder frozen")

    def unfreeze(self):
        """Unfreeze all parameters in the vision encoder."""
        for param in self.vision_tower.parameters():
            param.requires_grad = True
        logger.info("Vision encoder unfrozen")

    @torch.no_grad()
    def forward_single(self, images: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for a single batch of images.

        Args:
            images: Tensor of shape [B, C, H, W]

        Returns:
            Tensor of shape [B, num_patches, hidden_size]
            (For CLIP models: [B, 1, hidden_size])
        """
        if self.is_clip_model:
            # CLIP-style models (Line Yahoo CLIP, OpenAI CLIP, SigLIP2, etc.)
            features = self.vision_tower.get_image_features(pixel_values=images)
            # Some models (SigLIP2) return BaseModelOutputWithPooling instead of tensor
            if not isinstance(features, torch.Tensor):
                features = features.last_hidden_state if hasattr(features, 'last_hidden_state') else features.pooler_output
            if features.dim() == 2:
                features = features.unsqueeze(1)  # [B, 1, hidden_size]
            return features

        # SigLIP models expect pixel_values as keyword argument
        # Handle both SiglipModel (has vision_model) and SiglipVisionModel
        vision_model = getattr(self.vision_tower, 'vision_model', self.vision_tower)
        outputs = vision_model(
            pixel_values=images,
            output_hidden_states=True,
            return_dict=True,
        )

        # Select features from specified layer
        if self.select_layer == -1:
            # Use last hidden state directly
            features = outputs.last_hidden_state
        else:
            # Use specific hidden layer
            features = outputs.hidden_states[self.select_layer]

        return features

    def forward(
        self,
        images: torch.Tensor,
        output_hidden_states: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Tuple[torch.Tensor, ...]]]:
        """
        Forward pass supporting both single images and AnyRes multi-crop inputs.

        For AnyRes inputs, images should have shape [B, num_crops, C, H, W]
        where num_crops is the number of image patches (e.g., 9 for AnyRes-9).

        The outputs from all crops are concatenated along the sequence dimension:
        - For SigLIP with 9 crops and 64 patches each: output shape [B, 9*64=576, hidden_size]
        - For CLIP with 9 crops: output shape [B, 9, hidden_size]

        Args:
            images: Tensor of shape [B, C, H, W] or [B, num_crops, C, H, W]
            output_hidden_states: Whether to return all hidden states

        Returns:
            If output_hidden_states=False:
                Tensor of shape [B, total_patches, hidden_size]
            If output_hidden_states=True:
                Tuple of (features, hidden_states)
        """
        if self.is_clip_model:
            # CLIP models - handle both 4D and 5D inputs
            if images.dim() == 5:
                # AnyRes: [B, num_crops, C, H, W]
                batch_size, num_crops, C, H, W = images.shape
                images_flat = images.view(batch_size * num_crops, C, H, W)
                features = self.vision_tower.get_image_features(pixel_values=images_flat)
                # Some models (SigLIP2) return BaseModelOutputWithPooling instead of tensor
                if not isinstance(features, torch.Tensor):
                    features = features.last_hidden_state if hasattr(features, 'last_hidden_state') else features.pooler_output
                if features.dim() == 3:
                    # [B*num_crops, num_patches, hidden_size] -> reshape for AnyRes
                    num_patches = features.shape[1]
                    features = features.view(batch_size, num_crops * num_patches, -1)
                else:
                    # [B*num_crops, hidden_size] -> [B, num_crops, hidden_size]
                    features = features.view(batch_size, num_crops, -1)
            else:
                # Standard: [B, C, H, W]
                features = self.vision_tower.get_image_features(pixel_values=images)
                # Some models (SigLIP2) return BaseModelOutputWithPooling instead of tensor
                if not isinstance(features, torch.Tensor):
                    features = features.last_hidden_state if hasattr(features, 'last_hidden_state') else features.pooler_output
                if features.dim() == 2:
                    features = features.unsqueeze(1)  # [B, 1, hidden_size]

            if output_hidden_states:
                return features, (features,)  # No hidden states for CLIP
            return features

        # SigLIP models expect pixel_values as keyword argument
        # Handle both SiglipModel (has vision_model) and SiglipVisionModel
        vision_model = getattr(self.vision_tower, 'vision_model', self.vision_tower)

        # Check if this is an AnyRes input (5D tensor)
        if images.dim() == 5:
            # AnyRes input: [B, num_crops, C, H, W]
            batch_size, num_crops, C, H, W = images.shape

            # Reshape to process all crops at once
            images_flat = images.view(batch_size * num_crops, C, H, W)

            # Forward through vision encoder
            outputs = vision_model(
                pixel_values=images_flat,
                output_hidden_states=True,
                return_dict=True,
            )

            # Select features from specified layer
            if self.select_layer == -1:
                features = outputs.last_hidden_state
            else:
                features = outputs.hidden_states[self.select_layer]

            # Reshape: [B*num_crops, num_patches, H] -> [B, num_crops*num_patches, H]
            _, num_patches, hidden_size = features.shape
            features = features.view(batch_size, num_crops * num_patches, hidden_size)

        else:
            # Standard input: [B, C, H, W]
            outputs = vision_model(
                pixel_values=images,
                output_hidden_states=True,
                return_dict=True,
            )

            if self.select_layer == -1:
                features = outputs.last_hidden_state
            else:
                features = outputs.hidden_states[self.select_layer]

        if output_hidden_states:
            return features, outputs.hidden_states
        return features

    def get_output_size(self, num_crops: int = 1) -> int:
        """
        Get the total number of output patches for a given number of crops.

        Args:
            num_crops: Number of image crops (1 for standard, 9 for AnyRes-9)

        Returns:
            Total number of output patches
        """
        return num_crops * self.num_patches

    @property
    def dtype(self) -> torch.dtype:
        """Get the data type of model parameters."""
        return next(self.vision_tower.parameters()).dtype

    @property
    def device(self) -> torch.device:
        """Get the device of model parameters."""
        return next(self.vision_tower.parameters()).device


# ============================================================================
# S2-Wrapper Implementation
# ============================================================================

def split_chessboard(x: torch.Tensor, num_split: int) -> torch.Tensor:
    """
    Split image tensor into num_split^2 sub-squares.

    This is part of the S2-Wrapper (Scaling on Scales) approach for
    multi-resolution vision encoding.

    Args:
        x: Input tensor [B, C, H, W]
        num_split: Number of splits per dimension

    Returns:
        Tensor [B * num_split^2, C, H/num_split, W/num_split]
    """
    B, C, H, W = x.shape
    h, w = H // num_split, W // num_split

    # Split into sub-squares
    x_split = torch.cat([
        x[:, :, i*h:(i+1)*h, j*w:(j+1)*w]
        for i in range(num_split)
        for j in range(num_split)
    ], dim=0)

    return x_split


def merge_chessboard(x: torch.Tensor, num_split: int) -> torch.Tensor:
    """
    Merge sub-squares back to original image layout.

    Args:
        x: Input tensor with sub-images
        num_split: Number of splits per dimension

    Returns:
        Merged tensor
    """
    B, C, H, W = x.shape
    b = B // (num_split ** 2)

    x_merge = torch.cat([
        torch.cat([
            x[(i*num_split + j)*b:(i*num_split + j + 1)*b]
            for j in range(num_split)
        ], dim=-1)
        for i in range(num_split)
    ], dim=-2)

    return x_merge


class S2WrapperVisionEncoder(nn.Module):
    """
    S2-Wrapper for multi-scale vision encoding.

    The S2-Wrapper processes images at multiple scales and combines features.
    This helps capture both fine-grained details (higher scales) and
    global context (lower scales).

    Reference: "Scaling on Scales" paper
    """

    def __init__(
        self,
        base_encoder: SigLIP2VisionTower,
        scales: List[float] = [1.0, 2.0],
        max_split_size: Optional[int] = None,
    ):
        """
        Initialize S2-Wrapper.

        Args:
            base_encoder: Base vision encoder (e.g., SigLIP2VisionTower)
            scales: List of scales to process (e.g., [1.0, 2.0])
            max_split_size: Maximum size for each split (defaults to encoder image_size)
        """
        super().__init__()

        self.base_encoder = base_encoder
        self.scales = scales
        self.max_split_size = max_split_size or base_encoder.image_size

        # Output hidden size is multiplied by number of scales
        self.hidden_size = base_encoder.hidden_size * len(scales)

        logger.info(f"S2-Wrapper initialized with scales={scales}, "
                   f"output_hidden_size={self.hidden_size}")

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """
        Multi-scale forward pass.

        Args:
            images: Input tensor [B, C, H, W]

        Returns:
            Multi-scale features [B, num_patches, hidden_size * num_scales]
        """
        B, C, input_size, _ = images.shape

        # Calculate image sizes and splits for each scale
        img_sizes = [int(input_size * scale) for scale in self.scales]
        num_splits = [math.ceil(size / self.max_split_size) for size in img_sizes]

        # Process each scale
        multi_scale_features = []

        for size, num_split in zip(img_sizes, num_splits):
            # Resize image to target scale
            x = F.interpolate(
                images.float(),
                size=size,
                mode='bicubic',
                align_corners=False
            ).to(images.dtype)

            # Split into sub-images
            x = split_chessboard(x, num_split=num_split)

            # Forward through base encoder
            features = self.base_encoder.forward_single(x)

            # Convert to spatial format for merging
            n_patches = features.shape[1]
            h = int(math.sqrt(n_patches))
            w = n_patches // h

            features = features.permute(0, 2, 1).reshape(features.shape[0], -1, h, w)

            # Merge sub-features
            features = merge_chessboard(features, num_split=num_split)

            multi_scale_features.append(features)

        # Get target output size from first scale
        target_h, target_w = multi_scale_features[0].shape[-2:]

        # Interpolate all scales to same size and concatenate
        out = torch.cat([
            F.interpolate(
                f.float(),
                size=(target_h, target_w),
                mode='area'
            ).to(f.dtype)
            for f in multi_scale_features
        ], dim=1)

        # Convert back to [B, N, C] format
        out = out.flatten(2).transpose(1, 2)

        return out

    @property
    def dtype(self) -> torch.dtype:
        return self.base_encoder.dtype

    @property
    def device(self) -> torch.device:
        return self.base_encoder.device


# ============================================================================
# Factory Function
# ============================================================================

def build_vision_encoder(
    model_name_or_path: str = "google/siglip2-giant-opt-patch16-384",
    select_layer: int = -2,
    freeze: bool = True,
    use_s2_wrapper: bool = False,
    s2_scales: Optional[List[float]] = None,
    device_map: Optional[str] = None,
) -> Union[SigLIP2VisionTower, S2WrapperVisionEncoder]:
    """
    Build a vision encoder with optional S2-Wrapper.

    Args:
        model_name_or_path: HuggingFace model ID or local path
        select_layer: Which layer to extract features from
        freeze: Whether to freeze the encoder
        use_s2_wrapper: Whether to wrap with S2 multi-scale processing
        s2_scales: Scales for S2-Wrapper
        device_map: Device mapping

    Returns:
        Vision encoder (optionally wrapped with S2)
    """
    # Create base encoder
    base_encoder = SigLIP2VisionTower(
        model_name_or_path=model_name_or_path,
        select_layer=select_layer,
        freeze=freeze,
        device_map=device_map,
    )

    if use_s2_wrapper:
        if s2_scales is None:
            s2_scales = [1.0, 2.0]
        return S2WrapperVisionEncoder(base_encoder, scales=s2_scales)

    return base_encoder
