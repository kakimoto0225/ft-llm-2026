#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
siglip_verifier.py

SigLIP model verification utility.
Runs at training startup to catch model loading issues early.
"""

import logging
from typing import Optional, Tuple

import torch
from PIL import Image

logger = logging.getLogger(__name__)


def verify_siglip_model(
    vision_tower_name: str = "google/siglip2-giant-opt-patch16-384",
    device: Optional[torch.device] = None,
    test_image_size: Tuple[int, int] = (384, 384),
) -> bool:
    """
    Verify SigLIP vision encoder loads and processes images correctly.

    Args:
        vision_tower_name: HuggingFace model ID for vision encoder
        device: Device to run verification on
        test_image_size: Size of test image to create

    Returns:
        True if verification passes, False otherwise
    """
    logger.info(f"Verifying SigLIP model: {vision_tower_name}")

    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    try:
        from transformers import AutoModel, AutoImageProcessor

        logger.info("  [1/4] Loading vision model...")
        vision_model = AutoModel.from_pretrained(
            vision_tower_name,
            torch_dtype=torch.bfloat16,
            ignore_mismatched_sizes=True,
            trust_remote_code=True,
        ).to(device)

        logger.info("  [2/4] Loading image processor...")
        image_processor = AutoImageProcessor.from_pretrained(
            vision_tower_name,
            trust_remote_code=True,
        )

        logger.info("  [3/4] Creating test image...")
        test_image = Image.new('RGB', test_image_size, color=(128, 128, 128))

        logger.info("  [4/4] Running forward pass...")
        with torch.no_grad():
            inputs = image_processor(test_image, return_tensors='pt')
            pixel_values = inputs['pixel_values'].to(device, torch.bfloat16)

            # Check for CLIP-style model with get_image_features method
            if hasattr(vision_model, 'get_image_features'):
                # Line Yahoo CLIP, OpenAI CLIP, SigLIP2, etc.
                logger.info("  Using CLIP get_image_features() method")
                features = vision_model.get_image_features(pixel_values=pixel_values)
                # Some models return BaseModelOutputWithPooling instead of a tensor
                if not isinstance(features, torch.Tensor):
                    features = features.last_hidden_state if hasattr(features, 'last_hidden_state') else features.pooler_output
                # Output: [B, hidden_size] -> add sequence dim for consistency
                if features.dim() == 2:
                    features = features.unsqueeze(1)  # [B, 1, hidden_size]
            else:
                # SigLIP style - extract vision_model attribute
                vision_model_actual = getattr(vision_model, 'vision_model', vision_model)
                outputs = vision_model_actual(
                    pixel_values=pixel_values,
                    output_hidden_states=True,
                    return_dict=True,
                )
                features = outputs.last_hidden_state

            logger.info(f"  Output shape: {features.shape}")
            logger.info(f"  Expected: [1, num_patches, hidden_size]")

            batch_size, num_patches, hidden_size = features.shape
            if batch_size != 1:
                raise ValueError(f"Unexpected batch size: {batch_size}")
            if num_patches <= 0:
                raise ValueError(f"Invalid number of patches: {num_patches}")
            if hidden_size <= 0:
                raise ValueError(f"Invalid hidden size: {hidden_size}")

        logger.info(f"SigLIP verification PASSED: {num_patches} patches, {hidden_size} hidden_size")

        del vision_model
        del image_processor
        torch.cuda.empty_cache()

        return True

    except Exception as e:
        logger.error(f"SigLIP verification FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False


def verify_vlm_image_encoding(
    vlm_model,
    device: torch.device,
    test_image_size: Tuple[int, int] = (384, 384),
) -> bool:
    """
    Verify full VLM image encoding pipeline.

    Args:
        vlm_model: JapaneseVLM instance
        device: Device to run on
        test_image_size: Size of test image

    Returns:
        True if verification passes
    """
    logger.info("Verifying VLM image encoding pipeline...")

    try:
        num_crops = 9
        test_tensor = torch.randn(1, num_crops, 3, 384, 384, dtype=torch.bfloat16).to(device)

        with torch.no_grad():
            image_features = vlm_model.encode_images(test_tensor)

        logger.info(f"  Image features shape: {image_features.shape}")
        logger.info(f"  Expected: [1, num_crops * num_patches, llm_hidden_size]")

        batch, seq_len, hidden = image_features.shape
        if batch != 1:
            raise ValueError(f"Unexpected batch: {batch}")
        if seq_len <= 0:
            raise ValueError(f"Invalid sequence length: {seq_len}")

        logger.info("VLM image encoding verification PASSED")
        return True

    except Exception as e:
        logger.error(f"VLM image encoding verification FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False
