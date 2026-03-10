#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
projector.py

Vision-to-language projector implementations for VLM training.

The projector maps vision encoder outputs to the LLM's embedding space.
This is a critical component for vision-language alignment.

Standard architecture (mlp2x_gelu):
- Linear(vision_hidden -> llm_hidden)
- GELU activation
- Linear(llm_hidden -> llm_hidden)

References:
- LLaVA: https://arxiv.org/abs/2304.08485
- LLaVA-1.5: https://arxiv.org/abs/2310.03744
"""

import logging
from typing import Optional, Union

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


class VisionProjector(nn.Module):
    """
    2-layer MLP projector (mlp2x_gelu) for vision-language alignment.

    Architecture:
        Linear(vision_hidden_size -> llm_hidden_size)
        GELU activation
        Linear(llm_hidden_size -> llm_hidden_size)

    This projector learns to map visual features from the vision encoder
    into the same embedding space used by the LLM. It is typically the
    main trainable component in Stage 1 pretraining.

    Design rationale:
    - The 2-layer MLP provides sufficient capacity for learning the alignment
    - GELU activation is consistent with transformer architectures
    - The intermediate dimension matches the LLM hidden size for consistency
    - Random initialization allows learning task-specific projections
    """

    def __init__(
        self,
        vision_hidden_size: int,
        llm_hidden_size: int,
        intermediate_size: Optional[int] = None,
    ):
        """
        Initialize the vision projector.

        Args:
            vision_hidden_size: Hidden size of vision encoder output
            llm_hidden_size: Hidden size of LLM embeddings
            intermediate_size: Optional intermediate dimension
                              (defaults to llm_hidden_size)
        """
        super().__init__()

        self.vision_hidden_size = vision_hidden_size
        self.llm_hidden_size = llm_hidden_size
        self.intermediate_size = intermediate_size or llm_hidden_size

        # 2-layer MLP: Linear -> GELU -> Linear
        self.projector = nn.Sequential(
            nn.Linear(vision_hidden_size, self.intermediate_size),
            nn.GELU(),
            nn.Linear(self.intermediate_size, llm_hidden_size),
        )

        # Initialize weights with Xavier/Glorot initialization
        # Use standard gain (1.0) consistent with LLaVA reference implementation
        self._init_weights()

        # Log parameter count
        total_params = sum(p.numel() for p in self.parameters())
        logger.info(f"Vision projector initialized: {vision_hidden_size} -> "
                   f"{self.intermediate_size} -> {llm_hidden_size} "
                   f"({total_params:,} parameters)")

    def _init_weights(self):
        """
        Initialize projector weights with Xavier initialization.

        Uses standard gain (1.0) consistent with LLaVA reference implementation.
        """
        with torch.no_grad():
            for layer in self.projector:
                if isinstance(layer, nn.Linear):
                    # Xavier uniform with small gain for stability
                    nn.init.xavier_uniform_(layer.weight, gain=1.0)
                    if layer.bias is not None:
                        nn.init.zeros_(layer.bias)

        logger.info("Vision projector weights initialized with Xavier (gain=1.0)")

    def forward(self, image_features: torch.Tensor) -> torch.Tensor:
        """
        Project vision features to LLM embedding space.

        Args:
            image_features: Vision encoder output
                           Shape: [B, num_patches, vision_hidden_size]

        Returns:
            Projected features
            Shape: [B, num_patches, llm_hidden_size]
        """
        return self.projector(image_features)


class IdentityProjector(nn.Module):
    """
    Identity projector (no transformation).

    Used when vision_hidden_size equals llm_hidden_size and no
    projection is desired. Useful for debugging or ablation studies.
    """

    def __init__(self, hidden_size: int):
        super().__init__()
        self.hidden_size = hidden_size

    def forward(self, image_features: torch.Tensor) -> torch.Tensor:
        return image_features


class LinearProjector(nn.Module):
    """
    Single linear layer projector.

    A simpler alternative to the 2-layer MLP. May be useful when
    vision and language embedding spaces are already closely aligned.
    """

    def __init__(self, vision_hidden_size: int, llm_hidden_size: int):
        super().__init__()
        self.projector = nn.Linear(vision_hidden_size, llm_hidden_size)

        total_params = sum(p.numel() for p in self.parameters())
        logger.info(f"Linear projector: {vision_hidden_size} -> {llm_hidden_size} "
                   f"({total_params:,} parameters)")

    def forward(self, image_features: torch.Tensor) -> torch.Tensor:
        return self.projector(image_features)


class Resampler(nn.Module):
    """
    Perceiver-style resampler for reducing the number of vision tokens.

    This module uses cross-attention to compress a variable number of
    image patches into a fixed number of tokens. Useful for reducing
    computational cost when processing high-resolution images.

    Note: This is a more advanced projector type not used in the
    standard LLaVA architecture, but included for flexibility.
    """

    def __init__(
        self,
        vision_hidden_size: int,
        llm_hidden_size: int,
        num_queries: int = 64,
        num_heads: int = 8,
        num_layers: int = 2,
    ):
        """
        Initialize the resampler.

        Args:
            vision_hidden_size: Vision encoder hidden size
            llm_hidden_size: LLM hidden size
            num_queries: Number of output tokens (learnable queries)
            num_heads: Number of attention heads
            num_layers: Number of transformer layers
        """
        super().__init__()

        self.num_queries = num_queries

        # Learnable queries
        self.queries = nn.Parameter(torch.randn(1, num_queries, llm_hidden_size))

        # Input projection
        self.input_proj = nn.Linear(vision_hidden_size, llm_hidden_size)

        # Cross-attention layers
        self.layers = nn.ModuleList([
            nn.TransformerDecoderLayer(
                d_model=llm_hidden_size,
                nhead=num_heads,
                dim_feedforward=llm_hidden_size * 4,
                dropout=0.0,
                activation='gelu',
                batch_first=True,
            )
            for _ in range(num_layers)
        ])

        # Layer norm
        self.norm = nn.LayerNorm(llm_hidden_size)

        total_params = sum(p.numel() for p in self.parameters())
        logger.info(f"Resampler initialized: {vision_hidden_size} -> {llm_hidden_size}, "
                   f"num_queries={num_queries} ({total_params:,} parameters)")

    def forward(self, image_features: torch.Tensor) -> torch.Tensor:
        """
        Resample vision features to fixed number of tokens.

        Args:
            image_features: [B, num_patches, vision_hidden_size]

        Returns:
            [B, num_queries, llm_hidden_size]
        """
        batch_size = image_features.shape[0]

        # Project input features
        memory = self.input_proj(image_features)

        # Expand queries for batch
        queries = self.queries.expand(batch_size, -1, -1)

        # Apply cross-attention layers
        for layer in self.layers:
            queries = layer(queries, memory)

        # Final layer norm
        output = self.norm(queries)

        return output


# ============================================================================
# Factory Function
# ============================================================================

def build_projector(
    projector_type: str,
    vision_hidden_size: int,
    llm_hidden_size: int,
    **kwargs,
) -> nn.Module:
    """
    Build a vision projector by type.

    Available types:
    - "mlp2x_gelu": 2-layer MLP with GELU (default, recommended)
    - "linear": Single linear layer
    - "identity": No projection (requires matching hidden sizes)
    - "resampler": Perceiver-style cross-attention resampler

    Args:
        projector_type: Type of projector to build
        vision_hidden_size: Vision encoder hidden size
        llm_hidden_size: LLM hidden size
        **kwargs: Additional arguments for specific projector types

    Returns:
        Projector module

    Raises:
        ValueError: If projector_type is unknown
    """
    projector_type = projector_type.lower()

    if projector_type in ["mlp2x_gelu", "mlp", "mlp2x", "default"]:
        return VisionProjector(
            vision_hidden_size=vision_hidden_size,
            llm_hidden_size=llm_hidden_size,
            intermediate_size=kwargs.get("intermediate_size"),
        )

    elif projector_type == "linear":
        return LinearProjector(
            vision_hidden_size=vision_hidden_size,
            llm_hidden_size=llm_hidden_size,
        )

    elif projector_type == "identity":
        if vision_hidden_size != llm_hidden_size:
            raise ValueError(
                f"Identity projector requires matching hidden sizes, "
                f"got vision={vision_hidden_size}, llm={llm_hidden_size}"
            )
        return IdentityProjector(vision_hidden_size)

    elif projector_type == "resampler":
        return Resampler(
            vision_hidden_size=vision_hidden_size,
            llm_hidden_size=llm_hidden_size,
            num_queries=kwargs.get("num_queries", 64),
            num_heads=kwargs.get("num_heads", 8),
            num_layers=kwargs.get("num_layers", 2),
        )

    else:
        raise ValueError(f"Unknown projector type: {projector_type}. "
                        f"Available: mlp2x_gelu, linear, identity, resampler")
