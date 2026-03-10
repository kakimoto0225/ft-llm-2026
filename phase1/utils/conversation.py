#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
conversation.py

Conversation template utilities for Japanese VLM training.
Handles formatting of multi-turn conversations for Stage 1-2 instruction tuning.

Based on LLaVA-JP conversation templates with extensions for llm-jp-4 models.
"""

import dataclasses
import logging
from enum import auto, Enum
from typing import List, Optional, Tuple, Dict, Any

import torch

from .constants import (
    IMAGE_TOKEN,
    IGNORE_INDEX,
    DEFAULT_SYSTEM_MESSAGE,
    END_OF_TURN_TOKEN,
    ROLE_USER,
    ROLE_ASSISTANT,
)

logger = logging.getLogger(__name__)


class SeparatorStyle(Enum):
    """
    Different separator styles for conversation formatting.

    SINGLE: Simple separator between all turns
    TWO: Alternating separators for user/assistant
    PLAIN: No role prefixes, just message content
    LLMJP: Legacy format for llm-jp-3 models with <EOD|LLM-jp> token (deprecated)
    INSTRUCT: llm-jp-4 instruct format with ### 指示 / ### 応答 / <|eos|>
    CHATML: ChatML format with <|im_start|> and <|im_end|>
    """
    SINGLE = auto()
    TWO = auto()
    PLAIN = auto()
    LLMJP = auto()
    INSTRUCT = auto()
    CHATML = auto()


@dataclasses.dataclass
class Conversation:
    """
    A class that manages conversation history and formatting.

    This class handles:
    - Multi-turn conversation storage
    - Prompt formatting with proper separators
    - Image token placement
    - Role-based message organization

    Attributes:
        system: System prompt/instruction
        roles: Tuple of role names (user, assistant)
        messages: List of [role, message] pairs
        sep_style: Separator style for formatting
        sep: Primary separator string
        sep2: Secondary separator (for TWO style)
        version: Conversation template version
    """
    system: str
    roles: Tuple[str, str]
    messages: List[List[str]]
    sep_style: SeparatorStyle = SeparatorStyle.INSTRUCT
    sep: str = "\n\n"
    sep2: str = "<|eos|>"
    version: str = "llm-jp"
    offset: int = 0

    def get_prompt(self) -> str:
        """
        Generate the full prompt string from conversation history.

        Returns:
            Formatted prompt string ready for tokenization
        """
        messages = self.messages

        # Handle image tokens in first message
        if len(messages) > 0 and isinstance(messages[0][1], tuple):
            messages = [list(m) for m in messages]
            init_role, init_msg = messages[0]
            if isinstance(init_msg, tuple):
                init_msg = init_msg[0]
            # Ensure image token is at the start
            init_msg = init_msg.replace(IMAGE_TOKEN, "").strip()
            messages[0] = [init_role, f"{IMAGE_TOKEN}\n{init_msg}"]

        if self.sep_style == SeparatorStyle.SINGLE:
            # Simple format: System ### Role: Message ### Role: Message ###
            ret = self.system + self.sep
            for role, message in messages:
                if message:
                    ret += f"{role}: {message}{self.sep}"
                else:
                    ret += f"{role}:"

        elif self.sep_style == SeparatorStyle.TWO:
            # Alternating separators: User message sep1, Assistant message sep2
            seps = [self.sep, self.sep2]
            ret = self.system + seps[0]
            for i, (role, message) in enumerate(messages):
                if message:
                    ret += f"{role}: {message}{seps[i % 2]}"
                else:
                    ret += f"{role}: "

        elif self.sep_style == SeparatorStyle.PLAIN:
            # No roles, just messages with separators
            seps = [self.sep, self.sep2] if self.sep2 else [self.sep, self.sep]
            ret = self.system
            for i, (role, message) in enumerate(messages):
                if message:
                    ret += f"{message}{seps[i % 2]}"
                else:
                    ret += ""

        elif self.sep_style == SeparatorStyle.LLMJP:
            # Legacy llm-jp-3 format with <EOD|LLM-jp> token (deprecated)
            ret = self.system + self.sep
            for i, (role, message) in enumerate(messages):
                if message:
                    if i % 2 == 0:  # User turn
                        ret += f"{role}: {message}{self.sep}"
                    else:  # Assistant turn
                        ret += f"{role}: {message}{self.sep2}"
                else:
                    ret += f"{role}: "

        elif self.sep_style == SeparatorStyle.INSTRUCT:
            # llm-jp-4 instruct format: ### 指示 / ### 応答 / <|eos|>
            # Matches the original model's chat_template in tokenizer_config.json
            ret = self.system
            for i, (role, message) in enumerate(messages):
                if message:
                    if i % 2 == 0:  # User turn
                        ret += f"\n\n{role}:\n{message}"
                    else:  # Assistant turn
                        ret += f"\n\n{role}:\n{message}{self.sep2}"
                else:
                    # Generation prompt (no message yet)
                    ret += f"\n\n{role}:\n"

        elif self.sep_style == SeparatorStyle.CHATML:
            # ChatML format
            ret = f"<|im_start|>system\n{self.system}<|im_end|>\n"
            for role, message in messages:
                if message:
                    ret += f"<|im_start|>{role}\n{message}<|im_end|>\n"
                else:
                    ret += f"<|im_start|>{role}\n"
        else:
            raise ValueError(f"Invalid separator style: {self.sep_style}")

        return ret

    def append_message(self, role: str, message: str) -> None:
        """
        Add a message to the conversation history.

        Args:
            role: Role name (user or assistant)
            message: Message content
        """
        self.messages.append([role, message])

    def copy(self) -> "Conversation":
        """Create a deep copy of this conversation."""
        return Conversation(
            system=self.system,
            roles=self.roles,
            messages=[[x, y] for x, y in self.messages],
            sep_style=self.sep_style,
            sep=self.sep,
            sep2=self.sep2,
            version=self.version,
            offset=self.offset,
        )

    def to_dict(self) -> Dict[str, Any]:
        """Convert conversation to dictionary format."""
        return {
            "system": self.system,
            "roles": self.roles,
            "messages": self.messages,
            "sep_style": self.sep_style.name,
            "sep": self.sep,
            "sep2": self.sep2,
            "version": self.version,
        }


# ============================================================================
# Pre-defined Conversation Templates
# ============================================================================

# LLM-JP v4 instruct conversation template
# Matches the original model's chat_template: ### 指示 / ### 応答 / <|eos|>
conv_llmjp_v1 = Conversation(
    system=DEFAULT_SYSTEM_MESSAGE,
    roles=(ROLE_USER, ROLE_ASSISTANT),
    messages=[],
    sep_style=SeparatorStyle.INSTRUCT,
    sep="\n\n",
    sep2=END_OF_TURN_TOKEN,
    version="llm-jp-v1",
)

# Plain format for Stage 1-1 caption pretraining
# No system message, minimal formatting
conv_plain = Conversation(
    system="",
    roles=("", ""),
    messages=[],
    sep_style=SeparatorStyle.PLAIN,
    sep="\n",
    sep2=None,
    version="plain",
)

# Vicuna-style format (for compatibility)
conv_vicuna = Conversation(
    system=DEFAULT_SYSTEM_MESSAGE,
    roles=(ROLE_USER, ROLE_ASSISTANT),
    messages=[],
    sep_style=SeparatorStyle.TWO,
    sep=" ",
    sep2="</s>",
    version="vicuna",
)

# Default conversation template
default_conversation = conv_llmjp_v1

# Template registry
conv_templates = {
    "llm-jp": conv_llmjp_v1,
    "llm-jp-v1": conv_llmjp_v1,
    "llm-jp-v4-instruct": conv_llmjp_v1,
    "plain": conv_plain,
    "vicuna": conv_vicuna,
    "default": conv_llmjp_v1,
}


def get_conversation_template(name: str = "default") -> Conversation:
    """
    Get a conversation template by name.

    Args:
        name: Template name (e.g., "llm-jp", "plain", "vicuna")

    Returns:
        A copy of the requested conversation template
    """
    if name not in conv_templates:
        raise ValueError(f"Unknown conversation template: {name}. "
                        f"Available: {list(conv_templates.keys())}")
    return conv_templates[name].copy()


def format_instruction_sample(
    image_token: str,
    user_message: str,
    assistant_message: str,
    template_name: str = "llm-jp",
) -> Tuple[str, str]:
    """
    Format a single instruction tuning sample into prompt and target.

    This function creates a formatted prompt with the user's question
    and returns the assistant's response as the target for training.

    Args:
        image_token: Image placeholder token
        user_message: User's question or instruction
        assistant_message: Assistant's response
        template_name: Conversation template to use

    Returns:
        Tuple of (full_prompt, target_response)
    """
    conv = get_conversation_template(template_name)

    # Add user message with image token
    user_with_image = f"{image_token}\n{user_message}"
    conv.append_message(conv.roles[0], user_with_image)

    # Add empty assistant turn (for generation prompt)
    conv.append_message(conv.roles[1], None)

    prompt = conv.get_prompt()

    return prompt, assistant_message


def preprocess_conversation(
    conversations: List[Dict[str, str]],
    tokenizer,
    template_name: str = "llm-jp",
    has_image: bool = True,
) -> Dict[str, Any]:
    """
    Preprocess a multi-turn conversation for training.

    This function handles:
    - Formatting conversations with proper templates
    - Tokenization with image token handling
    - Creating labels with proper masking

    Args:
        conversations: List of {"from": role, "value": message} dicts
        tokenizer: Tokenizer to use
        template_name: Conversation template name
        has_image: Whether the conversation includes an image

    Returns:
        Dictionary with input_ids, attention_mask, labels, and metadata
    """
    conv = get_conversation_template(template_name)

    # Map role names
    role_map = {
        "human": conv.roles[0],
        "user": conv.roles[0],
        "gpt": conv.roles[1],
        "assistant": conv.roles[1],
        "system": "system",
    }

    # Track which turns are from assistant (for label masking)
    assistant_turns = []

    for i, turn in enumerate(conversations):
        role = role_map.get(turn["from"].lower(), turn["from"])
        message = turn["value"]

        # Add image token to first user message if needed
        if i == 0 and has_image and IMAGE_TOKEN not in message:
            message = f"{IMAGE_TOKEN}\n{message}"

        conv.append_message(role, message)

        # Track if this is an assistant turn
        if turn["from"].lower() in ["gpt", "assistant"]:
            assistant_turns.append(i)

    # Get full prompt
    full_prompt = conv.get_prompt()

    return {
        "prompt": full_prompt,
        "conversation": conv,
        "assistant_turns": assistant_turns,
    }


# ============================================================================
# Unified Tokenization with Loss Masking
# ============================================================================

def _find_sublist(lst: List[int], sublst: List[int], start: int = 0) -> int:
    """Find first occurrence of sublst in lst starting from start. Returns -1 if not found."""
    sub_len = len(sublst)
    for i in range(start, len(lst) - sub_len + 1):
        if lst[i:i + sub_len] == sublst:
            return i
    return -1


def tokenize_conversation_with_labels(
    conversations: List[Dict[str, str]],
    tokenizer,
    template_name: str = "llm-jp",
    max_seq_length: int = 2048,
    has_image: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Unified tokenization with loss masking for all VLM datasets.

    Uses progressive tokenization to find assistant response boundaries:
    builds the prompt incrementally and compares token lengths to identify
    exactly which tokens belong to assistant responses.

    This avoids the fragile approach of searching for tokenized subsequences,
    which fails when BPE tokenizers produce different tokens at string boundaries.

    Args:
        conversations: List of {"from": role, "value": message} dicts.
                       "from" should be "human"/"user" or "gpt"/"assistant".
        tokenizer: HuggingFace tokenizer instance.
        template_name: Conversation template name (default: "llm-jp").
        max_seq_length: Maximum sequence length for tokenization.
        has_image: If True, prepend <image> token to the first user message.

    Returns:
        Tuple of (input_ids, attention_mask, labels) tensors, each shape [max_seq_length].
        Labels have IGNORE_INDEX (-100) for all non-assistant tokens.
    """
    conv = get_conversation_template(template_name)

    # Map role names to template roles
    role_map = {
        "human": conv.roles[0],
        "user": conv.roles[0],
        "gpt": conv.roles[1],
        "assistant": conv.roles[1],
    }

    # Build conversation incrementally, recording assistant response boundaries
    # Each boundary is (response_start_token_len, response_end_token_len)
    assistant_boundaries = []

    for i, turn in enumerate(conversations):
        role = role_map.get(turn["from"].lower(), turn["from"])
        message = turn["value"]

        # Add image token to first user message
        if i == 0 and has_image and IMAGE_TOKEN not in message:
            message = f"{IMAGE_TOKEN}\n{message}"

        is_assistant = turn["from"].lower() in ("gpt", "assistant")

        if is_assistant:
            # Get token length of prompt up to (but not including) assistant content
            # by temporarily adding an empty assistant turn
            conv.append_message(role, None)
            prompt_text = conv.get_prompt()
            prompt_len = len(tokenizer.encode(prompt_text, add_special_tokens=True))
            conv.messages.pop()

            # Now add the actual assistant message and get the new token length
            conv.append_message(role, message)
            full_text_so_far = conv.get_prompt()
            full_len = len(tokenizer.encode(full_text_so_far, add_special_tokens=True))

            assistant_boundaries.append((prompt_len, full_len))
        else:
            conv.append_message(role, message)

    # Get full formatted prompt
    full_text = conv.get_prompt()

    # Tokenize
    encoding = tokenizer(
        full_text,
        max_length=max_seq_length,
        truncation=True,
        padding='max_length',
        return_tensors='pt',
    )

    input_ids = encoding['input_ids'].squeeze(0)
    attention_mask = encoding['attention_mask'].squeeze(0)

    # Create labels: start with everything masked
    labels = torch.full_like(input_ids, IGNORE_INDEX)

    # Unmask assistant response regions using pre-computed boundaries
    num_unmasked = 0
    for response_start, response_end in assistant_boundaries:
        # Clamp to actual sequence length
        response_start = min(response_start, max_seq_length)
        response_end = min(response_end, max_seq_length)

        if response_start < response_end:
            labels[response_start:response_end] = input_ids[response_start:response_end]
            num_unmasked += (response_end - response_start)

    # Mask padding tokens
    labels[attention_mask == 0] = IGNORE_INDEX

    if num_unmasked == 0:
        # Debug: log boundaries and token lengths to diagnose the issue
        actual_len = int(attention_mask.sum().item())
        logger.warning(
            "tokenize_conversation_with_labels: No assistant response regions found! "
            f"boundaries={assistant_boundaries}, actual_tokens={actual_len}, "
            f"max_seq_length={max_seq_length}, num_turns={len(conversations)}"
        )
        if len(conversations) >= 2:
            logger.debug(f"  Conversation roles: {[c['from'] for c in conversations]}")
            logger.debug(f"  Full text (first 200 chars): {full_text[:200]!r}")

    return input_ids, attention_mask, labels
