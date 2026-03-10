"""Build DPO pairs from SFT messages JSONL.

Input format (SFT distillation output):
{
  "messages": [
    {"role": "user", "content": "<question>...</question>"},
    {"role": "assistant", "content": "<Problem>...</Problem><Thinking>...</Thinking><Answer>...</Answer>"}
  ]
}

Output format (DPO pairs):
{
  "prompt": "<question>...</question>",
  "chosen": "<Problem>...</Problem><Thinking>...</Thinking><Answer>...</Answer>",
  "rejected": "<Problem>...</Problem><Thinking></Thinking><Answer>...</Answer>",
  "strategy": "omit_thinking"
}
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional, Sequence, Tuple

from synth_rejected import SynthesisStrategy, synthesize_rejected


@dataclass(frozen=True)
class MixConfig:
    omit_thinking: float
    tamper_thinking_numbers: float
    tamper_answer: float


def parse_mix_weights(mix_weights: str) -> MixConfig:
    """Parse comma-separated mix weights string."""
    parts = [p.strip() for p in mix_weights.split(",") if p.strip()]
    if len(parts) != 3:
        raise ValueError(
            "--mix_weights must have 3 comma-separated floats: omit_thinking,tamper_thinking_numbers,tamper_answer"
        )
    w = [float(x) for x in parts]
    if any(v < 0 for v in w):
        raise ValueError("--mix_weights must be non-negative")
    s = sum(w)
    if s <= 0:
        raise ValueError("--mix_weights sum must be > 0")
    w = [v / s for v in w]
    return MixConfig(omit_thinking=w[0], tamper_thinking_numbers=w[1], tamper_answer=w[2])


def choose_strategy(rng: random.Random, mix: MixConfig) -> SynthesisStrategy:
    """Randomly choose a synthesis strategy based on mix weights."""
    r = rng.random()
    if r < mix.omit_thinking:
        return SynthesisStrategy.OMIT_THINKING
    if r < mix.omit_thinking + mix.tamper_thinking_numbers:
        return SynthesisStrategy.TAMPER_THINKING_NUMBERS
    return SynthesisStrategy.TAMPER_ANSWER


def extract_user_assistant(messages: Sequence[dict]) -> Tuple[Optional[str], Optional[str]]:
    """Extract user prompt and assistant response from messages."""
    user = None
    assistant = None
    for m in messages:
        role = m.get("role")
        content = m.get("content")
        if not isinstance(content, str):
            continue
        if role == "user" and user is None:
            user = content
        elif role == "assistant" and assistant is None:
            assistant = content
    return user, assistant


def build_pairs_from_sft_jsonl(
    input_path: Path,
    *,
    seed: int,
    max_samples: Optional[int],
    mix_weights: str,
    require_tags: bool,
) -> Iterator[dict]:
    """Build DPO pairs from SFT messages JSONL.
    
    Args:
        input_path: Path to SFT messages JSONL
        seed: Random seed
        max_samples: Optional max number of pairs to generate
        mix_weights: Comma-separated weights for strategies
        require_tags: If True, skip samples without proper tags
    
    Yields:
        Dict with prompt, chosen, rejected, strategy fields
    """
    rng = random.Random(seed)
    mix = parse_mix_weights(mix_weights)

    with input_path.open("r", encoding="utf-8") as f:
        kept = 0
        for line_no, line in enumerate(f, start=1):
            if max_samples is not None and kept >= max_samples:
                break
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue

            messages = obj.get("messages")
            if not isinstance(messages, list):
                continue
            
            prompt, chosen = extract_user_assistant(messages)
            if not prompt or not chosen:
                continue

            # Check for required SFT tags
            if require_tags and ("<Thinking>" not in chosen or "<Answer>" not in chosen):
                continue

            strategy = choose_strategy(rng, mix)
            rejected, used = synthesize_rejected(chosen, rng=rng, strategy=strategy)
            if rejected is None:
                continue

            kept += 1
            yield {
                "prompt": prompt,
                "chosen": chosen,
                "rejected": rejected,
                "strategy": used.value,
                "source": str(input_path),
                "source_line": line_no,
            }
