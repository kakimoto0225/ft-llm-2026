"""Rejected response synthesis for DPO pairs (SFT tag compatible).

Synthesizes rejected responses using 3 strategies:
1. omit_thinking - Remove thinking content, keep only answer
2. tamper_thinking_numbers - Modify one number in thinking
3. tamper_answer - Modify the final answer

Tag format (SFT compatible):
<Problem>...</Problem>
<Thinking>...</Thinking>
<Answer>...</Answer>
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass
from enum import Enum
from typing import Optional, Tuple


class SynthesisStrategy(str, Enum):
    OMIT_THINKING = "omit_thinking"
    TAMPER_THINKING_NUMBERS = "tamper_thinking_numbers"
    TAMPER_ANSWER = "tamper_answer"


@dataclass(frozen=True)
class ParsedResponse:
    problem: str
    thinking: str
    answer: str


# Regex patterns for SFT tags
_PROBLEM_RE = re.compile(r"<Problem>(.*?)</Problem>", flags=re.DOTALL | re.IGNORECASE)
_THINKING_RE = re.compile(r"<Thinking>(.*?)</Thinking>", flags=re.DOTALL | re.IGNORECASE)
_ANSWER_RE = re.compile(r"<Answer>(.*?)</Answer>", flags=re.DOTALL | re.IGNORECASE)

# Number pattern for tampering
_NUM_RE = re.compile(r"(?<![\w.])(-?\d+(?:\.\d+)?)(?![\w.])")


def parse_sft_response(text: str) -> Optional[ParsedResponse]:
    """Parse SFT-format response into components."""
    m_p = _PROBLEM_RE.search(text)
    m_t = _THINKING_RE.search(text)
    m_a = _ANSWER_RE.search(text)
    
    if not m_t or not m_a:
        return None
    
    problem = (m_p.group(1) if m_p else "").strip()
    thinking = (m_t.group(1) or "").strip()
    answer = (m_a.group(1) or "").strip()
    
    return ParsedResponse(problem=problem, thinking=thinking, answer=answer)


def _tamper_one_number(text: str, rng: random.Random) -> Optional[str]:
    """Tamper one number in the text."""
    matches = list(_NUM_RE.finditer(text))
    if not matches:
        return None
    
    m = rng.choice(matches)
    s = m.group(1)
    
    try:
        if "." in s:
            v = float(s)
            delta = rng.choice([-0.5, -0.2, 0.2, 0.5])
            new_s = str(v + delta)
        else:
            v = int(s)
            delta = rng.choice([-2, -1, 1, 2])
            new_s = str(v + delta)
    except ValueError:
        return None

    if new_s == s:
        return None
    
    return text[: m.start(1)] + new_s + text[m.end(1):]


def _tamper_answer_text(answer: str, rng: random.Random) -> str:
    """Tamper the answer content."""
    tampered = _tamper_one_number(answer, rng)
    if tampered is not None:
        return tampered.strip()
    # If no number found, replace with 0
    return "0"


def _assemble(problem: str, thinking: str, answer: str) -> str:
    """Assemble components back into SFT format."""
    parts = []
    if problem:
        parts.append(f"<Problem>\n{problem}\n</Problem>")
    parts.append(f"\n<Thinking>\n{thinking}\n</Thinking>")
    parts.append(f"\n<Answer>\n{answer}\n</Answer>")
    return "".join(parts)


def synthesize_rejected(
    chosen_text: str,
    *,
    rng: random.Random,
    strategy: Optional[SynthesisStrategy] = None,
) -> Tuple[Optional[str], SynthesisStrategy]:
    """Synthesize a rejected response from chosen text.

    Returns:
        (rejected_text_or_none, strategy_used)
    """
    parsed = parse_sft_response(chosen_text)
    if parsed is None:
        used = strategy or SynthesisStrategy.OMIT_THINKING
        return None, used

    used = strategy or SynthesisStrategy.OMIT_THINKING

    if used == SynthesisStrategy.OMIT_THINKING:
        rejected = _assemble(parsed.problem, "", parsed.answer)
        return rejected, used

    if used == SynthesisStrategy.TAMPER_THINKING_NUMBERS:
        tampered_thinking = _tamper_one_number(parsed.thinking, rng)
        if tampered_thinking is None:
            # Fallback to omit_thinking if no numbers found
            used = SynthesisStrategy.OMIT_THINKING
            rejected = _assemble(parsed.problem, "", parsed.answer)
            return rejected, used
        rejected = _assemble(parsed.problem, tampered_thinking.strip(), parsed.answer)
        return rejected, used

    if used == SynthesisStrategy.TAMPER_ANSWER:
        rejected_answer = _tamper_answer_text(parsed.answer, rng)
        if rejected_answer == parsed.answer:
            rejected_answer = "0"
        rejected = _assemble(parsed.problem, parsed.thinking, rejected_answer)
        return rejected, used

    # Defensive fallback
    rejected = _assemble(parsed.problem, "", parsed.answer)
    return rejected, SynthesisStrategy.OMIT_THINKING
