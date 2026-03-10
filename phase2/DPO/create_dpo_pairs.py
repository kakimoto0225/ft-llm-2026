#!/usr/bin/env python3
"""Create DPO pairs from SFT distillation output.

This script reads SFT-format JSONL (with <Problem>, <Thinking>, <Answer> tags)
and generates DPO pairs with synthesized rejected responses.

Usage:
    python create_dpo_pairs.py --input_sft_jsonl ../distill/output/dryrun.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

from build_pairs import build_pairs_from_sft_jsonl


def write_jsonl(path: Path, records: Iterable[dict]) -> int:
    """Write records to JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create DPO pairs from SFT distillation output (SFT tag compatible)"
    )
    parser.add_argument(
        "--input_sft_jsonl",
        type=str,
        default="../distill/output/dryrun.jsonl",
        help="Input SFT messages JSONL (default: ../distill/output/dryrun.jsonl)",
    )
    parser.add_argument(
        "--output_dpo_jsonl",
        type=str,
        default="./output/dpo_pairs.jsonl",
        help="Output DPO pairs JSONL",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="Optional max number of pairs (for testing)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--mix_weights",
        type=str,
        default="0.34,0.33,0.33",
        help="Comma-separated weights for: omit_thinking,tamper_thinking_numbers,tamper_answer",
    )
    parser.add_argument(
        "--require_tags",
        action="store_true",
        help="Skip samples unless chosen contains both <Thinking> and <Answer>",
    )
    args = parser.parse_args()

    in_path = Path(args.input_sft_jsonl)
    out_path = Path(args.output_dpo_jsonl)

    if not in_path.exists():
        print(f"Error: Input file not found: {in_path}")
        print("Hint: Run experiments/distill/run_distill.sh first to generate SFT data.")
        return

    print(f"Input:  {in_path}")
    print(f"Output: {out_path}")
    print(f"Mix weights: {args.mix_weights}")
    print(f"Require tags: {args.require_tags}")
    print()

    records = build_pairs_from_sft_jsonl(
        in_path,
        seed=args.seed,
        max_samples=args.max_samples,
        mix_weights=args.mix_weights,
        require_tags=args.require_tags,
    )
    count = write_jsonl(out_path, records)
    print(f"Wrote {count} DPO pairs -> {out_path}")


if __name__ == "__main__":
    main()
