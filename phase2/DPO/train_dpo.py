"""
SFTタグ準拠の prompt/chosen/rejected データを入力としてDPOを学習する。
"""

from __future__ import annotations

import argparse
import os

# Fix CUDA memory fragmentation
if "PYTORCH_CUDA_ALLOC_CONF" not in os.environ:
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import torch
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import DPOConfig, DPOTrainer


def main() -> None:
    parser = argparse.ArgumentParser(description="DPO Training (B plan, SFT tags)")
    parser.add_argument(
        "--base_model",
        type=str,
        required=True,
        help="Base model path (必須)",
    )
    parser.add_argument("--sft_adapter", type=str, default="{REPO_ROOT}/phase2/outputs/Phase2/SFT", help="SFT adapter path")
    parser.add_argument("--data_file", type=str, default="./output/train_dpo.jsonl", help="DPO training data JSONL")
    parser.add_argument("--hf_dataset", type=str, default=None,
                        help="HuggingFace dataset name (例: Yana/ft-llm-2026-reasoning-dpo)")
    parser.add_argument("--output_dir", type=str, default="{REPO_ROOT}/phase2/outputs/Phase2/DPO", help="Output directory")

    # Hyperparameters
    parser.add_argument("--learning_rate", type=float, default=5e-6)
    parser.add_argument("--global_batch_size", type=int, default=32)
    parser.add_argument("--micro_batch_size", type=int, default=1)
    parser.add_argument("--num_epochs", type=int, default=1)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--max_length", type=int, default=4096)
    parser.add_argument("--max_prompt_length", type=int, default=1024)
    parser.add_argument("--num_gpus", type=int, default=4)
    parser.add_argument("--max_steps", type=int, default=-1, help="Optional cap (for testing)")
    parser.add_argument(
        "--attn_implementation",
        type=str,
        default="flash_attention_2",
        help="Attention implementation (e.g. flash_attention_2).",
    )
    args = parser.parse_args()

    grad_accum = args.global_batch_size // (args.micro_batch_size * args.num_gpus)

    print("=" * 60)
    print("DPO Training Configuration (B plan)")
    print("=" * 60)
    print(f"Base Model: {args.base_model}")
    print(f"SFT Adapter: {args.sft_adapter}")
    print(f"Data Source: {args.hf_dataset or args.data_file}")
    print(f"Output Dir: {args.output_dir}")
    print(f"Learning Rate: {args.learning_rate}")
    print(f"Beta: {args.beta}")
    print(f"Global Batch: {args.global_batch_size}")
    print(f"Micro Batch: {args.micro_batch_size}")
    print(f"Gradient Accum: {grad_accum}")
    print(f"Max Steps: {args.max_steps}")
    print("=" * 60)

    # Liger Kernel (chunked cross-entropy)
    try:
        from liger_kernel.transformers import apply_liger_kernel_to_llama
        apply_liger_kernel_to_llama(rms_norm=False, fused_linear_cross_entropy=False)
        print("Liger Kernel applied (chunked cross-entropy, fused_lce off, rms_norm off)")
    except Exception as e:
        print(f"WARNING: liger_kernel failed ({e})")

    # Tokenizer: prefer SFT adapter (may include added tokens)
    try:
        tokenizer = AutoTokenizer.from_pretrained(args.sft_adapter)
        print(f"Loaded tokenizer from SFT adapter: {args.sft_adapter}")
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(args.base_model)
        print(f"Loaded tokenizer from base model: {args.base_model}")

    # Model (4bit)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        quantization_config=bnb_config,
        device_map="auto",
        attn_implementation=args.attn_implementation,
        trust_remote_code=True,
    )
    model.resize_token_embeddings(len(tokenizer))

    # Load SFT adapter (trainable)
    model = PeftModel.from_pretrained(model, args.sft_adapter, is_trainable=True)

    if args.hf_dataset:
        dataset = load_dataset(args.hf_dataset, split="train")
    else:
        dataset = load_dataset("json", data_files=args.data_file, split="train")
    print(f"Loaded {len(dataset)} training samples")

    training_args = DPOConfig(
        output_dir=args.output_dir,
        beta=args.beta,
        learning_rate=args.learning_rate,
        num_train_epochs=args.num_epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.micro_batch_size,
        gradient_accumulation_steps=grad_accum,
        logging_steps=5,
        save_strategy="epoch",
        max_length=args.max_length,
        max_prompt_length=args.max_prompt_length,
        bf16=True,
        remove_unused_columns=False,
        report_to="none",
    )

    trainer = DPOTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        args=training_args,
    )

    print("\nStarting DPO Training...")
    trainer.train()

    print("\nSaving model...")
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    print("=" * 60)
    print("DPO Training Completed!")
    print(f"Model saved to: {args.output_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
