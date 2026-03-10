import argparse
import json
import os
import sys
import time
from typing import Dict, List

from datasets import load_from_disk

# vLLM + Qwen3(MoE FP8) compat
from vllm import LLM, SamplingParams

ROOT_DIR = "{REPO_ROOT}/phase2"
SFT_DIR = os.path.join(ROOT_DIR, "SFT")
sys.path.append(SFT_DIR)

try:
    from prompts import build_prompt
except Exception as e:
    raise RuntimeError(f"Failed to import SFT/prompts.py: {e}")

# 除外リスト（デフォルト: すべてのデータセットを含む）
EXCLUDED_DATASETS = []


def apply_qwen3_moe_vllm_compat_patch() -> None:
    """
    Qwen3-30B-A3B-Thinking-2507-FP8 is reported as Qwen3MoeForCausalLM.
    With vLLM 0.11.0+, Qwen3MoeForCausalLM should be natively supported.
    This patch is kept for backward compatibility but may not be needed.
    """
    try:
        # Check if Qwen3MoeForCausalLM is supported
        from vllm.model_executor.models.registry import ModelRegistry
        reg = ModelRegistry()
        # Try to check if Qwen3Moe is supported
        # If it is, we don't need the patch
        return  # vLLM 0.11.0+ should support Qwen3Moe natively
    except:
        pass
    
    # Fallback: apply patch for older vLLM versions
    import vllm.model_executor.models.qwen2_moe
    from vllm.model_executor.layers.fused_moe import FusedMoE
    from vllm.model_executor.models.utils import is_pp_missing_parameter
    from vllm.model_executor.model_loader.weight_utils import default_weight_loader

    def patched_load_weights(self, weights):
        stacked_params_mapping = [
            ("qkv_proj", "q_proj", "q"),
            ("qkv_proj", "k_proj", "k"),
            ("qkv_proj", "v_proj", "v"),
            ("gate_up_proj", "gate_proj", 0),
            ("gate_up_proj", "up_proj", 1),
        ]

        expert_params_mapping = FusedMoE.make_expert_params_mapping(
            ckpt_gate_proj_name="gate_proj",
            ckpt_down_proj_name="down_proj",
            ckpt_up_proj_name="up_proj",
            num_experts=self.config.num_experts,
        )

        params_dict = dict(self.named_parameters())
        for name, loaded_weight in weights:
            if "rotary_emb.inv_freq" in name:
                continue

            # Ignore known incompatible Qwen3 FP8 weights (seen in prior experiments).
            if "w2_weight_scale_inv" in name:
                continue

            for (param_name, weight_name, shard_id) in stacked_params_mapping:
                if weight_name not in name:
                    continue
                if "mlp.experts" in name:
                    continue
                remapped = name.replace(weight_name, param_name)
                if ((remapped.endswith(".bias") or remapped.endswith("_bias"))
                        and remapped not in params_dict):
                    continue
                if is_pp_missing_parameter(remapped, self):
                    continue
                if remapped not in params_dict:
                    continue

                param = params_dict[remapped]
                weight_loader = param.weight_loader
                weight_loader(param, loaded_weight, shard_id)
                break
            else:
                for mapping in expert_params_mapping:
                    param_name, weight_name, expert_id, shard_id = mapping
                    if weight_name not in name:
                        continue
                    remapped = name.replace(weight_name, param_name)
                    if is_pp_missing_parameter(remapped, self):
                        continue
                    if ((remapped.endswith(".bias") or remapped.endswith("_bias"))
                            and remapped not in params_dict):
                        continue
                    if remapped not in params_dict:
                        continue

                    param = params_dict[remapped]
                    weight_loader = param.weight_loader
                    weight_loader(
                        param,
                        loaded_weight,
                        remapped,
                        shard_id=shard_id,
                        expert_id=expert_id,
                    )
                    break
                else:
                    if ((name.endswith(".bias") or name.endswith("_bias"))
                            and name not in params_dict):
                        continue
                    if is_pp_missing_parameter(name, self):
                        continue
                    if name.endswith("kv_scale"):
                        remapped_kv_scale_name = name.replace(
                            ".kv_scale", ".attn.kv_scale")
                        if remapped_kv_scale_name not in params_dict:
                            continue
                        name = remapped_kv_scale_name

                    if name not in params_dict:
                        continue

                    param = params_dict[name]
                    weight_loader = getattr(param, "weight_loader",
                                            default_weight_loader)
                    weight_loader(param, loaded_weight)

    vllm.model_executor.models.qwen2_moe.Qwen2MoeForCausalLM.load_weights = patched_load_weights


# --- Dataset processing functions (from distill_main.py) ---

def process_gsm8k(examples, dataset_name="gsm8k"):
    processed = []
    for ex in examples:
        processed.append({
            "problem": ex['question'],
            "solution": ex['answer'],
            "dataset": dataset_name
        })
    return processed


def process_math(examples, dataset_name="math"):
    processed = []
    for ex in examples:
        processed.append({
            "problem": ex['problem'],
            "solution": ex['solution'],
            "dataset": dataset_name
        })
    return processed


def process_svamp(examples, dataset_name="svamp"):
    processed = []
    for ex in examples:
        q_text = f"{ex['Body']} {ex['Question']}".strip()
        ref = f"Equation: {ex['Equation']}\nAnswer: {ex['Answer']}"
        processed.append({
            "problem": q_text,
            "solution": ref,
            "dataset": dataset_name
        })
    return processed


def process_aqua(examples, dataset_name="aqua"):
    processed = []
    for ex in examples:
        processed.append({
            "problem": ex['prompt'],
            "solution": ex['completion'],
            "dataset": dataset_name
        })
    return processed


def process_mgsm(examples, dataset_name="mgsm_ja"):
    processed = []
    for ex in examples:
        processed.append({
            "problem": ex['question'],
            "solution": ex['answer'],
            "dataset": dataset_name
        })
    return processed


def process_openr1(examples, dataset_name="openr1_math"):
    processed = []
    for ex in examples:
        processed.append({
            "problem": ex['problem'],
            "solution": ex['solution'],
            "dataset": dataset_name
        })
    return processed


def process_orca(examples, dataset_name="orca_math"):
    processed = []
    for ex in examples:
        processed.append({
            "problem": ex['question'],
            "solution": ex['answer'],
            "dataset": dataset_name
        })
    return processed


def process_numina(examples, dataset_name="numina_math"):
    processed = []
    for ex in examples:
        processed.append({
            "problem": ex['problem'],
            "solution": ex['solution'],
            "dataset": dataset_name
        })
    return processed


def process_omr(examples, dataset_name="open_math_reasoning"):
    processed = []
    for ex in examples:
        sol = ex.get('expected_answer') or ex.get('solution') or ""
        processed.append({
            "problem": ex['problem'],
            "solution": sol,
            "dataset": dataset_name
        })
    return processed


def process_math_instruct(examples, dataset_name="math_instruct"):
    processed = []
    for ex in examples:
        processed.append({
            "problem": ex['instruction'],
            "solution": ex['output'],
            "dataset": dataset_name
        })
    return processed


def load_and_normalize_datasets(base_dir, excluded_datasets=None, limit_per_dataset=None):
    """
    Recursively scans base_dir for datasets and normalizes them into a common format.
    Returns a unified list of dicts: {'problem': ..., 'solution': ..., 'dataset': ...}
    """
    if excluded_datasets is None:
        excluded_datasets = []
    
    all_items = []
    
    for root, dirs, files in os.walk(base_dir):
        if any(f.endswith('.arrow') for f in files):
            # Check if this dataset should be excluded
            should_exclude = any(excluded in root for excluded in excluded_datasets)
            if should_exclude:
                print(f"Excluding {root} (matched exclusion pattern)")
                continue
            
            try:
                ds = load_from_disk(root)
                ds_len = len(ds)
                print(f"Loaded {root} ({ds_len} samples)")
                
                # Determine type based on path
                if "gsm8k" in root:
                    items = process_gsm8k(ds, "gsm8k")
                elif "math" in root and "hendrycks" not in root and "math_instruct" not in root and "numina_math" not in root and "openr1_math" not in root and "orca_math" not in root:
                    items = process_math(ds, "math")
                elif "hendrycks" in root:
                    subset = os.path.basename(root)
                    items = process_math(ds, f"hendrycks_{subset}")
                elif "svamp" in root:
                    items = process_svamp(ds, "svamp")
                elif "aqua" in root:
                    items = process_aqua(ds, "aqua")
                elif "mgsm_ja" in root:
                    items = process_mgsm(ds, "mgsm_ja")
                elif "openr1_math" in root:
                    items = process_openr1(ds, "openr1_math")
                elif "orca_math" in root:
                    items = process_orca(ds, "orca_math")
                elif "numina_math" in root:
                    items = process_numina(ds, "numina_math")
                elif "open_math_reasoning" in root:
                    items = process_omr(ds, "open_math_reasoning")
                elif "math_instruct" in root:
                    items = process_math_instruct(ds, "math_instruct")
                else:
                    print(f"Warning: Unknown dataset format for {root}. Skipping.")
                    continue
                
                if limit_per_dataset:
                    items = items[:limit_per_dataset]
                    print(f"Limited {root} to {len(items)} samples")

                all_items.extend(items)
                
            except Exception as e:
                print(f"Error loading {root}: {e}")

    return all_items


def shard_items(items: List[Dict], shard_idx: int, num_shards: int) -> List[Dict]:
    if num_shards <= 1:
        return items
    return items[shard_idx::num_shards]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="vLLM model path")
    parser.add_argument("--output_file", required=True)
    parser.add_argument("--dataset_base", default=os.path.join(ROOT_DIR, "SFT", "dataset"))
    parser.add_argument("--excluded_datasets", nargs="+", default=EXCLUDED_DATASETS,
                        help="Datasets to exclude (default: numina_math, orca_math)")
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--max_model_len", type=int, default=4096)
    parser.add_argument("--tensor_parallel_size", type=int, default=1)
    parser.add_argument("--enforce_eager", action="store_true",
                        help="Disable CUDA graph capture")
    parser.add_argument("--disable_chunked_prefill", action="store_true",
                        help="Disable chunked prefill")
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.7,
                        help="GPU memory utilization")
    parser.add_argument("--max_num_seqs", type=int, default=16,
                        help="Max number of sequences to process in parallel")
    parser.add_argument("--shard_idx", type=int, default=0)
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--limit_per_dataset", type=int, default=None,
                        help="Limit samples per dataset (for testing)")
    args = parser.parse_args()

    # Limit numexpr thread warning spam
    os.environ.setdefault("NUMEXPR_MAX_THREADS", "64")
    os.environ.setdefault("NUMEXPR_NUM_THREADS", "64")

    # Apply Qwen3 MoE compatibility patch if needed
    try:
        apply_qwen3_moe_vllm_compat_patch()
    except Exception as e:
        print(f"Warning: Qwen3 MoE patch failed (may not be needed): {e}")

    t0 = time.time()
    # Load all datasets with exclusion
    all_items = load_and_normalize_datasets(
        args.dataset_base,
        excluded_datasets=args.excluded_datasets,
        limit_per_dataset=args.limit_per_dataset
    )
    print(f"Total samples loaded: {len(all_items)}")
    
    # Shard the items
    items = shard_items(all_items, args.shard_idx, args.num_shards)
    print(f"Shard {args.shard_idx}/{args.num_shards}: processing {len(items)} samples")
    t_load = time.time()

    if len(items) == 0:
        print("No items to process for this shard.")
        return

    # Tokenizer is only used for chat template rendering
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)

    prompts = []
    for it in items:
        msgs = build_prompt(it["problem"], it["solution"])
        text_input = tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True
        ) + "<Problem>"
        prompts.append(text_input)

    t_prompt = time.time()

    llm_kwargs = dict(
        model=args.model,
        trust_remote_code=True,
        dtype="bfloat16",
        tensor_parallel_size=args.tensor_parallel_size,
        max_model_len=args.max_model_len,
        enforce_eager=args.enforce_eager,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_num_seqs=args.max_num_seqs,
    )
    if args.disable_chunked_prefill:
        llm_kwargs["enable_chunked_prefill"] = False

    print(f"Initializing vLLM model...")
    llm = LLM(**llm_kwargs)
    t_init = time.time()

    sampling_params = SamplingParams(
        temperature=0.7,
        top_p=0.9,
        max_tokens=args.max_new_tokens,
    )

    # Process prompts in batches and write incrementally
    batch_size = min(args.max_num_seqs, len(prompts))
    
    os.makedirs(os.path.dirname(args.output_file), exist_ok=True)
    print(f"Generating {len(prompts)} samples and writing incrementally to {args.output_file}...")
    
    # Generate and write
    with open(args.output_file, "w", encoding="utf-8") as f_out:
        for i in range(0, len(prompts), batch_size):
            batch_prompts = prompts[i:i + batch_size]
            batch_items = items[i:i + batch_size]
            
            batch_outputs = llm.generate(batch_prompts, sampling_params)
            
            for output, it in zip(batch_outputs, batch_items):
                gen = output.outputs[0].text
                full = "<Problem>" + gen
                if "</Answer>" in full:
                    full = full.split("</Answer>")[0] + "</Answer>"
                
                record = {
                    "messages": [
                        {"role": "user", "content": f"<question>{it['problem']}</question>"},
                        {"role": "assistant", "content": full},
                    ],
                    "origin_dataset": it["dataset"],
                }
                f_out.write(json.dumps(record, ensure_ascii=False) + "\n")
            
            # Flush to ensure data persistence
            f_out.flush()

            if (i + batch_size) % (batch_size * 10) == 0:
                print(f"Processed {min(i + batch_size, len(prompts))}/{len(prompts)} samples...")
    
    t_gen = time.time()

    # Timing report
    n = len(prompts)
    print("=== vLLM Distill Production Summary ===")
    print(f"model: {args.model}")
    print(f"tp: {args.tensor_parallel_size} | max_model_len: {args.max_model_len} | max_new_tokens: {args.max_new_tokens}")
    print(f"excluded_datasets: {args.excluded_datasets}")
    print(f"shard: {args.shard_idx}/{args.num_shards} | processed: {n}")
    print(f"t_load:   {t_load - t0:.2f}s")
    print(f"t_prompt: {t_prompt - t_load:.2f}s")
    print(f"t_init:   {t_init - t_prompt:.2f}s")
    print(f"t_gen:    {t_gen - t_init:.2f}s")
    if t_gen > t_init and n > 0:
        print(f"throughput(samples/s): {n / (t_gen - t_init):.4f}")
    print(f"output: {args.output_file}")


if __name__ == "__main__":
    main()
