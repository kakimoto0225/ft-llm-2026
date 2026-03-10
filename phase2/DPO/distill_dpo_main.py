
import argparse
import json
import os
import sys
import time
from typing import Dict, List, Any

# Ensure immediate log output
sys.stdout.reconfigure(line_buffering=True) if hasattr(sys.stdout, 'reconfigure') else None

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

def apply_qwen3_moe_vllm_compat_patch() -> None:
    # (Same patch code as SFT/distill_main.py, omitted for brevity but included in file)
    try:
        from vllm.model_executor.models.registry import ModelRegistry
        reg = ModelRegistry()
        return
    except:
        pass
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
            if "rotary_emb.inv_freq" in name: continue
            if "w2_weight_scale_inv" in name: continue
            for (param_name, weight_name, shard_id) in stacked_params_mapping:
                if weight_name not in name: continue
                if "mlp.experts" in name: continue
                remapped = name.replace(weight_name, param_name)
                if ((remapped.endswith(".bias") or remapped.endswith("_bias")) and remapped not in params_dict): continue
                if is_pp_missing_parameter(remapped, self): continue
                if remapped not in params_dict: continue
                param = params_dict[remapped]
                weight_loader = param.weight_loader
                weight_loader(param, loaded_weight, shard_id)
                break
            else:
                for mapping in expert_params_mapping:
                    param_name, weight_name, expert_id, shard_id = mapping
                    if weight_name not in name: continue
                    remapped = name.replace(weight_name, param_name)
                    if is_pp_missing_parameter(remapped, self): continue
                    if ((remapped.endswith(".bias") or remapped.endswith("_bias")) and remapped not in params_dict): continue
                    if remapped not in params_dict: continue
                    param = params_dict[remapped]
                    weight_loader = param.weight_loader
                    weight_loader(param, loaded_weight, remapped, shard_id=shard_id, expert_id=expert_id)
                    break
                else:
                    if ((name.endswith(".bias") or name.endswith("_bias")) and name not in params_dict): continue
                    if is_pp_missing_parameter(name, self): continue
                    if name.endswith("kv_scale"):
                        remapped_kv_scale_name = name.replace(".kv_scale", ".attn.kv_scale")
                        if remapped_kv_scale_name not in params_dict: continue
                        name = remapped_kv_scale_name
                    if name not in params_dict: continue
                    param = params_dict[name]
                    weight_loader = getattr(param, "weight_loader", default_weight_loader)
                    weight_loader(param, loaded_weight)
    vllm.model_executor.models.qwen2_moe.Qwen2MoeForCausalLM.load_weights = patched_load_weights

# --- DPO Dataset Processing ---

def process_openhermes(examples, dataset_name="openhermes_dpo"):
    processed = []
    for ex in examples:
        # Try to find input
        prompt = ex.get("input")
        if not prompt and "conversations" in ex and ex["conversations"]:
             # Try to find user message
             for turn in ex["conversations"]:
                 if turn.get("from") in ["human", "user"]:
                     prompt = turn.get("value")
                     break
        
        # Get reference output (optional, but good for few-shot context)
        # Often in 'conversations' as 'gpt' role, or we might ignore it.
        # SFT/prompts.py uses "Reference Solution", so providing the ground truth answer is helpful.
        solution = ""
        if "conversations" in ex and ex["conversations"]:
            for turn in ex["conversations"]:
                 if turn.get("from") in ["gpt", "assistant"]:
                     solution = turn.get("value")
                     break

        if prompt:
            processed.append({
                "problem": prompt,
                "solution": solution,
                "dataset": dataset_name
            })
    return processed

def process_ultrafeedback(examples, dataset_name="ultrafeedback"):
    processed = []
    for ex in examples:
        prompt = ex.get("prompt")
        # Ultrafeedback has 'chosen' list of dicts: [{'content': ..., 'role': ...}]
        solution = ""
        if "chosen" in ex and isinstance(ex["chosen"], list) and len(ex["chosen"]) > 0:
             # Assuming last message or finding assistant message
             for msg in ex["chosen"]:
                 if msg.get("role") == "assistant":
                     solution = msg.get("content")
                     # We usually take the last one, but let's take the first assistant resp found
                     break
        
        if prompt:
            processed.append({
                "problem": prompt,
                "solution": solution,
                "dataset": dataset_name
            })
    return processed

def load_and_normalize_datasets(base_dir, excluded_datasets=None, limit_per_dataset=None):
    if excluded_datasets is None: excluded_datasets = []
    all_items = []
    
    for root, dirs, files in os.walk(base_dir):
        if any(f.endswith('.arrow') for f in files): # Dataset directory
            if any(exc in root for exc in excluded_datasets):
                print(f"Excluding {root}")
                continue
            
            try:
                ds = load_from_disk(root)
                print(f"Loaded {root} ({len(ds)} samples)")
                
                if "openhermes_dpo" in root:
                    items = process_openhermes(ds, "openhermes_dpo")
                elif "ultrafeedback" in root:
                    items = process_ultrafeedback(ds, "ultrafeedback")
                else:
                    print(f"Warning: Unknown dataset {root}, skipping.")
                    continue
                
                if limit_per_dataset:
                    items = items[:limit_per_dataset]
                    print(f"Limited {root} to {len(items)} samples")
                
                all_items.extend(items)
            except Exception as e:
                print(f"Error loading {root}: {e}")
    return all_items

def shard_items(items: List[Dict], shard_idx: int, num_shards: int) -> List[Dict]:
    if num_shards <= 1: return items
    return items[shard_idx::num_shards]

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--output_file", required=True)
    parser.add_argument("--dataset_base", default=os.path.join(ROOT_DIR, "DPO", "dataset"))
    parser.add_argument("--include_source", action="store_true", default=True,
                        help="Include source folder datasets in DPO distillation (default: True)")
    parser.add_argument("--excluded_datasets", nargs="+", default=[])
    parser.add_argument("--max_new_tokens", type=int, default=1024) # Increased for thinking
    parser.add_argument("--max_model_len", type=int, default=4096)
    parser.add_argument("--tensor_parallel_size", type=int, default=1)
    parser.add_argument("--enforce_eager", action="store_true")
    parser.add_argument("--disable_chunked_prefill", action="store_true")
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.7)
    parser.add_argument("--max_num_seqs", type=int, default=16)
    parser.add_argument("--shard_idx", type=int, default=0)
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--limit_per_dataset", type=int, default=None)
    args = parser.parse_args()

    os.environ.setdefault("NUMEXPR_MAX_THREADS", "64")
    try: apply_qwen3_moe_vllm_compat_patch()
    except Exception as e: print(f"Patch warning: {e}")

    # If include_source is True, process all datasets (default)
    # If False, exclude source folder explicitly
    dataset_base = args.dataset_base
    excluded = list(args.excluded_datasets)
    if not args.include_source:
        excluded.append("source")
    
    t0 = time.time()
    all_items = load_and_normalize_datasets(dataset_base, excluded, args.limit_per_dataset)
    print(f"Total samples loaded: {len(all_items)}")
    
    items = shard_items(all_items, args.shard_idx, args.num_shards)
    print(f"Shard {args.shard_idx}/{args.num_shards}: processing {len(items)} samples")
    
    if not items: return

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    
    # Filter items by prompt length to avoid exceeding max_model_len
    prompts = []
    valid_items = []
    skipped_count = 0
    skipped_samples_info = []  # Track skipped samples for logging
    # Reserve more space: vLLM may add special tokens internally, and chat template processing
    # can add extra tokens. Use a larger safety margin to account for this.
    # Increased margin to 400 to handle vLLM internal processing variations
    max_prompt_tokens = args.max_model_len - args.max_new_tokens - 400  # Increased safety margin
    
    print(f"[Progress] Starting prompt length filtering...")
    print(f"[Progress] Max allowed prompt tokens: {max_prompt_tokens} (max_model_len={args.max_model_len}, max_new_tokens={args.max_new_tokens}, margin=400)")
    print(f"[Progress] Processing {len(items)} total samples...")
    
    for idx, it in enumerate(items):
        # Use SFT build_prompt (Problem + Solution few-shot)
        msgs = build_prompt(it["problem"], it["solution"])
        # Append <Problem> to force start
        text_input = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + "<Problem>"
        
        # Check prompt length
        prompt_tokens = tokenizer.encode(text_input, add_special_tokens=False)
        prompt_len = len(prompt_tokens)
        
        if prompt_len > max_prompt_tokens:
            skipped_count += 1
            skipped_samples_info.append({
                "index": idx,
                "prompt_length": prompt_len,
                "max_allowed": max_prompt_tokens
            })
            # Log every 100 skipped samples
            if skipped_count % 100 == 0:
                print(f"[Progress] Skipped {skipped_count} samples so far (latest: {prompt_len} tokens, max: {max_prompt_tokens})")
            continue
        
        prompts.append(text_input)
        valid_items.append(it)
        
        # Log progress every 1000 samples
        if len(prompts) % 1000 == 0:
            print(f"[Progress] Processed {len(prompts)} valid prompts, skipped {skipped_count} so far...")
    
    if skipped_count > 0:
        print(f"[Progress] Warning: Skipped {skipped_count} samples with prompts longer than {max_prompt_tokens} tokens")
        # Log statistics about skipped samples
        if skipped_samples_info:
            max_skipped_len = max(s["prompt_length"] for s in skipped_samples_info)
            min_skipped_len = min(s["prompt_length"] for s in skipped_samples_info)
            avg_skipped_len = sum(s["prompt_length"] for s in skipped_samples_info) / len(skipped_samples_info)
            print(f"[Progress] Skipped samples stats: min={min_skipped_len}, max={max_skipped_len}, avg={avg_skipped_len:.1f} tokens")
    
    if not prompts:
        print("Error: No valid prompts after filtering. Exiting.")
        return

    print(f"[Progress] Generating {len(prompts)} samples (skipped {skipped_count} long prompts)...")
    print("[Progress] Initializing vLLM...")
    llm = LLM(
        model=args.model,
        trust_remote_code=True,
        dtype="bfloat16",
        tensor_parallel_size=args.tensor_parallel_size,
        max_model_len=args.max_model_len,
        enforce_eager=args.enforce_eager,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_num_seqs=args.max_num_seqs,
        enable_chunked_prefill=not args.disable_chunked_prefill
    )

    sampling_params = SamplingParams(temperature=0.7, top_p=0.9, max_tokens=args.max_new_tokens)
    
    # Generate with error handling for prompts that exceed max_model_len
    # vLLM may reject prompts even after our pre-filtering due to internal processing
    outputs = []
    valid_output_items = []
    generation_errors = 0
    generation_error_details = []  # Track errors for analysis
    
    # Process in batches to handle errors gracefully
    batch_size = 100
    total_batches = (len(prompts) + batch_size - 1) // batch_size
    print(f"[Progress] Processing {total_batches} batches of size {batch_size}...")
    
    for i in range(0, len(prompts), batch_size):
        batch_num = i // batch_size + 1
        batch_prompts = prompts[i:i+batch_size]
        batch_items = valid_items[i:i+batch_size]
        
        # Log batch progress
        if batch_num % 10 == 0 or batch_num == 1:
            print(f"[Progress] Processing batch {batch_num}/{total_batches} (samples {i+1}-{min(i+batch_size, len(prompts))})...")
        
        try:
            batch_outputs = llm.generate(batch_prompts, sampling_params)
            outputs.extend(batch_outputs)
            valid_output_items.extend(batch_items)
            
            # Log progress every 10 batches
            if batch_num % 10 == 0:
                print(f"[Progress] Completed {batch_num}/{total_batches} batches: {len(outputs)} samples generated, {generation_errors} errors so far")
                sys.stdout.flush()  # Ensure immediate log output
        except ValueError as e:
            if "longer than the maximum model length" in str(e):
                # Process individually to skip problematic prompts
                print(f"[Progress] Warning: Batch {batch_num} had length errors, processing individually...")
                for j, (prompt, item) in enumerate(zip(batch_prompts, batch_items)):
                    try:
                        single_output = llm.generate([prompt], sampling_params)
                        outputs.extend(single_output)
                        valid_output_items.append(item)
                    except ValueError as ve:
                        if "longer than the maximum model length" in str(ve):
                            generation_errors += 1
                            # Extract prompt length from error message if possible
                            error_msg = str(ve)
                            prompt_len_match = None
                            if "length" in error_msg:
                                import re
                                match = re.search(r'length (\d+)', error_msg)
                                if match:
                                    prompt_len_match = int(match.group(1))
                            
                            error_info = {
                                "sample_index": i + j,
                                "vllm_prompt_length": prompt_len_match,
                                "error": error_msg[:200]
                            }
                            generation_error_details.append(error_info)
                            
                            if generation_errors <= 10 or generation_errors % 50 == 0:
                                print(f"[Progress] Skipping sample {i+j} due to prompt length: {error_msg[:150]}")
                        else:
                            raise
                    except Exception as ex:
                        # Handle other exceptions (e.g., Invalid prefix decoding errors)
                        generation_errors += 1
                        error_msg = str(ex)
                        error_info = {
                            "sample_index": i + j,
                            "vllm_prompt_length": None,
                            "error": error_msg[:200]
                        }
                        generation_error_details.append(error_info)
                        
                        if generation_errors <= 10 or generation_errors % 50 == 0:
                            print(f"[Progress] Skipping sample {i+j} due to generation error: {error_msg[:150]}")
            else:
                raise
        except Exception as e:
            # Handle other exceptions (e.g., Invalid prefix decoding errors) at batch level
            error_msg = str(e)
            if "Invalid prefix" in error_msg or "decoding stream" in error_msg:
                # Process individually to skip problematic prompts
                print(f"[Progress] Warning: Batch {batch_num} had decoding errors, processing individually...")
                for j, (prompt, item) in enumerate(zip(batch_prompts, batch_items)):
                    try:
                        single_output = llm.generate([prompt], sampling_params)
                        outputs.extend(single_output)
                        valid_output_items.append(item)
                    except Exception as ex:
                        generation_errors += 1
                        error_msg_ex = str(ex)
                        error_info = {
                            "sample_index": i + j,
                            "vllm_prompt_length": None,
                            "error": error_msg_ex[:200]
                        }
                        generation_error_details.append(error_info)
                        
                        if generation_errors <= 10 or generation_errors % 50 == 0:
                            print(f"[Progress] Skipping sample {i+j} due to generation error: {error_msg_ex[:150]}")
            else:
                raise
    
    if generation_errors > 0:
        print(f"[Progress] Warning: Skipped {generation_errors} additional samples during generation due to length errors")
        if generation_error_details:
            # Log statistics about generation errors
            vllm_lengths = [e["vllm_prompt_length"] for e in generation_error_details if e["vllm_prompt_length"] is not None]
            if vllm_lengths:
                print(f"[Progress] Generation error stats: min_vllm_length={min(vllm_lengths)}, max_vllm_length={max(vllm_lengths)}, avg_vllm_length={sum(vllm_lengths)/len(vllm_lengths):.1f}")
    
    os.makedirs(os.path.dirname(args.output_file), exist_ok=True)
    print(f"[Progress] Writing {len(outputs)} samples to {args.output_file}...")
    # Open file in write mode and write each sample immediately
    with open(args.output_file, "w", encoding="utf-8") as f:
        for idx, (output, it) in enumerate(zip(outputs, valid_output_items), 1):
            gen = output.outputs[0].text
            full = "<Problem>" + gen
            if "</Answer>" in full:
                full = full.split("</Answer>")[0] + "</Answer>"
            
            # SFT format output
            record = {
                "messages": [
                    {"role": "user", "content": f"<question>{it['problem']}</question>"},
                    {"role": "assistant", "content": full},
                ],
                "origin_dataset": it["dataset"],
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()  # Flush immediately to ensure data is written to disk
            
            # Log progress every 100 samples
            if idx % 100 == 0:
                print(f"[Progress] Written {idx}/{len(outputs)} samples to file...")
                sys.stdout.flush()  # Ensure immediate log output

    print(f"[Progress] Distillation complete. Output saved to {args.output_file}")
    print(f"[Progress] Summary: {len(outputs)} samples generated, {skipped_count} skipped during filtering, {generation_errors} skipped during generation")

if __name__ == "__main__":
    main()
