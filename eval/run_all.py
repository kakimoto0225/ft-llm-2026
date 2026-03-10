#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
run_all.py

Unified evaluation runner for all benchmarks.
Runs selected (or all) evaluation tasks and produces a summary report.

Usage:
    # Run all benchmarks (LLM-only: GSM8K, MGSM-ja, JP Harness, EDINET)
    python eval/run_all.py --model_path /path/to/model --output_dir ./eval_results

    # Run all benchmarks including VLM (JDocQA)
    python eval/run_all.py --model_path /path/to/vlm --output_dir ./eval_results --include_vlm

    # Run specific benchmarks only
    python eval/run_all.py --model_path /path/to/model --output_dir ./eval_results \
        --benchmarks gsm8k mgsm_ja jp_harness

    # Quick smoke test (5 samples each)
    python eval/run_all.py --model_path /path/to/model --output_dir ./eval_results \
        --max_samples 5
"""

import argparse
import json
import logging
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

EVAL_ROOT = Path(__file__).parent
REPO_ROOT = EVAL_ROOT.parent

# All available benchmarks
ALL_LLM_BENCHMARKS = [
    "gsm8k",
    "mgsm_ja",
    "jp_harness_chabsa",
    "jp_harness_cma_basics",
    "jp_harness_cpa_audit",
    "jp_harness_fp2",
    "jp_harness_security_sales_1",
    "edinet_fraud_detection",
    "edinet_earnings_forecast",
    "edinet_industry_prediction",
]

VLM_BENCHMARKS = ["jdocqa"]


def build_command(
    benchmark: str,
    model_path: str,
    output_dir: str,
    *,
    max_samples: Optional[int] = None,
    base_model_path: Optional[str] = None,
    use_chat_template: bool = False,
    torch_dtype: str = "auto",
    vision_tower_name: str = "google/siglip2-giant-opt-patch16-384",
    llm_name_or_path: Optional[str] = None,
    extra_args: Optional[List[str]] = None,
) -> List[str]:
    """Build command line for a specific benchmark."""
    cmd = [sys.executable]

    if benchmark == "gsm8k":
        cmd += [str(EVAL_ROOT / "gsm8k" / "eval_gsm8k.py")]
        cmd += ["--model_path", model_path]
        cmd += ["--output_dir", os.path.join(output_dir, "gsm8k")]
        cmd += ["--torch_dtype", torch_dtype]
        if use_chat_template:
            cmd += ["--use_chat_template"]
        else:
            cmd += ["--no_chat_template"]

    elif benchmark == "mgsm_ja":
        cmd += [str(EVAL_ROOT / "gsm8k" / "eval_mgsm_ja.py")]
        cmd += ["--model_path", model_path]
        cmd += ["--output_dir", os.path.join(output_dir, "mgsm_ja")]
        cmd += ["--torch_dtype", torch_dtype]
        if use_chat_template:
            cmd += ["--use_chat_template"]
        else:
            cmd += ["--no_chat_template"]

    elif benchmark.startswith("jp_harness_"):
        task = benchmark.replace("jp_harness_", "")
        cmd += [str(EVAL_ROOT / "JP_Harness" / "eval_harness.py")]
        cmd += ["--model_path", model_path]
        cmd += ["--task", task]
        cmd += ["--output_dir", os.path.join(output_dir, "jp_harness")]
        if use_chat_template:
            cmd += ["--use_chat_template"]

    elif benchmark.startswith("edinet_"):
        task = benchmark.replace("edinet_", "")
        cmd += [str(EVAL_ROOT / "EDINET_Bench" / "eval_edinet.py")]
        cmd += ["--model_path", model_path]
        cmd += ["--task", task]
        cmd += ["--output_dir", os.path.join(output_dir, "edinet")]
        # industry_prediction only has train split in EDINET-Bench
        _EDINET_SPLIT = {
            "fraud_detection": "test",
            "earnings_forecast": "test",
            "industry_prediction": "train",
        }
        cmd += ["--split", _EDINET_SPLIT.get(task, "test")]
        if use_chat_template:
            cmd += ["--use_chat_template"]

    elif benchmark == "jdocqa":
        cmd += [str(EVAL_ROOT / "JDocQA" / "eval_jdocqa.py")]
        cmd += ["--model_path", model_path]
        cmd += ["--output_dir", os.path.join(output_dir, "jdocqa")]
        cmd += ["--vision_tower_name", vision_tower_name]
        if llm_name_or_path:
            cmd += ["--llm_name_or_path", llm_name_or_path]

    else:
        raise ValueError(f"Unknown benchmark: {benchmark}")

    if max_samples is not None:
        cmd += ["--max_samples", str(max_samples)]

    if base_model_path and benchmark != "jdocqa":
        cmd += ["--base_model_path", base_model_path]

    if extra_args:
        cmd += extra_args

    return cmd


def run_benchmark(
    benchmark: str,
    cmd: List[str],
) -> Dict[str, Any]:
    """Run a single benchmark and return results."""
    logger.info(f"\n{'='*60}")
    logger.info(f"Running: {benchmark}")
    logger.info(f"Command: {' '.join(cmd)}")
    logger.info(f"{'='*60}")

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            cwd=str(REPO_ROOT),
            timeout=7200,  # 2 hour timeout per benchmark
        )

        if result.returncode != 0:
            logger.error(f"[{benchmark}] FAILED (exit code {result.returncode})")
            if result.stderr:
                # Show last 20 lines of stderr
                stderr_lines = result.stderr.strip().split("\n")
                for line in stderr_lines[-20:]:
                    logger.error(f"  {line}")
            return {
                "benchmark": benchmark,
                "status": "failed",
                "exit_code": result.returncode,
                "error": result.stderr[-500:] if result.stderr else "",
            }

        logger.info(f"[{benchmark}] SUCCESS")
        return {
            "benchmark": benchmark,
            "status": "success",
            "exit_code": 0,
        }

    except subprocess.TimeoutExpired:
        logger.error(f"[{benchmark}] TIMEOUT (>2h)")
        return {
            "benchmark": benchmark,
            "status": "timeout",
            "error": "Exceeded 2-hour timeout",
        }
    except Exception as e:
        logger.error(f"[{benchmark}] ERROR: {e}")
        return {
            "benchmark": benchmark,
            "status": "error",
            "error": str(e),
        }


def collect_results(output_dir: str) -> Dict[str, Any]:
    """Collect all result JSON files from output directory."""
    summary = {}
    out_path = Path(output_dir)

    for json_file in out_path.rglob("*.json"):
        try:
            with open(json_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            if "metrics" in data:
                rel_path = json_file.relative_to(out_path)
                summary[str(rel_path)] = data["metrics"]
        except Exception:
            continue

    return summary


def print_summary(run_results: List[Dict], output_dir: str) -> None:
    """Print evaluation summary."""
    logger.info("\n" + "=" * 70)
    logger.info("EVALUATION SUMMARY")
    logger.info("=" * 70)

    # Run status
    for r in run_results:
        status_icon = "OK" if r["status"] == "success" else "FAIL"
        logger.info(f"  [{status_icon:>4}] {r['benchmark']}")

    # Metrics
    metrics_summary = collect_results(output_dir)
    if metrics_summary:
        logger.info("\nMetrics:")
        logger.info("-" * 70)
        for path, metrics in sorted(metrics_summary.items()):
            acc = metrics.get("accuracy", "N/A")
            if isinstance(acc, float):
                acc = f"{acc:.4f}"
            extra = ""
            if "mcc" in metrics:
                extra += f" | MCC={metrics['mcc']:.4f}"
            if "roc_auc" in metrics:
                extra += f" | ROC-AUC={metrics['roc_auc']:.4f}"
            if "macro_f1" in metrics:
                extra += f" | F1={metrics['macro_f1']:.4f}"
            logger.info(f"  {path}: acc={acc}{extra}")

    logger.info("=" * 70)

    # Save summary
    summary_path = os.path.join(output_dir, "summary.json")
    summary_data = {
        "timestamp": datetime.now().isoformat(),
        "run_results": run_results,
        "metrics": metrics_summary,
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary_data, f, ensure_ascii=False, indent=2)
    logger.info(f"Summary saved to {summary_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Unified evaluation runner",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--model_path", type=str, required=True, help="Model path")
    parser.add_argument("--output_dir", type=str, default="./eval_results", help="Output directory")
    parser.add_argument("--base_model_path", type=str, default=None, help="Base model for PEFT adapters")
    parser.add_argument("--benchmarks", type=str, nargs="+", default=None,
                        help="Specific benchmarks to run (default: all LLM benchmarks)")
    parser.add_argument("--include_vlm", action="store_true", help="Include JDocQA VLM evaluation")
    parser.add_argument("--max_samples", type=int, default=None, help="Limit samples (for testing)")
    parser.add_argument("--use_chat_template", action="store_true")
    parser.add_argument("--torch_dtype", type=str, default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    parser.add_argument("--vision_tower_name", type=str, default="google/siglip2-giant-opt-patch16-384")
    parser.add_argument("--llm_name_or_path", type=str, default=None,
                        help="Base LLM for VLM adapter-only checkpoints")
    args = parser.parse_args()

    # Determine which benchmarks to run
    if args.benchmarks:
        benchmarks = args.benchmarks
    else:
        benchmarks = list(ALL_LLM_BENCHMARKS)
        if args.include_vlm:
            benchmarks += VLM_BENCHMARKS

    os.makedirs(args.output_dir, exist_ok=True)

    logger.info("=" * 70)
    logger.info("Unified Evaluation Runner")
    logger.info(f"Model: {args.model_path}")
    logger.info(f"Benchmarks: {', '.join(benchmarks)}")
    logger.info(f"Output: {args.output_dir}")
    logger.info("=" * 70)

    run_results = []
    for benchmark in benchmarks:
        cmd = build_command(
            benchmark,
            args.model_path,
            args.output_dir,
            max_samples=args.max_samples,
            base_model_path=args.base_model_path,
            use_chat_template=args.use_chat_template,
            torch_dtype=args.torch_dtype,
            vision_tower_name=args.vision_tower_name,
            llm_name_or_path=args.llm_name_or_path,
        )
        result = run_benchmark(benchmark, cmd)
        run_results.append(result)

    print_summary(run_results, args.output_dir)


if __name__ == "__main__":
    main()
