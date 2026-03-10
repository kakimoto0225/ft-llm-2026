#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
run_pipeline.py

Evaluate multiple private HuggingFace models on:
  - EDINET-Bench (fraud_detection, earnings_forecast, industry_prediction)
  - JP_Harness  (chabsa, cma_basics, cpa_audit, fp2, security_sales_1)
  - GSM8K

Usage:
    # Use HF_TOKEN env var (recommended)
    export HF_TOKEN=hf_xxxxx
    python eval/run_pipeline.py

    # Or pass token explicitly
    python eval/run_pipeline.py --hf_token hf_xxxxx

    # Smoke test (2 samples per benchmark)
    python eval/run_pipeline.py --max_samples 2

    # Specific models only
    python eval/run_pipeline.py --models Yana/compass-vlm Yana/compass-vlm-modelB
"""

import argparse
import json
import logging
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

EVAL_ROOT = Path(__file__).parent
REPO_ROOT = EVAL_ROOT.parent

# ============================================================================
# Target models and benchmarks
# ============================================================================
DEFAULT_MODELS = [
    "Yana/normal-1e-3-qa",
    "Yana/compass-vlm",
    "Yana/compass-vlm-modelB-phase2",
    "Yana/compass-vlm-modelB",
]

EDINET_TASKS = ["fraud_detection", "earnings_forecast", "industry_prediction"]
JP_HARNESS_TASKS = ["chabsa", "cma_basics", "cpa_audit", "fp2", "security_sales_1"]

EDINET_SPLIT = {
    "fraud_detection": "test",
    "earnings_forecast": "test",
    "industry_prediction": "train",
}


def model_dir_name(model_id: str) -> str:
    """Convert HF model ID to safe directory name."""
    return model_id.replace("/", "__")


# ============================================================================
# Dataset preparation
# ============================================================================
def ensure_datasets() -> None:
    """Download EDINET-Bench dataset if not present. GSM8K auto-downloads."""
    edinet_dir = EVAL_ROOT / "EDINET_Bench" / "dataset"
    edinet_tasks = ["fraud_detection.json", "earnings_forecast.json", "industry_prediction.json"]
    missing = [t for t in edinet_tasks if not (edinet_dir / t).exists()]

    if missing:
        logger.info(f"Downloading EDINET-Bench datasets ({', '.join(missing)}) ...")
        result = subprocess.run(
            [sys.executable, str(EVAL_ROOT / "download_datasets.py"), "--dataset", "edinet"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=600,
        )
        if result.returncode != 0:
            logger.error(f"EDINET download failed:\n{result.stderr[-500:]}")
            raise RuntimeError("Failed to download EDINET-Bench datasets")
        logger.info("EDINET-Bench datasets downloaded.")
    else:
        logger.info("EDINET-Bench datasets already present.")


# ============================================================================
# Build commands
# ============================================================================
def build_gsm8k_cmd(
    model_path: str,
    output_dir: str,
    *,
    max_samples: Optional[int] = None,
    use_chat_template: bool = True,
) -> List[str]:
    cmd = [sys.executable, str(EVAL_ROOT / "gsm8k" / "eval_gsm8k.py")]
    cmd += ["--model_path", model_path]
    cmd += ["--output_dir", output_dir]
    cmd += ["--torch_dtype", "auto"]
    if use_chat_template:
        cmd += ["--use_chat_template"]
    else:
        cmd += ["--no_chat_template"]
    if max_samples is not None:
        cmd += ["--max_samples", str(max_samples)]
    return cmd


def build_jp_harness_cmd(
    model_path: str,
    task: str,
    output_dir: str,
    *,
    max_samples: Optional[int] = None,
    use_chat_template: bool = True,
) -> List[str]:
    cmd = [sys.executable, str(EVAL_ROOT / "JP_Harness" / "eval_harness.py")]
    cmd += ["--model_path", model_path]
    cmd += ["--task", task]
    cmd += ["--output_dir", output_dir]
    if use_chat_template:
        cmd += ["--use_chat_template"]
    if max_samples is not None:
        cmd += ["--max_samples", str(max_samples)]
    return cmd


def build_edinet_cmd(
    model_path: str,
    task: str,
    output_dir: str,
    *,
    max_samples: Optional[int] = None,
    use_chat_template: bool = True,
) -> List[str]:
    cmd = [sys.executable, str(EVAL_ROOT / "EDINET_Bench" / "eval_edinet.py")]
    cmd += ["--model_path", model_path]
    cmd += ["--task", task]
    cmd += ["--output_dir", output_dir]
    cmd += ["--split", EDINET_SPLIT.get(task, "test")]
    if use_chat_template:
        cmd += ["--use_chat_template"]
    if max_samples is not None:
        cmd += ["--max_samples", str(max_samples)]
    return cmd


# ============================================================================
# Execution
# ============================================================================
def run_cmd(label: str, cmd: List[str], env: dict, timeout: int = 7200) -> Dict[str, Any]:
    """Run a single benchmark command and return status."""
    logger.info(f"  [{label}] starting ...")
    logger.info(f"    cmd: {' '.join(cmd)}")

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            cwd=str(REPO_ROOT),
            env=env,
            timeout=timeout,
        )
        if result.returncode != 0:
            stderr_tail = result.stderr.strip().split("\n")[-10:] if result.stderr else []
            logger.error(f"  [{label}] FAILED (exit {result.returncode})")
            for line in stderr_tail:
                logger.error(f"    {line}")
            return {"label": label, "status": "failed", "exit_code": result.returncode,
                    "error": "\n".join(stderr_tail)}

        logger.info(f"  [{label}] OK")
        return {"label": label, "status": "success", "exit_code": 0}

    except subprocess.TimeoutExpired:
        logger.error(f"  [{label}] TIMEOUT")
        return {"label": label, "status": "timeout", "error": "timeout"}
    except Exception as e:
        logger.error(f"  [{label}] ERROR: {e}")
        return {"label": label, "status": "error", "error": str(e)}


def collect_metrics(output_dir: str) -> Dict[str, Any]:
    """Recursively collect metrics from result JSONs."""
    summary = {}
    out_path = Path(output_dir)
    if not out_path.exists():
        return summary

    for json_file in out_path.rglob("*.json"):
        if json_file.name == "summary.json":
            continue
        try:
            with open(json_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            if "metrics" in data:
                rel = str(json_file.relative_to(out_path))
                summary[rel] = data["metrics"]
        except Exception:
            continue
    return summary


# ============================================================================
# Main
# ============================================================================
def main():
    parser = argparse.ArgumentParser(
        description="Evaluate private HF models on EDINET/JP_Harness/GSM8K",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--hf_token", type=str, default=None,
                        help="HuggingFace API token (or set HF_TOKEN env var)")
    parser.add_argument("--models", type=str, nargs="+", default=None,
                        help="Model IDs to evaluate (default: all 4 models)")
    parser.add_argument("--output_dir", type=str, default="./eval_results",
                        help="Root output directory")
    parser.add_argument("--max_samples", type=int, default=None,
                        help="Limit samples per benchmark (for smoke testing)")
    parser.add_argument("--use_chat_template", action="store_true", default=True,
                        help="Use chat template (default: True)")
    parser.add_argument("--no_chat_template", action="store_true",
                        help="Disable chat template")
    parser.add_argument("--timeout", type=int, default=7200,
                        help="Timeout per benchmark in seconds")
    parser.add_argument("--skip_gsm8k", action="store_true", help="Skip GSM8K")
    parser.add_argument("--skip_jp_harness", action="store_true", help="Skip JP_Harness")
    parser.add_argument("--skip_edinet", action="store_true", help="Skip EDINET-Bench")
    args = parser.parse_args()

    use_chat_template = args.use_chat_template and not args.no_chat_template
    models = args.models or DEFAULT_MODELS

    # ------------------------------------------------------------------
    # 1. HuggingFace authentication
    # ------------------------------------------------------------------
    hf_token = args.hf_token or os.environ.get("HF_TOKEN")
    if not hf_token:
        logger.error(
            "HuggingFace token required for private models.\n"
            "  Use --hf_token hf_xxxxx  or  set HF_TOKEN env var."
        )
        sys.exit(1)

    # Login so that cached credentials are available to subprocesses
    try:
        from huggingface_hub import login
        login(token=hf_token, add_to_git_credential=False)
        logger.info("HuggingFace authentication successful.")
    except Exception as e:
        logger.error(f"HuggingFace login failed: {e}")
        sys.exit(1)

    # Propagate token to subprocess environments
    env = os.environ.copy()
    env["HF_TOKEN"] = hf_token
    # Suppress tokenizers parallelism warnings in subprocesses
    env["TOKENIZERS_PARALLELISM"] = "false"

    # ------------------------------------------------------------------
    # 2. Download datasets
    # ------------------------------------------------------------------
    if not args.skip_edinet:
        ensure_datasets()

    # ------------------------------------------------------------------
    # 3. Build benchmark list
    # ------------------------------------------------------------------
    os.makedirs(args.output_dir, exist_ok=True)

    all_run_results: List[Dict[str, Any]] = []
    model_metrics: Dict[str, Dict[str, Any]] = {}

    logger.info("=" * 70)
    logger.info("Evaluation Pipeline")
    logger.info(f"Models: {models}")
    logger.info(f"Chat template: {use_chat_template}")
    logger.info(f"Max samples: {args.max_samples or 'all'}")
    logger.info(f"Output: {args.output_dir}")
    logger.info("=" * 70)

    # ------------------------------------------------------------------
    # 4. Run evaluations: for each model, run all benchmarks
    # ------------------------------------------------------------------
    for model_id in models:
        safe_name = model_dir_name(model_id)
        model_out = os.path.join(args.output_dir, safe_name)
        os.makedirs(model_out, exist_ok=True)

        logger.info("")
        logger.info("=" * 70)
        logger.info(f"Model: {model_id}")
        logger.info("=" * 70)

        model_results: List[Dict[str, Any]] = []

        # --- GSM8K ---
        if not args.skip_gsm8k:
            gsm8k_out = os.path.join(model_out, "gsm8k")
            cmd = build_gsm8k_cmd(
                model_id, gsm8k_out,
                max_samples=args.max_samples,
                use_chat_template=use_chat_template,
            )
            r = run_cmd(f"{safe_name}/gsm8k", cmd, env, timeout=args.timeout)
            model_results.append(r)
            all_run_results.append(r)

        # --- JP_Harness ---
        if not args.skip_jp_harness:
            jp_out = os.path.join(model_out, "jp_harness")
            for task in JP_HARNESS_TASKS:
                cmd = build_jp_harness_cmd(
                    model_id, task, jp_out,
                    max_samples=args.max_samples,
                    use_chat_template=use_chat_template,
                )
                r = run_cmd(f"{safe_name}/jp_harness/{task}", cmd, env, timeout=args.timeout)
                model_results.append(r)
                all_run_results.append(r)

        # --- EDINET-Bench ---
        if not args.skip_edinet:
            edinet_out = os.path.join(model_out, "edinet")
            for task in EDINET_TASKS:
                cmd = build_edinet_cmd(
                    model_id, task, edinet_out,
                    max_samples=args.max_samples,
                    use_chat_template=use_chat_template,
                )
                r = run_cmd(f"{safe_name}/edinet/{task}", cmd, env, timeout=args.timeout)
                model_results.append(r)
                all_run_results.append(r)

        # Collect this model's metrics
        model_metrics[model_id] = collect_metrics(model_out)

    # ------------------------------------------------------------------
    # 5. Summary
    # ------------------------------------------------------------------
    logger.info("")
    logger.info("=" * 70)
    logger.info("PIPELINE SUMMARY")
    logger.info("=" * 70)

    # Status table
    for r in all_run_results:
        icon = "OK" if r["status"] == "success" else "FAIL"
        logger.info(f"  [{icon:>4}] {r['label']}")

    # Metrics table
    logger.info("")
    logger.info("Metrics per model:")
    logger.info("-" * 70)
    for model_id in models:
        safe_name = model_dir_name(model_id)
        metrics = model_metrics.get(model_id, {})
        if not metrics:
            logger.info(f"  {model_id}: (no metrics collected)")
            continue

        logger.info(f"  {model_id}:")
        for path, m in sorted(metrics.items()):
            acc = m.get("accuracy", "N/A")
            if isinstance(acc, float):
                acc_str = f"{acc:.4f}"
            else:
                acc_str = str(acc)
            extra = ""
            if "mcc" in m:
                extra += f" | MCC={m['mcc']:.4f}"
            if "roc_auc" in m:
                extra += f" | AUC={m['roc_auc']:.4f}"
            if "macro_f1" in m:
                extra += f" | F1={m['macro_f1']:.4f}"
            logger.info(f"    {path}: acc={acc_str}{extra}")

    # Save summary JSON
    summary_path = os.path.join(args.output_dir, "pipeline_summary.json")
    summary_data = {
        "timestamp": datetime.now().isoformat(),
        "models": models,
        "use_chat_template": use_chat_template,
        "max_samples": args.max_samples,
        "run_results": all_run_results,
        "model_metrics": {mid: model_metrics.get(mid, {}) for mid in models},
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary_data, f, ensure_ascii=False, indent=2)
    logger.info(f"\nSummary saved to {summary_path}")
    logger.info("=" * 70)

    # Exit with error if any benchmark failed
    failed = [r for r in all_run_results if r["status"] != "success"]
    if failed:
        logger.warning(f"{len(failed)}/{len(all_run_results)} benchmarks failed.")
        sys.exit(1)


if __name__ == "__main__":
    main()
