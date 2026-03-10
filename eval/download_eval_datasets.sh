#!/bin/bash
# Download evaluation datasets for FT-LLM 2026
# Usage: bash eval/download_eval_datasets.sh

set -e

echo "=== Downloading evaluation datasets ==="

# Load .env if exists
if [ -f .env ]; then
    echo "Loading .env file..."
    export $(grep -v '^#' .env | xargs)
fi

# GSM8K (from HuggingFace)
echo ""
echo "--- GSM8K ---"
echo "Source: https://github.com/openai/grade-school-math"
python -c "
from datasets import load_dataset
ds = load_dataset('openai/gsm8k', 'main')
print(f'GSM8K: {len(ds[\"test\"])} test samples loaded')
" 2>/dev/null && echo "GSM8K: OK (auto-downloaded by HuggingFace)" || echo "GSM8K: Failed to load. Install: pip install datasets"

# JP Harness (included in repo)
echo ""
echo "--- JP Financial Harness ---"
echo "Source: https://github.com/pfnet-research/japanese-lm-fin-harness"
if [ -d "eval/JP_Harness/jlm_fin_eval/datasets" ]; then
    echo "JP Harness: OK (datasets already included in repository)"
    for task in chabsa cma_basics cpa_audit fp2 security_sales_1; do
        if [ -d "eval/JP_Harness/jlm_fin_eval/datasets/$task" ]; then
            echo "  - $task: found"
        else
            echo "  - $task: NOT FOUND"
        fi
    done
else
    echo "JP Harness: datasets not found in eval/JP_Harness/jlm_fin_eval/datasets/"
    echo "Please check the repository structure."
fi

# EDINET-Bench (from HuggingFace / GitHub)
echo ""
echo "--- EDINET-Bench ---"
echo "Source: https://github.com/SakanaAI/EDINET-Bench"
python -c "
from datasets import load_dataset
for task in ['fraud_detection', 'earnings_forecast', 'industry_prediction']:
    try:
        ds = load_dataset('SakanaAI/EDINET-Bench', task)
        print(f'EDINET-Bench/{task}: {len(ds[\"test\"])} test samples')
    except Exception as e:
        print(f'EDINET-Bench/{task}: Failed - {e}')
" 2>/dev/null && echo "EDINET-Bench: OK" || echo "EDINET-Bench: Failed to load. Install: pip install datasets"

echo ""
echo "=== Download complete ==="
echo ""
echo "To run evaluations:"
echo "  python eval/gsm8k/eval_gsm8k.py --model_path <MODEL> --output_dir ./eval_results/gsm8k"
echo "  python eval/JP_Harness/eval_harness.py --model_path <MODEL> --task chabsa --output_dir ./eval_results/jp_harness"
echo "  python eval/EDINET_Bench/eval_edinet.py --model_path <MODEL> --task fraud_detection --output_dir ./eval_results/edinet"
