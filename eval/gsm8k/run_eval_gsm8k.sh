#!/bin/bash
# =============================================================================
# run_eval_gsm8k.sh
#
# Submit GSM8K evaluation (PBS) from the repo root (Phase2-style).
#
# Usage (recommended):
#   cd {REPO_ROOT}/eval
#   bash gsm8k/run_eval_gsm8k.sh --llm-path /path/to/model
#
# Options:
#   --llm-path PATH         (required) Hugging Face model directory
#   --output-dir PATH       (optional) default: outputs/gsm8k
#   --cache-dir PATH        (optional) default: /groups/.../cache/huggingface
#   --n-shots N             (optional) default: 8
#   --use-cot {true|false}  (optional) default: true
#   --use-chat-template {true|false} (optional) default: true
#
# Notes:
# - GSM8K dataset is downloaded via HF Datasets into CACHE_DIR (cache root).
# - You can still run qsub directly, but wrapper avoids PBS_O_WORKDIR pitfalls.
# =============================================================================

set -eu -o pipefail

usage() {
  cat <<'EOF'
Usage:
  bash gsm8k/run_eval_gsm8k.sh --llm-path PATH [options]

Options:
  --llm-path PATH           Hugging Face model directory (required)
  --output-dir PATH         Output directory (default: outputs/gsm8k)
  --cache-dir PATH          HF cache root (default: {EXTERNAL_BASE_PATH}/cache/huggingface)
  --n-shots N               Few-shot examples 0-8 (default: 8)
  --use-cot true|false      Use Chain-of-Thought (default: true)
  --use-chat-template true|false  Use chat template (default: true)
  -h, --help                Show help

Examples:
  bash gsm8k/run_eval_gsm8k.sh \
    --llm-path {MODEL_PATH}/llm-jp-4-8b-local/v4-8b-decay2m-ipt_v3.1-instruct4

  bash gsm8k/run_eval_gsm8k.sh \
    --llm-path /path/to/model --n-shots 0 --use-cot false
EOF
}

LLM_PATH=""
OUTPUT_DIR="{REPO_ROOT}/eval/outputs/gsm8k"
CACHE_DIR="{EXTERNAL_BASE_PATH}/cache/huggingface"
N_SHOTS="8"
USE_COT="true"
USE_CHAT_TEMPLATE="true"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --llm-path)
      LLM_PATH="$2"; shift 2 ;;
    --output-dir)
      OUTPUT_DIR="$2"; shift 2 ;;
    --cache-dir)
      CACHE_DIR="$2"; shift 2 ;;
    --n-shots)
      N_SHOTS="$2"; shift 2 ;;
    --use-cot)
      USE_COT="$2"; shift 2 ;;
    --use-chat-template)
      USE_CHAT_TEMPLATE="$2"; shift 2 ;;
    -h|--help)
      usage; exit 0 ;;
    *)
      echo "ERROR: Unknown argument: $1" >&2
      usage
      exit 1
      ;;
  esac
done

if [[ -z "$LLM_PATH" ]]; then
  echo "ERROR: --llm-path is required" >&2
  usage
  exit 1
fi

if [[ ! -d "$LLM_PATH" ]]; then
  echo "ERROR: LLM path does not exist: $LLM_PATH" >&2
  exit 1
fi

if [[ "$USE_COT" != "true" && "$USE_COT" != "false" ]]; then
  echo "ERROR: --use-cot must be true or false" >&2
  exit 1
fi

if [[ "$USE_CHAT_TEMPLATE" != "true" && "$USE_CHAT_TEMPLATE" != "false" ]]; then
  echo "ERROR: --use-chat-template must be true or false" >&2
  exit 1
fi

# Resolve repo root (this file lives at gsm8k/run_eval_gsm8k.sh)
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

cd "${REPO_ROOT}"

ENV_VARS="LLM_PATH=${LLM_PATH},OUTPUT_DIR=${OUTPUT_DIR},CACHE_DIR=${CACHE_DIR},N_SHOTS=${N_SHOTS},USE_COT=${USE_COT},USE_CHAT_TEMPLATE=${USE_CHAT_TEMPLATE}"

echo "============================================================"
echo "GSM8K Evaluation Job Submission (gsm8k)"
echo "Repo Root:  ${REPO_ROOT}"
echo "LLM Path:   ${LLM_PATH}"
echo "Output Dir: ${OUTPUT_DIR}"
echo "Cache Dir:  ${CACHE_DIR}"
echo "N-shots:    ${N_SHOTS}"
echo "Use CoT:    ${USE_COT}"
echo "Chat Tpl:   ${USE_CHAT_TEMPLATE}"
echo "============================================================"

qsub \
  -P gch51701 \
  -v "${ENV_VARS}" \
  -o /dev/null \
  -e /dev/null \
  gsm8k/script/run_test.sh

echo "Job submitted. Check gsm8k/logs/*.out/*.err"
