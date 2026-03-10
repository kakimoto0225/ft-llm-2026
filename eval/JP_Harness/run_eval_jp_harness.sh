#!/bin/bash
# =============================================================================
# run_eval_jp_harness.sh
#
# Submit JP_Harness evaluation (PBS) from the repo root.
#
# Usage (recommended):
#   cd {REPO_ROOT}/eval
#   bash JP_Harness/run_eval_jp_harness.sh \
#       --llm-path /path/to/model \
#       --task chabsa
#
# Options:
#   --llm-path PATH         (required) Hugging Face model directory
#   --task TASK             (required) Task name (chabsa, cma_basics, cpa_audit, fp2, security_sales_1)
#   --output-dir PATH        (optional) default: outputs/JP_harness/<task>
#   --max-samples N          (optional) Evaluate only first N samples (for testing)
#
# Notes:
# - JP_Harness datasets are bundled in jlm_fin_eval/datasets/
# - You can still run qsub directly, but wrapper avoids PBS_O_WORKDIR pitfalls.
# =============================================================================

set -eu -o pipefail

usage() {
  cat <<'EOF'
Usage:
  bash JP_Harness/run_eval_jp_harness.sh --llm-path PATH --task TASK [options]

Options:
  --llm-path PATH           Hugging Face model directory (required)
  --task TASK               Task name: chabsa, cma_basics, cpa_audit, fp2, security_sales_1 (required)
  --output-dir PATH         Output directory (default: outputs/JP_harness/<task>)
  --max-samples N           Evaluate only first N samples (for testing)
  -h, --help                Show help

Examples:
  bash JP_Harness/run_eval_jp_harness.sh \
    --llm-path {MODEL_PATH}/llm-jp-4-8b-local/v4-8b-decay2m-ipt_v3.1-instruct4 \
    --task chabsa

  bash JP_Harness/run_eval_jp_harness.sh \
    --llm-path /path/to/model \
    --task cpa_audit \
    --max-samples 50
EOF
}

LLM_PATH=""
TASK=""
OUTPUT_DIR=""
MAX_SAMPLES=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --llm-path)
      LLM_PATH="$2"; shift 2 ;;
    --task)
      TASK="$2"; shift 2 ;;
    --output-dir)
      OUTPUT_DIR="$2"; shift 2 ;;
    --max-samples)
      MAX_SAMPLES="$2"; shift 2 ;;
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

if [[ -z "$TASK" ]]; then
  echo "ERROR: --task is required" >&2
  usage
  exit 1
fi

# Validate task name
VALID_TASKS="chabsa cma_basics cpa_audit fp2 security_sales_1"
if ! echo "$VALID_TASKS" | grep -qw "$TASK"; then
  echo "ERROR: Invalid task: $TASK. Must be one of: $VALID_TASKS" >&2
  exit 1
fi

if [[ ! -d "$LLM_PATH" ]]; then
  echo "ERROR: LLM path does not exist: $LLM_PATH" >&2
  exit 1
fi

# Resolve repo root (this file lives at JP_Harness/run_eval_jp_harness.sh)
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

cd "${REPO_ROOT}"

# Set default output directory if not provided
if [[ -z "$OUTPUT_DIR" ]]; then
  OUTPUT_DIR="{REPO_ROOT}/eval/outputs/JP_harness/${TASK}"
fi

ENV_VARS="LLM_PATH=${LLM_PATH},TASK=${TASK},OUTPUT_DIR=${OUTPUT_DIR}"
if [[ -n "$MAX_SAMPLES" ]]; then
  ENV_VARS="${ENV_VARS},MAX_SAMPLES=${MAX_SAMPLES}"
fi

echo "============================================================"
echo "JP_Harness Evaluation Job Submission"
echo "Repo Root:  ${REPO_ROOT}"
echo "LLM Path:   ${LLM_PATH}"
echo "Task:       ${TASK}"
echo "Output Dir: ${OUTPUT_DIR}"
if [[ -n "$MAX_SAMPLES" ]]; then
  echo "Max Samples: ${MAX_SAMPLES}"
fi
echo "============================================================"

qsub \
  -P gch51701 \
  -v "${ENV_VARS}" \
  -o /dev/null \
  -e /dev/null \
  JP_Harness/script/run_test.sh

echo "Job submitted. Check JP_Harness/script/logs/*.out/*.err"
