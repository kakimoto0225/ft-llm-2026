#!/bin/bash
# =============================================================================
# run_eval_jdocqa.sh
#
# Submit JDocQA evaluation (PBS) from the repo root (EDINET_Bench-style wrapper).
#
# Usage:
#   cd {REPO_ROOT}/eval
#   bash JDocQA/run_eval_jdocqa.sh --llm-path /path/to/model
#
# Options:
#   --llm-path PATH         (required) Hugging Face model directory
#   --output-dir PATH       (optional) default: outputs/JDocQA
#   --tasks CSV             (optional) default: jdocqa
#   --max-samples N         (optional) default: (no limit)
#   --n-shots N             (optional) default: 0
#   --use-cot {true|false}  (optional) default: false
#   --use-chat-template {true|false} (optional) default: false
# =============================================================================

set -eu -o pipefail

usage() {
  cat <<'EOF'
Usage:
  bash JDocQA/run_eval_jdocqa.sh --llm-path PATH [options]

Options:
  --llm-path PATH        Hugging Face model directory (required)
  --output-dir PATH      Output directory root (default: outputs/JDocQA)
  --tasks CSV            Comma-separated tasks (default: jdocqa)
  --max-samples N        Limit samples per task (default: no limit)
  --n-shots N            Few-shot examples (default: 0)
  --use-cot true|false   Use Chain-of-Thought prompting (default: false)
  --use-chat-template true|false  Use chat template (default: false)
  -h, --help             Show help
EOF
}

LLM_PATH=""
OUTPUT_DIR="{REPO_ROOT}/eval/outputs/JDocQA"
TASKS="jdocqa"
MAX_SAMPLES=""
N_SHOTS="0"
USE_COT="false"
USE_CHAT_TEMPLATE="false"
LLM_BASE=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --llm-path)
      LLM_PATH="$2"; shift 2 ;;
    --output-dir)
      OUTPUT_DIR="$2"; shift 2 ;;
    --tasks)
      TASKS="$2"; shift 2 ;;
    --max-samples)
      MAX_SAMPLES="$2"; shift 2 ;;
    --n-shots)
      N_SHOTS="$2"; shift 2 ;;
    --use-cot)
      USE_COT="$2"; shift 2 ;;
    --use-chat-template)
      USE_CHAT_TEMPLATE="$2"; shift 2 ;;
    --llm-base)
      LLM_BASE="$2"; shift 2 ;;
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

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

cd "${REPO_ROOT}"

TASKS_ESCAPED="${TASKS//,/\\,}"

ENV_VARS="LLM_PATH=${LLM_PATH},OUTPUT_DIR=${OUTPUT_DIR},TASKS=${TASKS_ESCAPED},N_SHOTS=${N_SHOTS},USE_COT=${USE_COT},USE_CHAT_TEMPLATE=${USE_CHAT_TEMPLATE}"
if [[ -n "${MAX_SAMPLES}" ]]; then
  ENV_VARS="${ENV_VARS},MAX_SAMPLES=${MAX_SAMPLES}"
fi
if [[ -n "${LLM_BASE}" ]]; then
  ENV_VARS="${ENV_VARS},LLM_BASE=${LLM_BASE}"
else
  ENV_VARS="${ENV_VARS},LLM_BASE=${LLM_PATH}"
fi

echo "============================================================"
echo "JDocQA Evaluation Job Submission (generate-based)"
echo "Repo Root:    ${REPO_ROOT}"
echo "LLM Path:     ${LLM_PATH}"
echo "Output Dir:   ${OUTPUT_DIR}"
echo "Tasks:        ${TASKS}"
echo "Max Samples:  ${MAX_SAMPLES:-<none>}"
echo "N-shots:      ${N_SHOTS}"
echo "Use CoT:      ${USE_COT}"
echo "Chat Tpl:     ${USE_CHAT_TEMPLATE}"
echo "============================================================"

qsub \
  -v "${ENV_VARS}" \
  -o /dev/null \
  -e /dev/null \
  JDocQA/script/run_test.sh

echo "Job submitted. Check JDocQA/logs/*.out/*.err"
