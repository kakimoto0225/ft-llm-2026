#!/bin/bash
# =============================================================================
# run_eval_edinet.sh
#
# Submit EDINET-Bench evaluation (PBS) from the repo root.
# Uses official SakanaAI/EDINET-Bench prompts and HuggingFace datasets.
#
# Usage (recommended):
#   cd {REPO_ROOT}/eval
#   bash EDINET_Bench/run_eval_edinet.sh --llm-path /path/to/model
#
# Options:
#   --llm-path PATH         (required) Hugging Face model directory
#   --output-dir PATH       (optional) default: outputs/edinet_test
#   --tasks CSV             (optional) default: fraud_detection,earnings_forecast,industry_prediction
#   --max-samples N         (optional) default: (no limit)
#   --n-shots N             (optional) default: 0
#   --sheets CSV            (optional) default: summary,bs,pl,cf
#   --use-chat-template {true|false} (optional) default: false
#   --use-local-data {true|false}    (optional) default: false
#
# Notes:
# - Dataset is loaded from HuggingFace (SakanaAI/EDINET-Bench) by default.
# - Use --use-local-data true to load from EDINET_Bench/dataset/*.json.
# - Splits: fraud_detection/earnings_forecast → test, industry_prediction → train.
# =============================================================================

set -eu -o pipefail

usage() {
  cat <<'EOF'
Usage:
  bash EDINET_Bench/run_eval_edinet.sh --llm-path PATH [options]

Options:
  --llm-path PATH        Hugging Face model directory (required)
  --output-dir PATH      Output directory root (default: outputs/edinet_test)
  --tasks CSV            Comma-separated tasks (default: fraud_detection,earnings_forecast,industry_prediction)
  --max-samples N        Limit samples per task (default: no limit)
  --n-shots N            Few-shot examples (default: 0)
  --sheets CSV           Comma-separated sheets (default: summary,bs,pl,cf)
  --use-chat-template true|false  Use chat template (default: false)
  --use-local-data true|false     Use local JSON instead of HuggingFace (default: false)
  -h, --help             Show help

Examples:
  bash EDINET_Bench/run_eval_edinet.sh \
    --llm-path {MODEL_PATH}/llm-jp-4-8b-local/v4-8b-decay2m-ipt_v3.1-instruct4

  bash EDINET_Bench/run_eval_edinet.sh \
    --llm-path /path/to/model --tasks fraud_detection --max-samples 50
EOF
}

LLM_PATH=""
OUTPUT_DIR="outputs/edinet_test"
TASKS="fraud_detection,earnings_forecast,industry_prediction"
MAX_SAMPLES=""
N_SHOTS="0"
SHEETS="summary,bs,pl,cf"
USE_CHAT_TEMPLATE="false"
USE_LOCAL_DATA="false"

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
    --sheets)
      SHEETS="$2"; shift 2 ;;
    --use-chat-template)
      USE_CHAT_TEMPLATE="$2"; shift 2 ;;
    --use-local-data)
      USE_LOCAL_DATA="$2"; shift 2 ;;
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

if [[ "$USE_CHAT_TEMPLATE" != "true" && "$USE_CHAT_TEMPLATE" != "false" ]]; then
  echo "ERROR: --use-chat-template must be true or false" >&2
  exit 1
fi

if [[ "$USE_LOCAL_DATA" != "true" && "$USE_LOCAL_DATA" != "false" ]]; then
  echo "ERROR: --use-local-data must be true or false" >&2
  exit 1
fi

# Resolve repo root (this file lives at EDINET_Bench/run_eval_edinet.sh)
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

cd "${REPO_ROOT}"

# NOTE: qsub -v uses commas to separate variables, so values containing commas
# must be escaped, otherwise PBS treats them as additional (invalid) variables.
TASKS_ESCAPED="${TASKS//,/\\,}"
SHEETS_ESCAPED="${SHEETS//,/\\,}"

ENV_VARS="LLM_PATH=${LLM_PATH},OUTPUT_DIR=${OUTPUT_DIR},TASKS=${TASKS_ESCAPED},N_SHOTS=${N_SHOTS},SHEETS=${SHEETS_ESCAPED},USE_CHAT_TEMPLATE=${USE_CHAT_TEMPLATE},USE_LOCAL_DATA=${USE_LOCAL_DATA}"
if [[ -n "${MAX_SAMPLES}" ]]; then
  ENV_VARS="${ENV_VARS},MAX_SAMPLES=${MAX_SAMPLES}"
fi

echo "============================================================"
echo "EDINET-Bench Evaluation Job Submission (official SakanaAI format)"
echo "Repo Root:    ${REPO_ROOT}"
echo "LLM Path:     ${LLM_PATH}"
echo "Output Dir:   ${OUTPUT_DIR}"
echo "Tasks:        ${TASKS}"
echo "Sheets:       ${SHEETS}"
echo "Max Samples:  ${MAX_SAMPLES:-<none>}"
echo "N-shots:      ${N_SHOTS}"
echo "Chat Tpl:     ${USE_CHAT_TEMPLATE}"
echo "Local Data:   ${USE_LOCAL_DATA}"
echo "============================================================"

qsub \
  -P gch51701 \
  -v "${ENV_VARS}" \
  -o /dev/null \
  -e /dev/null \
  EDINET_Bench/script/run_test.sh

echo "Job submitted. Check EDINET_Bench/logs/*.out/*.err"
