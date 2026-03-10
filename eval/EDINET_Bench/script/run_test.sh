#!/bin/bash
#===============================================================================
# run_test.sh - EDINET-Bench (official SakanaAI format) Evaluation on ABCI (PBS)
#===============================================================================
#PBS -P gch51701
#PBS -q rt_HG
#PBS -N edinet_eval
#PBS -l select=1:ncpus=16:mem=40gb:ngpus=1
#PBS -l walltime=12:00:00
#PBS -o /dev/null
#PBS -e /dev/null

set -eu -o pipefail

# -----------------------------------------------------------------------------
# Resolve repo paths
# -----------------------------------------------------------------------------

if [[ -n "${PBS_O_WORKDIR:-}" ]]; then
  REPO_ROOT="${PBS_O_WORKDIR}"
else
  SCRIPT_PATH="$(readlink -f "$0")"
  SCRIPT_DIR_ABS="$(cd "$(dirname "${SCRIPT_PATH}")" && pwd)"  # .../EDINET_Bench/script
  REPO_ROOT="$(cd "${SCRIPT_DIR_ABS}/../.." && pwd)"
fi

FT_DIR="${REPO_ROOT}/EDINET_Bench"

cd "${REPO_ROOT}"

# Setup logging (always under EDINET_Bench/logs)
TIMESTAMP=$(date +%Y%m%d%H%M%S)
JOBID=${PBS_JOBID%%.*}

mkdir -p "${FT_DIR}/logs"
LOGFILE="${FT_DIR}/logs/edinet_eval-${JOBID}.out"
ERRFILE="${FT_DIR}/logs/edinet_eval-${JOBID}.err"
exec > "$LOGFILE" 2> "$ERRFILE"

echo "============================================================"
echo "Job ID: ${PBS_JOBID}"
echo "Job Name: ${PBS_JOBNAME}"
echo "Timestamp: ${TIMESTAMP}"
echo "Working Directory: ${PBS_O_WORKDIR:-<none>}"
echo "REPO_ROOT: ${REPO_ROOT}"
echo "FT_DIR: ${FT_DIR}"
echo "============================================================"

# =============================================================================
# Environment Setup
# =============================================================================

SETUP_SH="${FT_DIR}/script/common/setup.sh"
if [ -f "${SETUP_SH}" ]; then
  source "${SETUP_SH}"
else
  source /etc/profile.d/modules.sh || true

  module load cuda/12.1 || true
  module load python/3.9 || true

  ENV_DIR="${ENV_DIR:-{EXTERNAL_BASE_PATH}/env}"
  if [ -f "${ENV_DIR}/scripts/environment.sh" ]; then
    source "${ENV_DIR}/scripts/environment.sh"
  fi
  if [ -f "${ENV_DIR}/venv/bin/activate" ]; then
    source "${ENV_DIR}/venv/bin/activate"
  fi
fi

# =============================================================================
# Configuration (from qsub -v)
# =============================================================================

LLM_PATH="${LLM_PATH:-${MODEL_PATH:-{MODEL_PATH}/llm-jp-4-8b-local/v4-8b-decay2m-ipt_v3.1-instruct4}}"
OUTPUT_DIR="${OUTPUT_DIR:-${OUTPUT_ROOT:-outputs/edinet_test}}"
TASKS="${TASKS:-fraud_detection,earnings_forecast,industry_prediction}"
MAX_SAMPLES="${MAX_SAMPLES:-}"
N_SHOTS="${N_SHOTS:-0}"
SHEETS="${SHEETS:-summary,bs,pl,cf}"
USE_CHAT_TEMPLATE="${USE_CHAT_TEMPLATE:-false}"
USE_LOCAL_DATA="${USE_LOCAL_DATA:-false}"

echo "Evaluation Configuration:"
echo "  LLM_PATH: ${LLM_PATH}"
echo "  OUTPUT_DIR: ${OUTPUT_DIR}"
echo "  TASKS: ${TASKS}"
echo "  SHEETS: ${SHEETS}"
echo "  MAX_SAMPLES: ${MAX_SAMPLES:-<none>}"
echo "  N_SHOTS: ${N_SHOTS}"
echo "  USE_CHAT_TEMPLATE: ${USE_CHAT_TEMPLATE}"
echo "  USE_LOCAL_DATA: ${USE_LOCAL_DATA}"

cd "${REPO_ROOT}"

# Convert comma-separated sheets to space-separated for Python argparse nargs
IFS=',' read -r -a SHEETS_ARR <<< "${SHEETS}"
SHEETS_ARGS=""
for s in "${SHEETS_ARR[@]}"; do
  SHEETS_ARGS="${SHEETS_ARGS} ${s}"
done

IFS=',' read -r -a TASK_ARR <<< "${TASKS}"

for TASK in "${TASK_ARR[@]}"; do
  TASK_OUT="${OUTPUT_DIR}/${TASK}"
  mkdir -p "${TASK_OUT}"

  ARGS="--model_path ${LLM_PATH} --task ${TASK} --output_dir ${TASK_OUT} --n_shots ${N_SHOTS} --sheets ${SHEETS_ARGS}"
  if [[ -n "${MAX_SAMPLES}" ]]; then
    ARGS="${ARGS} --max_samples ${MAX_SAMPLES}"
  fi

  if [[ "${USE_CHAT_TEMPLATE}" = "true" ]]; then
    ARGS="${ARGS} --use_chat_template"
  fi

  if [[ "${USE_LOCAL_DATA}" = "true" ]]; then
    ARGS="${ARGS} --use_local_data"
  fi

  echo "------------------------------------------------------------"
  echo "Running task: ${TASK}"
  echo "Command: python EDINET_Bench/eval_edinet.py ${ARGS}"
  echo "------------------------------------------------------------"

  python EDINET_Bench/eval_edinet.py ${ARGS}
done

echo "============================================================"
echo "EDINET-Bench evaluation completed at $(date)"
echo "Outputs under: ${OUTPUT_DIR}/<task>/"
echo "Logs: ${FT_DIR}/logs/edinet_eval-${JOBID}.out/.err"
echo "============================================================"
