#!/bin/bash
#===============================================================================
# run_test.sh - JDocQA (generate-based) Evaluation on ABCI (PBS)
#
# Folder layout mirrors EDINET_Bench/script/run_test.sh.
# Default OUTPUT_DIR differs: outputs/JDocQA
#===============================================================================
#PBS -P gch51701
#PBS -q rt_HG
#PBS -N jdocqa_eval
#PBS -l select=1:ncpus=16:mem=40gb:ngpus=1
#PBS -l walltime=12:00:00
#PBS -o /dev/null
#PBS -e /dev/null

set -eu -o pipefail

# Resolve repo root
if [[ -n "${PBS_O_WORKDIR:-}" ]]; then
  REPO_ROOT="${PBS_O_WORKDIR}"
else
  SCRIPT_PATH="$(readlink -f "$0")"
  SCRIPT_DIR_ABS="$(cd "$(dirname "${SCRIPT_PATH}")" && pwd)"  # .../JDocQA/script
  REPO_ROOT="$(cd "${SCRIPT_DIR_ABS}/../.." && pwd)"
fi

FT_DIR="${REPO_ROOT}/JDocQA"

cd "${REPO_ROOT}"

TIMESTAMP=$(date +%Y%m%d%H%M%S)
PBS_JOBID_SAFE="${PBS_JOBID:-local.${TIMESTAMP}}"
PBS_JOBNAME_SAFE="${PBS_JOBNAME:-local_run}"
# Make a filesystem-safe job id for log file names.
# - PBS_JOBID often contains '.' (e.g., 1544843.abci)
# - Local runs use 'local.<timestamp>'
JOBID_SAFE_FOR_FILE="${PBS_JOBID_SAFE//./-}"

mkdir -p "${FT_DIR}/logs"
LOGFILE="${FT_DIR}/logs/jdocqa_eval-${JOBID_SAFE_FOR_FILE}.out"
ERRFILE="${FT_DIR}/logs/jdocqa_eval-${JOBID_SAFE_FOR_FILE}.err"
exec > "$LOGFILE" 2> "$ERRFILE"

echo "============================================================"
echo "Job ID: ${PBS_JOBID_SAFE}"
echo "Job Name: ${PBS_JOBNAME_SAFE}"
echo "Timestamp: ${TIMESTAMP}"
echo "Working Directory: ${PBS_O_WORKDIR:-<none>}"
echo "REPO_ROOT: ${REPO_ROOT}"
echo "FT_DIR: ${FT_DIR}"
echo "============================================================"

# Environment setup
SETUP_SH="${FT_DIR}/script/common/setup.sh"
if [ -f "${SETUP_SH}" ]; then
  source "${SETUP_SH}"
fi

echo "============================================================"
echo "Python diagnostics"
echo "which python: $(command -v python || echo '<not found>')"
python -V || true
python - <<'PY' || true
import importlib

def check(name: str):
    try:
        importlib.import_module(name)
        print(f"import {name}: OK")
    except Exception as e:
        print(f"import {name}: FAIL ({type(e).__name__}: {e})")

check("torch")
check("transformers")
check("PIL")
check("fitz")
check("pdf2image")
PY
echo "============================================================"

# Configuration (from qsub -v)
LLM_PATH="${LLM_PATH:-${MODEL_PATH:-{MODEL_PATH}/llm-jp-4-8b-local/v4-8b-decay2m-ipt_v3.1-instruct4}}"
LLM_BASE="${LLM_BASE:-${LLM_PATH}}"
OUTPUT_DIR="${OUTPUT_DIR:-${OUTPUT_ROOT:-{REPO_ROOT}/eval/outputs/JDocQA}}"
TASKS="${TASKS:-jdocqa}"
SPLIT="${SPLIT:-test}"
MAX_SAMPLES="${MAX_SAMPLES:-}"
N_SHOTS="${N_SHOTS:-0}"
USE_COT="${USE_COT:-false}"
USE_CHAT_TEMPLATE="${USE_CHAT_TEMPLATE:-false}"

echo "Evaluation Configuration:"
echo "  LLM_PATH: ${LLM_PATH}"
echo "  OUTPUT_DIR: ${OUTPUT_DIR}"
echo "  TASKS: ${TASKS}"
echo "  SPLIT: ${SPLIT}"
echo "  MAX_SAMPLES: ${MAX_SAMPLES:-<none>}"
echo "  N_SHOTS: ${N_SHOTS}"
echo "  USE_COT: ${USE_COT}"
echo "  USE_CHAT_TEMPLATE: ${USE_CHAT_TEMPLATE}"

cd "${REPO_ROOT}"

IFS=',' read -r -a TASK_ARR <<< "${TASKS}"

for TASK in "${TASK_ARR[@]}"; do
  TASK_OUT="${OUTPUT_DIR}/${TASK}"
  mkdir -p "${TASK_OUT}"

  ARGS="--model_path ${LLM_PATH} --task ${TASK} --split ${SPLIT} --output_dir ${TASK_OUT} --n_shots ${N_SHOTS}"
  ARGS="--model_path ${LLM_PATH} --llm_name_or_path ${LLM_BASE} --task ${TASK} --split ${SPLIT} --output_dir ${TASK_OUT} --n_shots ${N_SHOTS}"
  if [[ -n "${MAX_SAMPLES}" ]]; then
    ARGS="${ARGS} --max_samples ${MAX_SAMPLES}"
  fi

  if [[ "${USE_COT}" = "true" ]]; then
    ARGS="${ARGS} --use_cot"
  fi

  if [[ "${USE_CHAT_TEMPLATE}" = "true" ]]; then
    ARGS="${ARGS} --use_chat_template"
  fi

  echo "------------------------------------------------------------"
  echo "Running task: ${TASK}"
  echo "Command: python JDocQA/eval_jdocqa.py ${ARGS}"
  echo "------------------------------------------------------------"

  python JDocQA/eval_jdocqa.py ${ARGS}
done

echo "============================================================"
echo "JDocQA evaluation completed at $(date)"
echo "Outputs under: ${OUTPUT_DIR}/<task>/"
echo "Logs: ${FT_DIR}/logs/jdocqa_eval-${JOBID_SAFE_FOR_FILE}.out/.err"
echo "============================================================"
