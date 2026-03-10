#!/bin/bash
#===============================================================================
# run_test.sh - GSM8K Evaluation on 1 Node with 8 GPUs (ABCI)
#===============================================================================
#PBS -P gch51701
#PBS -q rt_HG
#PBS -N gsm8k_eval
#PBS -v RTYPE=rt_HG
#PBS -l select=1:ncpus=16:mem=40gb:ngpus=1
#PBS -l walltime=24:00:00
#PBS -o /dev/null
#PBS -e /dev/null

# =============================================================================
# script/run_test.sh
# =============================================================================

set -eu -o pipefail

# Resolve repo root safely under PBS.
# Under PBS, $0 points to /var/spool/pbs/... and is not writable.
if [ -n "${PBS_O_WORKDIR:-}" ] && [ -d "${PBS_O_WORKDIR}" ]; then
    REPO_ROOT="${PBS_O_WORKDIR}"
else
    # Fallback for local execution
    SCRIPT_DIR_ABS="$(cd "$(dirname "$0")" && pwd)"
    REPO_ROOT="$(cd "${SCRIPT_DIR_ABS}/../.." && pwd)"
fi

cd "${REPO_ROOT}"

FT_DIR="${REPO_ROOT}/gsm8k"
SCRIPT_DIR="${FT_DIR}/script"

# Setup logging (always under gsm8k/logs)
TIMESTAMP=$(date +%Y%m%d%H%M%S)
JOBID=${PBS_JOBID%%.*}
mkdir -p "${FT_DIR}/logs"
LOGFILE="${FT_DIR}/logs/gsm8k_eval-${JOBID}.out"
ERRFILE="${FT_DIR}/logs/gsm8k_eval-${JOBID}.err"
exec > "$LOGFILE" 2> "$ERRFILE"

echo "============================================================"
echo "Job ID: ${PBS_JOBID}"
echo "Job Name: ${PBS_JOBNAME}"
echo "Timestamp: ${TIMESTAMP}"
echo "Working Directory: ${PBS_O_WORKDIR}"
echo "============================================================"

echo "REPO_ROOT=${REPO_ROOT}"
echo "FT_DIR=${FT_DIR}"

# =============================================================================
# Environment Setup
# =============================================================================

# Common environment setup (modules, venv, etc.)
SETUP_SH="${SCRIPT_DIR}/common/setup.sh"
if [ -f "${SETUP_SH}" ]; then
    source "${SETUP_SH}"
else
    echo "WARNING: setup.sh not found at ${SETUP_SH}"
    # Fallback
    ENV_DIR="${ENV_DIR:-{EXTERNAL_BASE_PATH}/env}"
    if [ -f "${ENV_DIR}/scripts/environment.sh" ]; then
        source "${ENV_DIR}/scripts/environment.sh"
    fi
    if [ -f "${ENV_DIR}/venv/bin/activate" ]; then
        source "${ENV_DIR}/venv/bin/activate"
    fi
fi

export PYTORCH_ALLOC_CONF="max_split_size_mb:512"

# =============================================================================
# Configuration
# =============================================================================

# Model and data paths (Same as edinet_test)
LLM_PATH="${LLM_PATH:-${MODEL_PATH:-{MODEL_PATH}/llm-jp-4-8b-local/v4-8b-decay2m-ipt_v3.1-instruct4}}"
OUTPUT_DIR="${OUTPUT_DIR:-{REPO_ROOT}/eval/outputs/gsm8k}"
CACHE_DIR="${CACHE_DIR:-{EXTERNAL_BASE_PATH}/cache/huggingface}"

# GSM8K Specific Evaluation Params
N_SHOTS="${N_SHOTS:-8}"
USE_COT="${USE_COT:-true}"
USE_CHAT_TEMPLATE="${USE_CHAT_TEMPLATE:-true}"
MAX_SAMPLES="${MAX_SAMPLES:-}"

echo "============================================================"
echo "Evaluation Configuration:"
echo "  LLM Path: ${LLM_PATH}"
echo "  Output Dir: ${OUTPUT_DIR}"
echo "  N-Shots: ${N_SHOTS}"
echo "  Use CoT: ${USE_COT}"
echo "  Max Samples: ${MAX_SAMPLES:-<all>}"
echo "============================================================"

mkdir -p "${OUTPUT_DIR}"
mkdir -p "${CACHE_DIR}"

export HF_HOME="${CACHE_DIR}"
export HF_DATASETS_CACHE="${CACHE_DIR}/datasets"
mkdir -p "${HF_DATASETS_CACHE}"

# =============================================================================
# Run Evaluation
# =============================================================================

cd "${REPO_ROOT}"

echo ""
echo "Starting GSM8K evaluation at $(date)"
echo ""

# Build flags
ARGS="--model_path ${LLM_PATH} \
      --output_dir ${OUTPUT_DIR} \
      --cache_dir ${CACHE_DIR} \
      --n_shots ${N_SHOTS}"

if [ -n "${MAX_SAMPLES}" ]; then
    ARGS="${ARGS} --max_samples ${MAX_SAMPLES}"
fi

if [ "${USE_COT}" = "true" ]; then
    ARGS="${ARGS} --use_cot"
fi

if [ "${USE_CHAT_TEMPLATE}" = "true" ]; then
    ARGS="${ARGS} --use_chat_template"
fi

echo "Running command: python gsm8k/eval_gsm8k.py ${ARGS}"

python gsm8k/eval_gsm8k.py ${ARGS}

echo ""
echo "Evaluation completed at $(date)"
echo "============================================================"
