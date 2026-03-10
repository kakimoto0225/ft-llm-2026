#!/bin/bash
#PBS -P gch51701
#PBS -q rt_G.small
#PBS -N jp_harness_eval
#PBS -l select=1:ncpus=8:ngpus=1:mem=64gb
#PBS -l walltime=6:00:00
#PBS -j oe
#PBS -o {REPO_ROOT}/eval/JP_Harness/script/logs/
#PBS -e {REPO_ROOT}/eval/JP_Harness/script/logs/

# =============================================================================
# JP_Harness Evaluation PBS Job Script
# =============================================================================
# This script evaluates a model on JP_Harness tasks.
#
# Environment variables (set via qsub -v or wrapper script):
#   LLM_PATH: Path to the model to evaluate (required)
#   TASK: Task name (chabsa, cma_basics, cpa_audit, fp2, security_sales_1) (required)
#   OUTPUT_DIR: Output directory (default: outputs/JP_harness/<task>)
#   MAX_SAMPLES: Maximum number of samples to evaluate (for testing)
# =============================================================================

set -e

# Resolve repo root
if [ -n "${PBS_O_WORKDIR:-}" ] && [ -d "${PBS_O_WORKDIR}" ]; then
    REPO_ROOT="${PBS_O_WORKDIR}"
else
    SCRIPT_DIR_ABS="$(cd "$(dirname "$0")" && pwd)"
    REPO_ROOT="$(cd "${SCRIPT_DIR_ABS}/../.." && pwd)"
fi

cd "${REPO_ROOT}"

FT_DIR="${REPO_ROOT}/eval/JP_Harness"
SCRIPT_DIR="${FT_DIR}/script"

# Setup logging
TIMESTAMP=$(date +%Y%m%d%H%M%S)
JOBID=${PBS_JOBID%%.*}
mkdir -p "${FT_DIR}/script/logs"
LOGFILE="${FT_DIR}/script/logs/jp_harness_eval-${JOBID}.out"
ERRFILE="${FT_DIR}/script/logs/jp_harness_eval-${JOBID}.err"
exec > "$LOGFILE" 2> "$ERRFILE"

echo "============================================================"
echo "Job ID: ${PBS_JOBID}"
echo "Job Name: ${PBS_JOBNAME}"
echo "Timestamp: ${TIMESTAMP}"
echo "Working Directory: ${PBS_O_WORKDIR}"
echo "REPO_ROOT: ${REPO_ROOT}"
echo "FT_DIR: ${FT_DIR}"
echo "============================================================"

# Source common setup
source "${SCRIPT_DIR}/common/setup.sh"

# Default values
TASK="${TASK:-}"
LLM_PATH="${LLM_PATH:-}"
OUTPUT_DIR="${OUTPUT_DIR:-{REPO_ROOT}/eval/outputs/JP_harness/${TASK}}"
MAX_SAMPLES="${MAX_SAMPLES:-}"

# Validate required variables
if [ -z "$LLM_PATH" ]; then
    echo "ERROR: LLM_PATH is required" >&2
    exit 1
fi

if [ -z "$TASK" ]; then
    echo "ERROR: TASK is required" >&2
    exit 1
fi

# Validate task name
VALID_TASKS="chabsa cma_basics cpa_audit fp2 security_sales_1"
if ! echo "$VALID_TASKS" | grep -qw "$TASK"; then
    echo "ERROR: Invalid task: $TASK. Must be one of: $VALID_TASKS" >&2
    exit 1
fi

# Create output directory
mkdir -p "$OUTPUT_DIR"

# Build arguments
ARGS=(
    --model_path "$LLM_PATH"
    --task "$TASK"
    --output_dir "$OUTPUT_DIR"
)

if [ -n "$MAX_SAMPLES" ]; then
    ARGS+=(--max_samples "$MAX_SAMPLES")
fi

# Print configuration
echo "============================================================"
echo "JP_Harness Evaluation"
echo "============================================================"
echo "Task: $TASK"
echo "Model Path: $LLM_PATH"
echo "Output Dir: $OUTPUT_DIR"
if [ -n "$MAX_SAMPLES" ]; then
    echo "Max Samples: $MAX_SAMPLES"
fi
echo "============================================================"

# Run evaluation
cd "${REPO_ROOT}/eval/JP_Harness"
python eval_harness.py "${ARGS[@]}"

echo "============================================================"
echo "Evaluation completed!"
echo "Results saved to: $OUTPUT_DIR"
echo "============================================================"
