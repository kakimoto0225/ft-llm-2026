#!/bin/bash
# =============================================================================
# setup.sh - Common environment setup for ConvFinQA fine-tuning on ABCI
# =============================================================================

# Determine script directory
SETUP_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# =============================================================================
# Load CUDA modules (MUST be done before activating venv)
# =============================================================================
if [ -f "${SETUP_SCRIPT_DIR}/environment.sh" ]; then
    echo "Loading CUDA environment from ${SETUP_SCRIPT_DIR}/environment.sh"
    source "${SETUP_SCRIPT_DIR}/environment.sh"
else
    echo "WARNING: environment.sh not found at ${SETUP_SCRIPT_DIR}/environment.sh"
fi

# Environment directory - using shared environment
ENV_DIR="${ENV_DIR:-{EXTERNAL_BASE_PATH}/env}"

# Load additional environment from ENV_DIR if available
if [ -f "${ENV_DIR}/scripts/environment.sh" ]; then
    echo "Loading additional environment from ${ENV_DIR}/scripts/environment.sh"
    source "${ENV_DIR}/scripts/environment.sh"
fi

# Activate Python virtual environment
if [ -f "${ENV_DIR}/venv/bin/activate" ]; then
    echo "Activating venv from ${ENV_DIR}/venv/bin/activate"
    source "${ENV_DIR}/venv/bin/activate"

    # Add pip-installed NVIDIA libraries to LD_LIBRARY_PATH
    NVIDIA_LIB_PATH="${ENV_DIR}/venv/lib/python3.10/site-packages/nvidia"
    if [ -d "${NVIDIA_LIB_PATH}" ]; then
        for lib_dir in "${NVIDIA_LIB_PATH}"/*/lib; do
            if [ -d "${lib_dir}" ]; then
                export LD_LIBRARY_PATH="${lib_dir}:${LD_LIBRARY_PATH:-}"
            fi
        done
        echo "Added NVIDIA pip libraries to LD_LIBRARY_PATH"
    fi
fi

# Set TMPDIR
export TMPDIR="${TMPDIR:-${HOME}/tmp}"
mkdir -p "${TMPDIR}"

# Determine master address:port (for multi-node if needed)
if [ -f "$PBS_NODEFILE" ]; then
    export MASTER_ADDR=$(head -n 1 "$PBS_NODEFILE")
    export MASTER_PORT=$((10000 + RANDOM % 1000))
    echo "MASTER_ADDR=${MASTER_ADDR}; MASTER_PORT=${MASTER_PORT}"

    # Determine number of nodes and GPUs
    NUM_NODES=$(wc -l < "$PBS_NODEFILE")
    NUM_GPUS_PER_NODE=8
    NUM_GPUS=$((NUM_NODES * NUM_GPUS_PER_NODE))
    export NUM_NODES NUM_GPUS_PER_NODE NUM_GPUS
    echo "NUM_NODES=${NUM_NODES}"
    echo "NUM_GPUS_PER_NODE=${NUM_GPUS_PER_NODE}"
    echo "NUM_GPUS=${NUM_GPUS}"

    cat "$PBS_NODEFILE"
else
    # Default for single node
    export NUM_NODES=1
    export NUM_GPUS_PER_NODE=8
    export NUM_GPUS=8
fi

# Debug/logging flags
export LOGLEVEL=INFO
export NCCL_DEBUG=WARN
export PYTHONFAULTHANDLER=1
export CUDA_DEVICE_MAX_CONNECTIONS=1
export CUDA_LAUNCH_BLOCKING=0

# Memory optimization
export PYTORCH_ALLOC_CONF="max_split_size_mb:512"

echo "Environment setup complete"
