#!/bin/bash
# =============================================================================
# environment.sh - CUDA and module environment for ConvFinQA fine-tuning on ABCI
# =============================================================================

# CUDA version configuration (matching ABCI requirements)
export FT_CUDA_VERSION_MAJOR=12
export FT_CUDA_VERSION_MINOR=1
export FT_CUDA_VERSION_PATCH=1

export FT_CUDA_VERSION=${FT_CUDA_VERSION_MAJOR}.${FT_CUDA_VERSION_MINOR}
export FT_CUDA_VERSION_SHORT=${FT_CUDA_VERSION_MAJOR}${FT_CUDA_VERSION_MINOR}
export FT_CUDNN_VERSION=9.5
export FT_CUDNN_VERSION_WITH_PATCH=9.5.1
export FT_HPCX_VERSION=2.20
export FT_NCCL_VERSION=2.23
export FT_NCCL_VERSION_WITH_PATCH=2.23.4-1

# Load ABCI module system
if [ -f /etc/profile.d/modules.sh ]; then
    source /etc/profile.d/modules.sh
fi

# Load required modules for CUDA/cuDNN/NCCL
echo "Loading CUDA modules..."
module load cuda/${FT_CUDA_VERSION}/${FT_CUDA_VERSION}.${FT_CUDA_VERSION_PATCH} 2>/dev/null || \
    echo "WARNING: Failed to load cuda/${FT_CUDA_VERSION}/${FT_CUDA_VERSION}.${FT_CUDA_VERSION_PATCH}"
module load cudnn/${FT_CUDNN_VERSION}/${FT_CUDNN_VERSION_WITH_PATCH} 2>/dev/null || \
    echo "WARNING: Failed to load cudnn/${FT_CUDNN_VERSION}/${FT_CUDNN_VERSION_WITH_PATCH}"
module load hpcx/${FT_HPCX_VERSION} 2>/dev/null || \
    echo "WARNING: Failed to load hpcx/${FT_HPCX_VERSION}"
module load nccl/${FT_NCCL_VERSION}/${FT_NCCL_VERSION_WITH_PATCH} 2>/dev/null || \
    echo "WARNING: Failed to load nccl/${FT_NCCL_VERSION}/${FT_NCCL_VERSION_WITH_PATCH}"

# Ensure system libraries are in LD_LIBRARY_PATH
export LD_LIBRARY_PATH=/usr/lib64:${LD_LIBRARY_PATH:-}

# Print loaded modules
echo "Loaded modules:"
module list 2>&1 || true

echo "CUDA environment setup complete"
