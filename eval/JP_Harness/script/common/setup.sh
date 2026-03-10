#!/bin/bash
# Common setup script for JP_Harness PBS jobs

set -e

# Load modules
source /etc/profile.d/modules.sh
module load cuda/12.2/12.2.2 || module load cuda/12.1
module load python/3.10/3.10.13 || echo "Using system python3"

# Activate virtual environment
if [ -n "${EXTERNAL_BASE_PATH}" ]; then
    if [ -f "${EXTERNAL_BASE_PATH}/env_jp_harness/bin/activate" ]; then
        source "${EXTERNAL_BASE_PATH}/env_jp_harness/bin/activate"
    elif [ -f "{REPO_ROOT}/phase2/env/venv/bin/activate" ]; then
        source "{REPO_ROOT}/phase2/env/venv/bin/activate"
    fi
elif [ -f "{REPO_ROOT}/phase2/env/venv/bin/activate" ]; then
    source "{REPO_ROOT}/phase2/env/venv/bin/activate"
fi

# Set working directory
cd "${PBS_O_WORKDIR:-{REPO_ROOT}/eval}"

# Set Python path
export PYTHONPATH="{REPO_ROOT}/eval/JP_Harness:${PYTHONPATH}"
