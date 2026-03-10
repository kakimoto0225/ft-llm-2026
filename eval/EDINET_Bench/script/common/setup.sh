#!/bin/bash
# Common environment setup for EDINET_Bench PBS jobs (gsm8k-style).

set -euo pipefail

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
