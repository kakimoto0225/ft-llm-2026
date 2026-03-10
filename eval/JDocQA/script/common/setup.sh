#!/bin/bash
# Common environment setup for JDocQA PBS jobs (copied from EDINET_Bench, output path differs).

set -euo pipefail

source /etc/profile.d/modules.sh || true

module load cuda/12.1 >/dev/null 2>&1 || true
module load python/3.9 >/dev/null 2>&1 || true

ENV_DIR="${ENV_DIR:-{EXTERNAL_BASE_PATH}/env}"

if [ -f "${ENV_DIR}/scripts/environment.sh" ]; then
  source "${ENV_DIR}/scripts/environment.sh"
fi

if [ -f "${ENV_DIR}/venv/bin/activate" ]; then
  source "${ENV_DIR}/venv/bin/activate"
fi

# Allow importing JapaneseVLM (A方式: 既存学習側コードをそのまま利用)
# - `models.*`, `data.*`, `utils.*` が解決できるように phase1 をPYTHONPATHへ追加
# - PDFレンダラ等の流用が必要な場合に備え、edinet2dataset/src も追加（未使用なら無害）
#
# Directory layout in this workspace:
#   /groups/.../Team042/
#     ft-llm-2026/phase1/...
#     ft-llm-2026/edinet2dataset/src/...
#     ft-llm-2026-eval-kakimoto/...
EVAL_REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"          # .../ft-llm-2026-eval-kakimoto
TEAM_ROOT="$(cd "${EVAL_REPO_ROOT}/.." && pwd)"                                  # .../Team042
FT_LLM_2026_ROOT="${TEAM_ROOT}/ft-llm-2026"
EDINET2DATASET_SRC_DIR="${TEAM_ROOT}/ft-llm-2026/edinet2dataset/src"

export PYTHONPATH="${FT_LLM_2026_ROOT}:${EDINET2DATASET_SRC_DIR}:${PYTHONPATH:-}"
