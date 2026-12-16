#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
LOG_DIR="${REPO_ROOT}/outputlogs"
mkdir -p "${LOG_DIR}"

TS="$(date +%Y%m%d_%H%M%S)"
LOG_FILE="${LOG_DIR}/export_eval_tables_${TS}.log"

conda run -n quest_5090 python "${REPO_ROOT}/scripts/quest/eval/export_eval_tables.py" "$@" 2>&1 | tee "${LOG_FILE}"
echo "log: ${LOG_FILE}"
