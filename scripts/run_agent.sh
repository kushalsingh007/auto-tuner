#!/bin/bash
# Activates the project venv and runs the agent. Arguments are passed through.
#
# Example:
#   scripts/run_agent.sh --space configs/search_space.json \
#     --node-ip 192.0.2.1 --trace-path /var/lib/storage/data/logs/rocksdb_traces

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ ! -d "${ROOT}/.venv" ]]; then
  echo "No venv at ${ROOT}/.venv; create it with: python3 -m venv .venv" >&2
  exit 1
fi

# shellcheck disable=SC1091
source "${ROOT}/.venv/bin/activate"
cd "${ROOT}"
exec python -m optimizer_agent.cli "$@"
