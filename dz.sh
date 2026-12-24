#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

if [[ $# -eq 0 ]]; then
  exec uv run dz chat
fi

case "$1" in
  stop|down|kill)
    shift
    exec uv run dz down --force-ollama "$@"
    ;;
  *)
    exec uv run dz "$@"
    ;;
esac
