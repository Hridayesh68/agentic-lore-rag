#!/usr/bin/env bash
set -euo pipefail

# Single entry-point script for Agentic Lore-RAG (Phases 1-3).
# Usage:
#   ./run.sh                          # Interactive mode
#   ./run.sh --test                   # Run unit test suite
#   ./run.sh <input> [options...]     # Pass arguments directly to lorerag CLI
#
# Examples:
#   ./run.sh "Summoned_With_a_Class_That_Hates_Me/Summoned_With_a_Class_That_Hates_Me-2026-12-05 (1).json" --mode ai-batch
#   ./run.sh "Martial Peak : Reborn As Yang Kai" --mode fast --chapters 5
#   ./run.sh /path/to/sillytavern_chat.jsonl --lorebook /path/to/world_info.json --mode ai-batch

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="${ROOT_DIR}${PYTHONPATH:+:$PYTHONPATH}"

if [[ -x "$ROOT_DIR/.venv/bin/python" ]]; then
    PY="$ROOT_DIR/.venv/bin/python"
else
    PY="python3"
fi

if [[ "${1:-}" == "--test" ]]; then
    shift
    exec "$PY" -m unittest discover -s "$ROOT_DIR/tests" -v "$@"
fi

exec "$PY" -m lorerag "$@"
