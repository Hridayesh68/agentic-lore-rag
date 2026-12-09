#!/usr/bin/env bash
set -euo pipefail

# Single entry-point script for Agentic Lore-RAG (Phases 1-5).
# Usage:
#   ./run.sh                                          # Interactive chapter pipeline
#   ./run.sh --test                                   # Run all unit tests
#   ./run.sh --serve --name MyStory                   # Start FastAPI server for SillyTavern
#   ./run.sh <input> --export-dataset train.jsonl     # Export QLoRA fine-tuning JSONL
#   ./run.sh <input> [options...]                     # Run ingestion + RAG + LangGraph pipeline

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
