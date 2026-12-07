#!/usr/bin/env bash
set -euo pipefail

C2_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if ! command -v uv >/dev/null 2>&1; then
    echo "uv is required: https://docs.astral.sh/uv/getting-started/installation/" >&2
    exit 1
fi

cd "$C2_ROOT"
uv sync --extra flash-attn

echo "C² is ready."
echo "Run an inference example with:"
echo "  uv run python playground/qwen2_5_vl.py --help"
