#!/usr/bin/env bash
# Direct launch starts only the loopback model server. No implicit pulls.
set -euo pipefail
cd "$(dirname "$0")/.."
export OLLAMA_MODELS="$PWD/.models/ollama"
export OLLAMA_HOST=127.0.0.1:11563 OLLAMA_NO_CLOUD=1 OLLAMA_NUM_PARALLEL=1 OLLAMA_CONTEXT_LENGTH=12288
exec ollama serve
