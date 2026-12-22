#!/bin/zsh
# Direct launch starts only the loopback model server. No implicit pulls.
set -e
cd "$(dirname "$0")/.."
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
export OLLAMA_MODELS="$PWD/.models/ollama"
export OLLAMA_HOST=127.0.0.1:11563 OLLAMA_NO_CLOUD=1 OLLAMA_NUM_PARALLEL=1 OLLAMA_CONTEXT_LENGTH=12288
exec ollama serve
