#!/usr/bin/env bash
set -euo pipefail

# One command for Linux. Put new source files in inbox/ego or inbox/umi, or
# replace the queue in pyramid/pipeline.py with an explicit input manifest.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [[ -n "${PYRAMID_PYTHON:-}" ]]; then
  PYTHON="$PYRAMID_PYTHON"
elif [[ -x "$ROOT/.venv/bin/python" ]]; then
  PYTHON="$ROOT/.venv/bin/python"
else
  PYTHON=""
  for candidate in python3.12 python3 python; do
    if command -v "$candidate" >/dev/null 2>&1; then
      PYTHON="$(command -v "$candidate")"
      break
    fi
  done
  [[ -n "$PYTHON" ]] || { echo "找不到 Python 3.12，请设置 PYRAMID_PYTHON" >&2; exit 2; }
fi

if ! "$PYTHON" - <<'PY' >/dev/null 2>&1
import av, numpy, pyarrow, scipy
PY
then
  echo "正在安装 Pyramid Linux 依赖" >&2
  PY_MINOR="$($PYTHON -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
  REQUIREMENTS="requirements.lock"
  if [[ "$PY_MINOR" == "3.11" && -f requirements.txt ]]; then
    REQUIREMENTS="requirements.txt"
  fi
  "$PYTHON" -m pip install --no-input -r "$REQUIREMENTS"
fi

OUTPUT="${PYRAMID_OUTPUT:-$ROOT/workspace}"
PORT="${PYRAMID_PORT:-8741}"
ARGS=(serve --output "$OUTPUT" --port "$PORT" --platform --annotate)
if [[ -n "${PYRAMID_CONFIG:-}" ]]; then
  ARGS+=(--config "$PYRAMID_CONFIG")
fi
if [[ -n "${PYRAMID_QA_DIR:-}" ]]; then
  ARGS+=(--qa-dir "$PYRAMID_QA_DIR")
fi
if [[ "${PYRAMID_OPEN:-0}" == "1" ]]; then
  ARGS+=(--open)
fi

echo "Pyramid 四层平台启动中"
echo "Python: $PYTHON"
echo "Output: $OUTPUT"
echo "URL: http://127.0.0.1:$PORT/"
echo "Executor: local thread pool. Ray is an optional future backend."
exec "$PYTHON" -B -m pyramid "${ARGS[@]}"
