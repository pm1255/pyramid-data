#!/usr/bin/env bash
# Integration check from a clean checkout with the CPU requirements installed.
set -euo pipefail
cd "$(dirname "$0")/.."
python -m pip check
python -m pytest -q -rs
work=$(mktemp -d)
echo "Temporary workspace: $work"
python -m scripts.demo_release --output "$work/demo"
python -m scripts.verify_tags "$work/demo"
python -m pyramid verify-annotations --output "$work/demo"
unit=$(find "$work/demo/runs" -name contract.json -print -quit)
test -n "$unit"
python -m pyramid contract --unit "$(dirname "$unit")"
port=${PYRAMID_CHECK_PORT:-18741}
python -m pyramid serve --output "$work/demo" --config configs/offline.json --port "$port" &
server=$!
trap 'kill "$server" 2>/dev/null || true; wait "$server" 2>/dev/null || true' EXIT
for page in index.html annotations/index.html analysis/index.html ego2robot/; do
    curl --noproxy '*' -fsS --retry 12 --retry-delay 1 --retry-connrefused --max-time 15 \
        "http://127.0.0.1:$port/$page" -o "$work/page.html"
    kill -0 "$server"
    grep -qi '<html' "$work/page.html"
    echo "Loaded $page"
done
