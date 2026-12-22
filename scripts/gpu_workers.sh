#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
for i in 0 1 2 3; do
    port=$((18181+i))
    if (( i%2==0 )); then model=Qwen3-VL-4B-Instruct; else model=Qwen3-VL-8B-Instruct; fi
    if test -r "$port.pid" && kill -0 "$(cat "$port.pid")" 2>/dev/null; then
        echo "$port already running"
        continue
    fi
    CUDA_VISIBLE_DEVICES=$i nohup bash -c '
        for _ in {1..480}; do
            if test -r "$1/verified.sha256.json"; then exec .venv/bin/python -u -m scripts.gpu_vlm --model "$1" --port "$2"; fi
            sleep 5
        done
        echo "missing verified weights" >&2
        exit 1
    ' _ "$model" "$port" > "$port.log" 2>&1 </dev/null &
    echo $! > "$port.pid"
    echo "$i $port $model $!"
done
