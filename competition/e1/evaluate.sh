#!/usr/bin/env bash
# In Halo's vLLM evaluation image. With an external server, pass its served model name.
set -euo pipefail
entry="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$entry/../.." && pwd)"
model="${1:?Pass model directory or Hub ID}"
seed="${2:?Pass serving seed}"
output="${3:-/tmp/when2call-e1.json}"
evaluator="$root/competition/tool_necessity/when2call_eval.py"
fixture="$root/competition/tool_necessity/when2call_splits.json"
unset OPENAI_API_KEY HF_TOKEN HUGGING_FACE_HUB_TOKEN HF_TOKEN_PATH
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export VLLM_BATCH_INVARIANT=1

if [[ -n "${HALO_EVAL_URL:-}" ]]; then
    exec timeout 8m python3 "$evaluator" --url "$HALO_EVAL_URL" --model "$model" --seed "$seed" \
        --split-lock "$fixture" --partition selection --concurrency 12 --output "$output"
fi
scratch="$(mktemp -d)"
pid=""
cleanup() {
    if [[ -n "$pid" ]]; then
        kill -- "-$pid" 2>/dev/null || true
        wait "$pid" 2>/dev/null || true
    fi
}
trap cleanup EXIT
port="${HALO_EVAL_PORT:-8000}"
python3 - "$port" <<'PYTHON'
import socket
import sys

with socket.socket() as sock:
    try:
        sock.bind(("127.0.0.1", int(sys.argv[1])))
    except OSError as error:
        raise SystemExit("The selected evaluation port is unavailable") from error
PYTHON
revision=()
if [[ "$model" == Qwen/Qwen3-4B-Instruct-2507 ]]; then
    revision=(--revision cdbee75f17c01a7cc42f958dc650907174af0554)
elif [[ "$model" == Sihyeon02/qwen3-4b-tool-necessity-e1 ]]; then
    revision=(--revision 61ded4f7a19a65d5d858e71c8b1a5373f1a89117)
fi
setsid timeout 10m vllm serve "$model" "${revision[@]}" --served-model-name evaluated \
    --host 127.0.0.1 --port "$port" --dtype bfloat16 --generation-config vllm --max-model-len 8192 \
    --enable-auto-tool-choice --tool-call-parser hermes > "$scratch/server.log" 2>&1 &
pid=$!
for i in $(seq 1 180); do
    if curl --fail --silent --max-time 1 "http://127.0.0.1:$port/health" > /dev/null; then break; fi
    if ! kill -0 "$pid" 2>/dev/null; then cat "$scratch/server.log" >&2; exit 1; fi
    sleep 2
done
if ! curl --fail --silent --max-time 1 "http://127.0.0.1:$port/health" > /dev/null; then
    cat "$scratch/server.log" >&2
    exit 1
fi
timeout 8m python3 "$evaluator" --url "http://127.0.0.1:$port/v1" --model evaluated --seed "$seed" \
    --split-lock "$fixture" --partition selection --concurrency 12 --output "$output"
printf 'Serving log: %s\n' "$scratch/server.log" >&2
