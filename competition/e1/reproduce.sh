#!/usr/bin/env bash
# Start the official Halo trainer and rollout images on two local Hopper GPUs.
set -euo pipefail
entry="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$entry/../.." && pwd)"
output="$(realpath -m "${1:?Pass a new output directory}")"
seed="${2:-101}"
data="$(realpath "${HALO_TRAINING_DATA:-$entry/data}")"
trainer="public.ecr.aws/whitecircle/halo:hopper-1.3.0"
engine="public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
revision=cdbee75f17c01a7cc42f958dc650907174af0554
trainer_gpu="${HALO_TRAINER_GPU:-0}"
rollout_gpu="${HALO_ROLLOUT_GPU:-1}"
[[ "$trainer_gpu" != "$rollout_gpu" ]]
python3 - <<'PYTHON'
import socket

for port in (8000, 51216):
    with socket.socket() as sock:
        try:
            sock.bind(("127.0.0.1", port))
        except OSError as error:
            raise SystemExit(f"Required local port {port} is unavailable") from error
PYTHON
# Verify the trainer source even in a shallow checkout.
[[ "$(git -C "$root" rev-parse HEAD:halo)" == 470cd7ac491d75b8a3ee68db907d5d2327f441bb ]]
[[ "$(git -C "$root" rev-parse HEAD:scripts)" == ef3e919d478e4b554b9298220e34e778cc799e10 ]]
mkdir "$output"
mkdir "$output/cache"
run="$output/run"
prefix="halo-e1-$$"
common=(--network host --ipc host --user "$(id -u):$(id -g)" -v "$root:$root:ro" -v "$output:$output"
        -w "$root" -e "HOME=$output" -e "HF_HOME=$output/cache/hf" -e HF_HUB_DISABLE_IMPLICIT_TOKEN=1)
if [[ "$data" != "$entry/data" ]]; then common+=(-v "$data:$data:ro"); fi
trainer_env=(-e "PYTHONPATH=$root:$root/competition/tool_efficiency:$root/competition/tool_necessity"
             -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e DIST_NCCL_TIMEOUT_MINUTES=10
             -e NCCL_IB_DISABLE=1)

cleanup() {
    docker rm -f "$prefix-worker" "$prefix-rollout" >/dev/null 2>&1 || true
}
trap cleanup EXIT
train_python() {
    local limit="$1"
    shift
    timeout "$limit" docker run --rm --name "$prefix-worker" --gpus all -e "CUDA_VISIBLE_DEVICES=$trainer_gpu" \
        "${common[@]}" "${trainer_env[@]}" --entrypoint python "$trainer" "$@"
}
cpu_python() {
    local limit="$1"
    shift
    timeout "$limit" docker run --rm --name "$prefix-worker" \
        "${common[@]}" "${trainer_env[@]}" --entrypoint python "$trainer" "$@"
}
cpu_python 5m "$entry/prepare.py" "$run" --seed "$seed" --data-dir "$data"
train_python 25m scripts/training/sft.py "$run/sft.yaml" > "$run/sft.log" 2>&1
cpu_python 3m competition/tool_necessity/scale_adapter.py \
    "$run/sft/checkpoint-192" "$run/sft-half" --alpha 16
cpu_python 6m scripts/after_training/merge_peft_adapters.py --adapter_dir "$run/sft-half" \
    --output_dir "$run/merged-sft" --base_revision "$revision" --streaming

# The measured server used its default engine seed 0. Training requests omit a seed.
docker run --detach --rm --name "$prefix-rollout" --gpus all -e "CUDA_VISIBLE_DEVICES=$rollout_gpu" "${common[@]}" -w / \
    -e VLLM_USE_V2_MODEL_RUNNER=1 -e VLLM_BATCH_INVARIANT=1 -e VLLM_SERVER_DEV_MODE=1 \
    -e VLLM_ENFORCE_STRICT_TOOL_CALLING=0 -e NCCL_IB_DISABLE=1 \
    --entrypoint python "$engine" \
    -c 'from vllm.entrypoints.cli.main import main; main()' serve "$run/merged-sft" \
    --host 127.0.0.1 --port 8000 --dtype bfloat16 --generation-config vllm \
    --max-model-len 8192 --enable-auto-tool-choice --tool-call-parser hermes \
    --return-tokens-as-token-ids --logprobs-mode processed_logprobs \
    --weight-transfer-config '{"backend":"nccl"}' > "$run/rollout.container"
for i in $(seq 1 240); do
    if curl --fail --silent --max-time 1 http://127.0.0.1:8000/health > /dev/null; then break; fi
    sleep 2
done
if ! curl --fail --silent --max-time 1 http://127.0.0.1:8000/health > /dev/null; then
    docker logs "$prefix-rollout" > "$run/rollout.log" 2>&1 || true
    exit 1
fi
if ! train_python 35m -m torch.distributed.run --standalone --nproc_per_node=1 \
    competition/tool_efficiency/train_environment.py "$run/environmental.yaml" \
    > "$run/environmental.log" 2>&1; then
    docker logs "$prefix-rollout" > "$run/rollout.log" 2>&1 || true
    exit 1
fi
docker logs "$prefix-rollout" > "$run/rollout.log" 2>&1
docker rm -f "$prefix-rollout" > /dev/null
cpu_python 6m scripts/after_training/merge_peft_adapters.py \
    --adapter_dir "$run/environmental/checkpoint-48" --output_dir "$run/merged-environmental" --streaming
train_python 15m scripts/training/grpo/offline.py "$run/offline.yaml" > "$run/offline.log" 2>&1
cpu_python 6m scripts/after_training/merge_peft_adapters.py \
    --adapter_dir "$run/offline/checkpoint-32" --output_dir "$run/merged" --streaming
printf '%s\n' "$run/merged"
