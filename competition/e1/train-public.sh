#!/usr/bin/env bash
set -euo pipefail
entry="$(cd "$(dirname "$0")" && pwd)"
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN HF_TOKEN_PATH OPENAI_API_KEY
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export HALO_TRAINING_DATA="$(mktemp -d)"
trap 'rm -rf -- "$HALO_TRAINING_DATA"' EXIT
for name in train.jsonl environment-pool.jsonl direct-tasks.jsonl offline-groups.jsonl; do
  curl -q --fail --silent --show-error --location --max-time 90 "https://huggingface.co/datasets/Sihyeon02/tool-necessity-e1-data/resolve/d73260737f13b490fc63ffe4377e1ccb1b3b2191/$name" -o "$HALO_TRAINING_DATA/$name"
done
bash "$entry/reproduce.sh" "$@"
