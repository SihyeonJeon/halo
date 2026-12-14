# E1 recipe

Run from the checkout on a host with Docker, NVIDIA Container Toolkit, two H100s, and the
public Halo 1.3.0 trainer and vLLM images. Ports 8000 and 51216 must be free on loopback.
The trainer uses GPU 0 and the rollout server uses GPU 1. Set `HALO_TRAINER_GPU` and
`HALO_ROLLOUT_GPU` to use a different pair. Both official containers see the available GPUs;
CUDA device selection keeps the trainer and rollout workloads on separate devices.

```sh
bash competition/e1/train-public.sh /tmp/halo-e1-training 101
```

The command prepares the inputs, trains SFT from the pinned public base, merges the half-strength
adapter, runs environmental GRPO against the local rollout server, then trains and merges the
offline adapter. It writes the final standalone model to `/tmp/halo-e1-training/run/merged`
and keeps the effective YAMLs and logs in that run directory. The seed argument sets all
three trainer seeds. The measured environmental rollout server used engine seed 0 through
the vLLM default, with the per-request seed field omitted. The training seed controls
the trainer RNG. The prompt schedule uses its own seed and stays fixed across retrains.

Generate and inspect the configs without launching a GPU using Python with Halo's PyYAML
dependency.

```sh
python3 competition/e1/prepare.py /tmp/halo-e1-configs --seed 101 --data-dir "$HALO_TRAINING_DATA"
```

The generator writes the 48-prompt schedule from the linked training pool and verifies
its SHA-256 against [recipe.json](recipe.json). To prepare an external copy of the training
files, pass its directory with `prepare.py --data-dir`, or set `HALO_TRAINING_DATA` for the
training launcher. Both paths verify the input content hashes before use. Each 16-update block contains eight zero-budget
and eight positive-budget tasks, with family allocation proportional within each stratum.
The environment and reward come from `competition/tool_efficiency/environment.py` and
`competition/tool_efficiency/records.py`.

For the confirmation evaluation, use the Halo vLLM image and run
`bash competition/e1/evaluate.sh MODEL 17`. The command serves the supplied model on one GPU,
uses native Hermes parsing, and evaluates the 451 ordered When2Call confirmation IDs. It can also score
an existing server when `HALO_EVAL_URL` is set to its `/v1` URL and `MODEL` is its served name.
The evaluation seed is independent of the training seed.

## Fetch the pinned training inputs

```bash
export HALO_TRAINING_DATA="$(mktemp -d)"
for name in train.jsonl environment-pool.jsonl direct-tasks.jsonl offline-groups.jsonl; do
  url=https://huggingface.co/datasets/Sihyeon02/tool-necessity-e1-data/resolve/d73260737f13b490fc63ffe4377e1ccb1b3b2191
  curl -q --fail --silent --show-error --location "$url/$name" -o "$HALO_TRAINING_DATA/$name"
done
```

## Training sources

The linked dataset contains the full input rows used by each stage. The SFT input combines
transformed [NVIDIA When2Call](https://huggingface.co/datasets/nvidia/When2Call) training rows
under CC BY 4.0 and project-generated record tasks. The public NVIDIA release cites Salesforce
APIGen as an upstream source. We adapted the released prompts and chosen responses to native
chat messages and removed an overlap-flagged row. The environment uses generated record and
instruction tasks, [MMLU auxiliary train](https://huggingface.co/datasets/cais/mmlu) under MIT,
and the [GSM8K training split](https://github.com/openai/grade-school-math) under MIT.

The offline input contains the audited fixed completions and scalar rewards used for replay.
Its training prompts come from When2Call, project-generated examples, GSM8K train,
[Nous Hermes function calling](https://huggingface.co/datasets/NousResearch/hermes-function-calling-v1)
under Apache 2.0, and [Glaive function calling](https://huggingface.co/datasets/glaiveai/glaive-function-calling-v2)
under Apache 2.0. BFCL is an evaluation source.
