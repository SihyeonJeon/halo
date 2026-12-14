# Calibrated tool necessity

Track `ft-hf`. Model `Qwen/Qwen3-4B-Instruct-2507`.

Team lead: @SihyeonJeon

Public submission branch `work`

## Method and result

An assistant with tools has to choose between calling a tool, asking for a missing detail, saying the tools can't do it and answering directly. Base Qwen3-4B-Instruct calls too often: on the 200 hold-back requests among 300 used When2Call items it held back on 86. We post-trained it with Halo to choose better. E1 applies supervised fine-tuning, environmental GRPO on executed tasks, then offline GRPO. The environmental stage samples task families in proportion to their share of the training pool within each call-budget group.

The main finding concerns the environmental stage. Our earlier recipe, called fixed below, let the training seed pick that stage's 48 prompts. The share that needed a call came out at 73%, 46% and 69% across three seeds, against 55% in the 402-prompt pool, and success on our record tasks ranged from 61.98% to 76.04%. E1 gives every seed one schedule with eight call and eight no-call prompts in each 16-update block. With it the mean rose on all three main measures and the record-task range narrowed to 74.39% to 79.69%. The gap on 300 When2Call items fell from 6.00 to 3.75 points.

The published checkpoint, E1 seed 101, was confirmed in one locked run on items left untouched during development. On 451 sealed When2Call items its balanced native call/no-call accuracy was 82.34% against 73.79% for base, a paired change of +8.55 points with a 95% interval of +5.35 to +11.66, with the same counts at serving seeds 17, 29 and 43. Required calls made were 138 of 161 against 151, and no-calls kept were 78.97% against 53.79%. On 384 fresh executed record tasks at each of the three serving seeds, success without excess calls was 79.69% against 50.43%, with 0.424 calls and 29.06 completion tokens per item against 0.681 and 59.79. On 339 sealed BFCL items at serving seed 17 both models scored 304. The receipt for the read is the lock SHA-256 `5a729d6d3996704f2871ee1d8a4b028559121d332e74d183e275ed106e57092e`.

The recipe evidence comes from development items. Across three training seeds on 300 used When2Call items, E1 averaged 82.33% balanced native call/no-call accuracy (80.50 to 84.25%). The fixed recipe averaged 80.25% (77.00 to 83.00%) and base scored 70.50%. On 711 used items, E1 averaged 81.38% (80.11 to 82.53%) and the fixed recipe averaged 79.87% (79.11 to 80.34%). On our executed record tasks, success without excess calls was 77.31% (74.39 to 79.69%) for E1, 70.66% (61.98 to 76.04%) for the fixed recipe and 48.00% for base. On those tasks E1 averaged 0.442 calls and 30.33 completion tokens per item (0.417 to 0.479 and 28.52 to 32.84) against 0.692 and 59.56 for base.

The December 13 seed-101 replay scored 80.39% on 711 items, 80.75% on 300 items and 74.91% on executed success without excess, inside the three-seed range on each. Modal ran the same stage scripts and configs in separate functions, bypassing the Docker wrapper. The environmental merge resumed on CPU from the saved adapter after the merge timed out. Same-seed clean SFT reruns at seeds 202 and 303 moved balanced accuracy on 711 items by +0.13 and +0.24 points.

Without tools offered, E1 seed 101 scored 79.0% on IFEval (base 75.0%), 71.5% on MMLU (base 70.5%) and 89.5% on GSM8K (base 88.5%) on 200-item used samples.

## Reproduction

The [recipe](e1/README.md) gives the pinned dataset fetch and the two-H100 setup. Then run `bash competition/e1/train-public.sh /tmp/halo-e1-training 101`. The [manifest](submission.yaml) records the native evaluation command. [Merged E1 checkpoint](https://huggingface.co/Sihyeon02/qwen3-4b-tool-necessity-e1/tree/61ded4f7a19a65d5d858e71c8b1a5373f1a89117) · [Training dataset](https://huggingface.co/datasets/Sihyeon02/tool-necessity-e1-data/tree/d73260737f13b490fc63ffe4377e1ccb1b3b2191). Generate additional executed-tool tasks with `python3 competition/tool_necessity/revised_tasks.py --split test --seed 809 --count 384`.

Training reuses NVIDIA When2Call and its cited APIGen source, Hermes, Glaive, the MMLU auxiliary training split and GSM8K train. BFCL is evaluation only. The When2Call score is binary: a reply without a native call counts as holding back only if it stops with nonempty text and no leaked tool markup. Other replies without a native call are invalid and score as wrong for their item.

## Platforms used

Modal H100s ran supervised training, two-GPU environmental GRPO, offline GRPO and single-GPU native evaluation. Seed-101 stages and used-set evaluation took 48.91 H100 function minutes. Environmental GRPO, offline GRPO and evaluation metered $2.19, $0.27 and $0.39. SFT GPU cost was estimated at $0.97. Hugging Face hosts the model, data and writeup. Earlier action audits used 3,580 brokered OpenAI gpt-4.1-mini calls with $1.45 recorded token cost. The reported native scores use deterministic graders. Codex implemented the runs and Claude Code reviewed the evidence. The submission cutoff is December 13, 2026 at 11:59 PM PT.

## Acknowledgment

Confirmed by @SihyeonJeon on 2026-12-02.
