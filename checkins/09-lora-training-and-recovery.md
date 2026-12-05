# 09 Frozen BF16 adapter training and recovery

Training and optimizer restart passed on the official BF16 checkpoint on
`llm-60`. Adapter-bound vLLM inference, disk restart and continuation
are pending. The candidate is unpromoted.

## Training scope

PCC's trainer at `f5da391` trains a rank-eight output-head LoRA with
alpha eight. The vLLM feature tool at `db8436d33` reads the independent
Torch decoder's BF16 hidden states and full base logits on the GPU.
The input manifest binds all 33 official weight shards, the tokenizer,
the config, the data split and the feature file. The base weight digest
is `de5aadeecfc11a111d2d190e4eb9429f060604ff936c876386d928ef61a14038`.

Only the two adapter factors receive gradients. The PCC-managed CPU
trainer uses BF16 forward arithmetic and FP32 AdamW masters and moments,
one thread, seed 1729, learning rate 0.002 and no weight decay. It
performed two updates on two short invented workshop prompts. The two
held-out prompts use different token sequences. The results below are
target-token cross-entropy losses.

| Prompt | Before | After two updates |
| --- | ---: | ---: |
| Training prompt 1, target “ blue” | 4.73317 | 4.39954 |
| Training prompt 2, target “ blue” | 4.64430 | 4.18207 |
| Held-out workshop prompt, target “ blue” | 4.66545 | 4.31589 |
| Held-out opposite-of-up control, target “ down” | 1.75764 | 1.75774 |

A fresh process resumed from the first update. Its second update, both
held-out losses, PEFT configuration, BF16 adapter weights and serialized
FP32 optimizer tensors matched the uninterrupted run byte for byte. Changed
seed, reordered data, wrong manifest digest, corrupted moments and corrupted
adapter weights were refused. Retrying an identical request reused the
completed version. An isolated serving read verified the adapter files with
the optimizer file removed.

| Artifact | SHA-256 |
| --- | --- |
| Frozen feature manifest | `2aa8c0325a175615b1660a31490512376fe26ad50da0e1938ceb06e506ef3902` |
| Candidate adapter, 4,006,112 bytes | `d7df803c87fd9566c706449e82bff9bc9d4f230417be33d40e271a2d2f13f78e` |
| Optimizer state | `cd06e98bc25ef659bb788a7ff147de2a2ac2f275392a0e9dd82a0c95e54e134d` |
| Candidate version manifest | `022b2a689ceee30c7ac942e1d8c7dfd4210e337cc9e25be4784d6b6c0250ba76` |

In `/mnt/fast_cache/work/pcc-qwen4-integration/vllm-bf16-torch-lora.QItzyK`
the recorded commands are `bash features.sh`, `bash train-compare.sh features
real-jobs` and `CUDA_VISIBLE_DEVICES=-1 bash env.sh -m
tools.test_qwen4_pytorch_lora features real-jobs`. Repeated capture
requires a new output directory. The training and negative-control
receipts are `real-training.json` and `real-negative.json`.

After training, all 33 base shards were reread and SHA-256 checked
against the before-training manifest. Their combined size was
113,646,722,552 bytes. The configuration and tokenizer also matched.
A separate readback verified the complete factor, optimizer and PEFT
files in each of the three training outputs, the first-step parent of
the resumed run and the digest of each published candidate manifest.
The receipt gives the feature capture's source and the exact training
module hashes from the host.
[Frozen-weight, optimizer and candidate verification](https://github.com/CC-David-CC/Private_Context_COW/blob/qwen4-35b-a3b-integration/experimental/branching_context/evidence/runs/qwen4-vllm-frozen-bf16-head-lora-training-20261205.json)

Two additional tests on local NVMe killed the CPU trainer during publication
of its first AdamW update. One stopped after the checkpoint directory was
renamed and before its parent directory was synced. The other stopped after
the candidate version became visible and before its directory was synced.
The earlier retry skipped the interrupted sync in both cases.

With PCC `fd7abe43407ac741a1d3b3786842f0119ea50a4e`, each retry synced
the checkpoint parent and then the version directory before acknowledging
the candidate. A fresh process resumed update two in each case. The adapter
and FP32 optimizer files matched the uninterrupted run byte for byte.
Both held-out losses matched exactly. The canonical candidate manifest retained the SHA-256
in the table above. The test exercised process death on a running host.

From the staged PCC checkout on `llm-60`, run
`python -m tools.test_qwen4_pytorch_lora FEATURES ORIGINAL_TRAINING_JOBS --crash-publication`
with the feature and job directories recorded below. The shared publisher
also passed its 12 existing contract tests.
[Crash points, observed sync calls and optimizer digests](https://github.com/CC-David-CC/Private_Context_COW/blob/qwen4-35b-a3b-integration/experimental/branching_context/evidence/runs/qwen4-vllm-optimizer-publication-crash-20261205.json)

At PCC `2ae2ef9` the trainer verifies and decodes the same bytes for
both BF16 factors and the FP32 optimizer state. On restart each of
the five candidate files was opened once. The loaded masters and both
AdamW moments matched the saved tensors exactly. Running all three
training paths again reproduced their original adapter and optimizer
digests and held-out losses. The two independent held-out logit rows also
reproduced their original file byte for byte.
[Training commands, read counts, restart tests and held-out hashes](https://github.com/CC-David-CC/Private_Context_COW/blob/qwen4-35b-a3b-integration/experimental/branching_context/evidence/runs/qwen4-vllm-lora-verified-optimizer-bytes-20261205.json)

An independent GPU repeat at `bc0ba0eab` reproduced the entire
feature payload and manifest byte for byte. These contain the BF16 hidden
features and 248,320 base logits for each of the four prompts. On
`llm-60`, run `bash features-repeat.sh` in `vllm-lora-integrated.zyUbhH`.
[Repeated frozen-base feature capture](https://github.com/CC-David-CC/Private_Context_COW/blob/qwen4-35b-a3b-integration/experimental/branching_context/evidence/runs/qwen4-vllm-frozen-base-feature-repeat-20261205.json)

## Held-out BF16 serving control

An adapter-free vLLM worker on `llm-60` consumed the two original held-out
prompts in 24 input forwards with MTP off and the qualified BF16 GDN
reduction. All 248,320 logits on each prompt matched independent Torch
byte for byte. The two next-token IDs were 264 and 1441. A second reader
verified the entire output tensors against the frozen feature manifest.
[Base-worker profile, commands and raw row digests](https://github.com/CC-David-CC/Private_Context_COW/blob/qwen4-35b-a3b-integration/experimental/branching_context/evidence/runs/qwen4-vllm-bf16-base-heldout-20261205.json)

The candidate's training checkpoint pins the held-out feature manifest.
Changing just one held-out target previously reached engine construction
and passed a comparison using recorded rows. The revised qualification
probe rejected the changed fixture before starting vLLM. Repeating
training and optimizer restart reproduced both held-out losses and every
published factor and moment.
[Fixture substitution and repeated training controls](https://github.com/CC-David-CC/Private_Context_COW/blob/qwen4-35b-a3b-integration/experimental/branching_context/evidence/runs/qwen4-vllm-lora-pinned-heldout-fixture-20261205.json)

## Output-head warmup

Enabling only the BF16 LoRA output head exposed a startup failure after
all 33 shards loaded. vLLM registered the adapter target as `lm_head`
and installed its wrapper at `language_model.logits_processor`. Warmup
walked the physical module names, missed the registered target and
created an empty set of factors. The engine failed before the first
request. Commit `f242578c1` makes warmup use the registered names and
declares Qwen4's output head as a supported target.

On the staged reference runtime at `431bbf613`, worker 1845606 exposed
one rank-eight BF16 output head and zero selected adapters. Its public
generation API reproduced all 248,320 independent base logits on each
held-out prompt and selected IDs 264 and 1441. Both the manager test and
a public generation test on a small Llama reproduced the original failure.
All 47 LoRA manager tests passed with the fix. On `llm-60`,
`vllm-bf16-fixed-head-check.EQNuBl/retry.sh` runs the official-model
control and `qualify-final.sh` runs the before/after regression tests.
[Source revisions, test commands, wrapper shapes and raw row digests](https://github.com/CC-David-CC/Private_Context_COW/blob/qwen4-35b-a3b-integration/experimental/branching_context/evidence/runs/qwen4-vllm-bf16-head-lora-warmup-20261205.json)

## Independent continuation for the selected candidate

Independent Torch evaluated the first 14-token held-out prompt and eight
subsequent one-token steps using the trained CPU output-head factors.
With eligible IDs 123 and 400, the first three choices were 123, 400,
400. The next five were all 400. A fresh Torch process consumed the
14-token prefix once, applied all eight cached steps, and reproduced
every BF16 hidden state and all nine complete adapted logit rows. The
17-token interruption and the five following rows now have independently
recorded expected values for the vLLM recovery test.

On `llm-60`, `torch-bf16-head-continuation.bysgiK/run.sh` generates
these predictions and `repeat.sh` checks the saved tensors against the
single-pass cache schedule.
[Candidate identity, token choices and nine independent vocabulary hashes](https://github.com/CC-David-CC/Private_Context_COW/blob/qwen4-35b-a3b-integration/experimental/branching_context/evidence/runs/qwen4-vllm-bf16-lora-continuation-oracle-20261205.json)

## Independent BF16 base continuation after restore

With no adapter selected, a worker on `llm-60` saved the interrupted
branch at position 17 of a 1,088-token attention page. A fresh worker
reopened it in 0.203 s after startup with zero prefix forwards. It
consumed five new tokens. The restored boundary row and all five
subsequent rows matched both the original worker and independent Torch
byte for byte across all 248,320 logits. Both maximum and RMS error
were zero. The Torch reference used the same 14-token prefill and eight
one-token forwards.

The verifier also detected a copied pair of warm and cold rows with
the same deliberate 0.125 error in one logit. Both greedy choices still
agreed. The original checkpoint and its comparison tensors were preserved.
[Reproduction commands, page size, per-row hashes and negative controls](https://github.com/CC-David-CC/Private_Context_COW/blob/qwen4-35b-a3b-integration/experimental/branching_context/evidence/runs/qwen4-vllm-bf16-lora-cached-base-recovery-20261205.json)

## Open adapter-serving gate

The selected candidate requires owner approval for vLLM activation.
The GPU gate compares both adapted rows against the independent
predictions at the frozen 0.05 maximum and 0.005 RMS limits. A fresh
worker must recover the interrupted branch with zero prefix forwards,
reproduce five committed tokens and all six full rows, and preserve the
adapter identity and terminal controller. An adapter-free worker must
refuse the adapted snapshot before doing any forward work.
[Independent adapted-row predictions](https://github.com/CC-David-CC/Private_Context_COW/blob/qwen4-35b-a3b-integration/experimental/branching_context/evidence/runs/qwen4-vllm-frozen-lora-heldout-rows-20261205.json)
