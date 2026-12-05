# 09 Frozen BF16 adapter training and recovery

Check-in 09 passed on the official BF16 checkpoint on `llm-60`.
PCC reproduced training and optimizer restart byte for byte. vLLM loaded
the owner-approved rank-eight output-head adapter, restored its interrupted
branch in a fresh process, and matched independent Torch across all six
complete continuation rows. This qualification covers BF16 text with MTP off.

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

## Approved adapter serving and fresh-process recovery

The owner selected the candidate by the version-manifest SHA-256 in the
training table above. The run used vLLM integration commit `846eac75b`
and PCC `649475abd8cf098e3d39ca10f9fcd5f9c0828ada`. Adapter activation is explicit on each worker.
The first worker compared both held-out prompts with the independently
saved Torch predictions, using the frozen 0.05 maximum and 0.005 RMS limits.

| Held-out prompt | Logits changed from base | Max / RMS error vs adapted Torch |
| --- | ---: | ---: |
| Workshop, 14 tokens | 236,719 of 248,320 | 0 / 0 |
| Opposite of up, 10 tokens | 232,767 of 248,320 | 0 / 0 |

After three generated tokens, worker 1920454 saved the branch at
position 17 inside a 1,088-token attention page. Fresh worker 1921581
reopened the 139,887,632-byte payload in 0.205 s after startup with zero
prefix forwards. Its restored row and all five subsequent rows matched
both the original worker and independent Torch byte for byte. With legal
IDs 123 and 400, both workers committed five copies of ID 400 and reached
the same terminal snapshot and controller. Worker 1922694, started with
base weights alone, refused the adapted branch before any forward and
matched the frozen base logits on both held-out prompts.

On `llm-60`, run `bash serve-selected.sh` in
`vllm-lora-cached-qualification.GjTekv` with the version file, manifest
digest, features directory and held-out reference from the receipt below.
The runner creates a fresh store for each run. The receipt includes the
adapter and controller bindings, raw tensor hashes and per-position
comparisons for all 248,320 logits.
[Three-worker recovery receipt, frozen inputs and exact command](https://github.com/CC-David-CC/Private_Context_COW/blob/qwen4-35b-a3b-integration/experimental/branching_context/evidence/runs/qwen4-vllm-approved-bf16-lora-recovery-20261205.json)

## Adapter metadata and recovery-probe controls

Seven CPU allocator tests passed on `llm-60`. Both base and adapter-bound
requests shared a complete page and received a private write tail.
Capture and fork refused a base request against an adapter binding,
a changed name, ID or path, and an in-place reload. Each refusal
preserved the original page table and free-page count. These cases use
LoRA request metadata and the real vLLM block pool without loading
adapter weights. Run `bash adapter-tests/run.sh` in
`vllm-lora-qualified-gdn.AHGk8Z` to repeat them. The test source Git blob was
`267edc3d94a4e2e80ee184d3609b3cf9cac40bb8`.

The public PCC input contract now exposes the SHA-256 binding of the
selected PEFT configuration and factors. Previously the model ID bound
those files, but its public adapter list was empty. The serving probe
reads the expected binding from the pinned training checkpoint and checks
it at capture and cold reopen.

In `vllm-lora-public-contract.wLQhIs` on `llm-60`, run
`CUDA_VISIBLE_DEVICES='' bash env.sh check-contract.py`. With a synthetic
CPU worker, two fresh staging paths gave the same model ID. Changing
either file changed the ID. PCC refused an incompatible public input
contract. Worker startup also refused a missing, unexpected or different
adapter digest. The archived-row test in `archive-contract.py` refused
a changed binding on reopen. These tests exercised metadata validation.

The serving probe saves both complete held-out rows, the warm continuation
and the independently reopened continuation. It resolves the saved branch
head after restart and compares the payload checksum, model and execution
identities, consumed token count, full token history, terminal snapshot and
controller. The five continuation steps must consume exactly five forwards.

On `llm-60`, CPU tests of probe blob
`00e2964bdb62f78c8ae3dc549e3424efc48dd423` read all four frozen
base and adapted rows back with matching digests. The held-out check rejected
a changed input history, a changed logit and swapped rows. A separate test
fed six archived BF16 base-model rows through the cold verifier. It rejected
seven changes to the branch, payload, forward count, histories, terminal
identity and row values. Both tests exercised the verifier with recorded
data.
[Commands, inputs and CPU control results](https://github.com/CC-David-CC/Private_Context_COW/blob/qwen4-35b-a3b-integration/experimental/branching_context/evidence/runs/qwen4-vllm-lora-readback-controls-20261205.json)

## Warm single-client BF16 throughput

The approved adapter and the base model each generated five greedy turns
after one warmup on the same GPU. Both used the reference BF16 profile,
GDN sum reduction, 2,071-position capacity and MTP off. Each natural
prompt had a 512-token output limit. The stream timer spans the first
and last token callbacks. The turn timer includes the terminal logit
export. Both start after prefill and finish before an explicit disk save.

| BF16 profile | Output tokens | Median stream tok/s | Median turn tok/s |
| --- | ---: | ---: | ---: |
| Base | 1,523 | 33.50 | 33.13 |
| Approved output-head LoRA | 1,528 | 33.25 | 32.84 |

A second process for each profile reopened the short interruption and
the 2,058-token interruption with zero prefix forwards, reproducing the
next eight tokens and full terminal row in each case. The raw receipt
records individual turn lengths, timing ranges, worker IDs and row hashes.
[Benchmark commands and four restore receipts](https://github.com/CC-David-CC/Private_Context_COW/blob/qwen4-35b-a3b-integration/experimental/branching_context/evidence/runs/qwen4-vllm-approved-bf16-lora-throughput-20261205.json)
