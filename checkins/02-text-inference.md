# 02 Text inference

On both official checkpoints, the single-sequence reference profile
matched independent Torch across all 248,320 logits after prefill at 67
and 2,055 tokens. Fresh workers reproduced the public vLLM continuation
rows byte for byte. On BF16, matching Torch on the five subsequent
cached decode steps at 2,055 requires `--reference-gdn-sum`. The earlier
GDN reduction reached 2.56250 maximum error on that sequence. The
optimized BF16 and FP8 profiles also exceed the independent limits.

The vLLM worker records all 248,320 raw logits before sampler masking. Tests
must use the same official checkpoint, consumed token IDs, precision, cache
formats, and prefill schedule in vLLM and the independent Torch reference.
Speculation is disabled for this check-in.

The existing 2,055-token PCC qualification limits apply to the independent
comparison. Require finite full-vocabulary logits, matching top-1, a maximum
absolute error of 0.05, and an RMS error of 0.005. The exact continuation or
cold-repeat tests require matching bytes for every same-profile logit row.

## Current evidence

FP8 with E4M3 indexer and NVFP4 attention KV reproduced eight complete rows
and the corresponding greedy tokens after reopening at token 67. Two BF16
cold captures at 2,055 tokens diverged at the first QSA layer while the token
embedding, PLE, and first three GDN outputs matched. A separate BF16
instrumentation run measured identical QSA scores and selected block sets
with different block order at the first divergent QSA layer. The sampled
token was initially the same despite the different raw logits.

The PCC profile defaults to the QSA `torch` backend. It ranks scores stably,
breaks ties by block position, and passes the chosen blocks to attention in
position order. vLLM exposes this profile through its existing
`--sparse-indexer-topk-backend torch` option in commit `a364fc0d1`.
With this opt-in, BF16 reproduced the full logit frontier and eight new
full logit rows after a fresh-process restore at 2,055 tokens.

## Cost of stable block ordering

The BF16 test used eager execution, Triton GDN and MoE, SSD-backed PLE, and
MTP off. Each request used a 2,055-token prefix and generated 129 tokens.
Values are median decode throughput across four measured runs after one
warm-up per client count.

| Concurrent requests | vLLM auto | PCC stable | Decode cost |
| ---: | ---: | ---: | ---: |
| 1 | 29.80 tokens/s | 28.55 tokens/s | 4.2% |
| 4 | 110.41 aggregate tokens/s | 106.68 aggregate tokens/s | 3.4% |

An isolated single-row selection benchmark measured 6.4 µs for auto versus
70.8 µs for stable at 544 score columns and 513 visible compressed blocks.
The engine measurements include the full decode path. The reproducible
benchmark script and results are on `llm-60` under
`/mnt/fast_cache/work/pcc-qwen4-integration/vllm-fork-source.tZEG66/`
in `bench-order.py` and `qsa-order-{auto,torch,micro}.json`.

The fork's 2,055-token BF16 run and the independent Torch BF16 run both
selected token 400. All 248,320 logits were finite. Their maximum absolute
error was 2.64014 and RMS error was 0.57059. The independent numerical gate
failed. The Torch run used the official checkpoint with BF16 activations
and attention KV, stable indexer ranking, and the Transformers reference GDN
and causal convolution. Further layer comparison is required.

The measured runs use the installed vLLM `0.1.dev26393+gf247de72b` build on
`llm-60` and the fork's Python source linked against that build's CUDA
extensions. The BF16 comparison is in
`independent-bf16-2055.json` in the same evidence directory.

## Short BF16 comparison

The 67-token comparison used the same BF16 profile and fixture generator.
All 248,320 logits were finite and both engines chose token 123. Three of
the top five tokens overlapped. Maximum error was 3.17578125 and RMS error
was 0.574795. Reproduce with `bash run-bf16-short.sh "$PWD" 67` in the fork
evidence directory. The output is `fork-bf16-67/independent-bf16.json`.

On `llm-60`, `vllm-torch-layer.jfcdOz/run.sh` captured inputs and outputs for
all 40 attention blocks, 40 MoE blocks and the PLE block on that fixture.
The input to the first GDN already differed, with a maximum of 0.0625 and
RMS of 0.001635. A separate Torch experiment accumulated the hyperconnection
gate and residual operations in FP32 at the same boundaries as vLLM. This
matched every input element at the first GDN. With identical inputs its
output still differed by 0.027344 maximum and 0.001945 RMS. The complete
experimental logit comparison still failed at 2.96875 maximum and 0.530814
RMS. The baseline and diagnostic results are in `trace.json`, `result.json`
and their counterparts in `hc-match/`. The independent acceptance limits
apply to the complete logits.

The first GDN's input projection packs the query, key, value and output
gate weights into one matrix. Independent Torch reproduced all 823,296
projection elements using the packed matrix. Issuing the projections
separately changed 364 elements. With the same query, key, value and
decay/gate inputs, the independent Torch chunk and recurrent solvers each
differed from the vLLM GDN core output by 0.00073242 maximum. The final
projection was exact given the same input. The recorded `measure.py`,
`stages.json` and `projection-rounding.json` are in
`vllm-gdn-comparison.ryAJBH` on the same host.

Matching projection packing, convolution and gate precision in the Torch
diagnostic reduced the 67-token full-logit error to 2.83594 maximum and
0.47823 RMS. Four of the top five tokens matched. This run is in
`vllm-torch-layer.jfcdOz/hc-gdn-match/result.json`.

## FP8 comparison

On the fork's Python source and the installed CUDA libraries, both FP8
comparisons used BF16 attention KV, E4M3 indexer queries and keys, and
Triton GDN and MoE. The expert weights use 128-by-128 scale blocks. The
expert inputs and intermediate activations use E4M3 with dynamic FP32
scales per 128 values (`VLLM_USE_DEEP_GEMM_E8M0=0`). The independent
Torch implementation reads the original weight scales and quantizes both
expert activations. All 248,320 logits were finite in each comparison.

| Prefix | vLLM and Torch top-1 | Top-five overlap | Maximum error | RMS error |
| ---: | ---: | ---: | ---: | ---: |
| 67 | 123 | 3 | 2.84375 | 0.47160 |
| 2,055 | 400 | 3 | 2.46875 | 0.57861 |

The original measurements and commands are under
`vllm-fp8-torch-qual.HDgF3d/{run.sh,67/gate.json,2055/gate.json}`
in the evidence directory on `llm-60`.

## Native vLLM against independent Torch

The native build at `119e5273f` produced the following measurements. The
reference reads the official shards directly, streams the Transformers
decoder one layer at a time, and saves the 248,320-element FP32 output row.
The vLLM capture supplies the consumed token IDs, execution profile and
measured frontier. The reference implements the cache precision and stable
indexer selection in Torch. It uses the Transformers convolution and GDN
fallbacks and implements the FP8 expert quantization with FP32 scales.

| Checkpoint | Tokens | Top-1 in both runs | Maximum absolute error | RMS error | Gate |
| --- | ---: | ---: | ---: | ---: | --- |
| BF16 | 67 | 123 | 3.17578125 | 0.574795 | Failed |
| BF16 | 2,055 | 400 | 2.64013672 | 0.570589 | Failed |
| FP8 | 67 | 123 | 2.84375000 | 0.471604 | Failed |
| FP8 | 2,055 | 400 | 2.46875000 | 0.578607 | Failed |

From the fork, using the native runtime on `llm-60`, reproduce a comparison
with the commands below. Set `length=2055` for the long fixture. For FP8
use the official `-FP8` model directory and replace `--engram disk` with
`--engram gpu --indexer-dtype fp8`.

```bash
trial=$(mktemp -d)
model=/mnt/fast_cache/models/Qwen4-35B-A3B
length=67
export VLLM_USE_DEEP_GEMM_E8M0=0
export PYTHONPATH="$PWD/tools/pcc${PYTHONPATH:+:$PYTHONPATH}"
.venv/bin/python tools/pcc/probe.py capture "$trial" --tokens "$length" \
    --model "$model" --engram disk --moe-backend triton --gdn-prefill-backend triton
.venv/bin/python tools/pcc/torch_reference.py "$trial/state.safetensors" \
    --model "$model" --output "$trial/torch"
```

`comparison.json` contains both top-five lists, both row digests, measured
errors and frozen limits. The comparator exits 1 when either error exceeds
its limit or the finiteness or top-1 check fails. The four reference rows,
reports and recorded commands are in `vllm-torch-reference.U1TVWZ` under
the evidence directory. The BF16 2,055-token capture is in the sibling
`vllm-native-qualification.JERNnS/bf16-medium` directory.

## Where the BF16 short run diverges

On the native build, hooks captured the actual MoE gate inputs, logits,
expert IDs and weights at each of the 40 layers for all 67 tokens. The
instrumented vLLM frontier had the same SHA-256 as the original capture.
With each captured input, independent Torch reproduced every router logit
and every selected expert set across all 2,680 token-layer pairs. When
Torch ran from the prompt using its own hidden states, 1,917 of those
pairs selected a different expert set, including four in the first layer.

In a diagnostic replay, supplying vLLM's choices and routing weights to
Torch reduced the full-row RMS from 0.574795 to 0.038518 and the maximum
from 3.17578125 to 0.18359375. Replaying routing still exceeded both
limits. Earlier numerical differences in hidden states change which experts
run and amplify the final divergence. The independent gate above always
computes its own routing. Reproduce the diagnostic in
`vllm-moe-routes.edeya3` using `run-routes.sh`. The per-layer results are
in `baseline.json` and `baseline-replay.json`.

## Upstream Qwen4 MoE comparison

The PCC branch rebased onto upstream `5f2143010`, which includes the
official Qwen4 MoE loader and model changes from
[PR 71659](https://github.com/vllm-project/vllm/pull/71659).
The probe at `20a468bb7` now lets the official checkpoint select
`Qwen4MoeForConditionalGeneration`. The previous local loader is available
on `backup/pcc-qwen4-before-upstream-20261204`.

A first comparison ran the merged model code at `937ab3837`, the PCC
stable QSA change, and the installed day-zero CUDA libraries on `llm-60`.
All four rows were finite and agreed with independent Torch on top-1.

| Checkpoint | Tokens | Maximum absolute error | RMS error | Gate |
| --- | ---: | ---: | ---: | --- |
| BF16 | 67 | 2.79492188 | 0.459849 | Failed |
| BF16 | 2,055 | 3.14062500 | 0.520325 | Failed |
| FP8 | 67 | 2.93066406 | 0.452250 | Failed |
| FP8 | 2,055 | 2.81250000 | 0.568269 | Failed |

The measurements are in `vllm-upstream-qwen4.Vurq6Y/pilot-results`.
Each fixture has a captured vLLM frontier and its own independent Torch
row and report. Run `bash test-upstream.sh pilot` in that evidence directory's
parent to repeat the comparison.

The upstream loader test and the PCC stable-order regression both passed
on the rebased Python source at `20a468bb7` with the installed libraries.
The result is in `vllm-rebased-qualification.A2u2EL/pilot-results/focused-tests.log`.
On the merged-code pilot, both 2,055-token captures also reopened in fresh
workers with zero prefix forwards and eight byte-identical continuation rows.

The open [canonical sparse top-k PR](https://github.com/vllm-project/vllm/pull/67044)
implements the same tie break and visits selected blocks in ascending
position order. An isolated GPU test used its Triton post-pass at
`888843e723312abcd174a56bbfc7607ab5b0e4e2` after vLLM's automatic
selection. On tied finite scores, every output slot matched the PCC
Torch selector for all three tested shapes, including empty and partial
rows. For one row of 544 columns and 513 visible blocks, the automatic
selection plus the PR's post-pass took 40.3 µs median. The PCC selector
took 75.9 µs, and automatic selection alone took 6.9 µs. This measurement
covers the selection kernel calls. The PCC qualification probe still uses
the Torch implementation by default. The harness and results are in
`vllm-upstream-topk.hNdhLv/{check-topk.py,topk-result.json}` on `llm-60`.

## Independent logits with explicit rounding

On `llm-60`, an eager vLLM worker loaded the official weights and applied
experimental Torch arithmetic to Qwen4's gated residuals, routed experts,
GDN, sparse attention and lexical embeddings. It used vLLM's page tables,
cache storage, indexer and sampler. The separate reference process loaded
the official weights independently and computed its own routing. Both used
BF16 attention KV and stable QSA with speculation disabled. BF16 used SSD
lexical embeddings. FP8 used GPU lexical embeddings, an E4M3 indexer and
FP32 activation scales.

| Weights | Consumed tokens | Matching top-1 ID | Maximum absolute error | RMS error | Full row byte-identical |
| --- | ---: | ---: | ---: | ---: | --- |
| BF16 | 67 | 123 | 0 | 0 | Yes |
| BF16 | 2,055 | 400 | 0 | 0 | Yes |
| FP8 | 67 | 123 | 2.39843750 | 0.442875 | No |
| FP8 | 2,055 | 400 | 2.65234375 | 0.488553 | No |

The BF16 test matched all 248,320 elements in each row. At 67 tokens,
inputs and outputs also matched at all 81 traced GDN, sparse attention,
expert-block and lexical-embedding modules. The first GDN layer isolated
two effects on the same input. Computing the recurrence token by token
changed 83 BF16 core elements relative to the chunked prefill. The input
stride to the output projection also affected its BF16 result. The passing
run used 64-token GDN chunks and contiguous rows for that projection.

The evidence uses fork Python source `20a468bb7`, the installed day-zero
CUDA extensions, and arithmetic installed through the probe worker extension.
The public generation path and rebuilt native extensions require separate
qualification. Worker scripts and raw evidence are under
`/mnt/fast_cache/work/pcc-qwen4-integration/vllm-bf16-native-precision.xljt0Q`
on `llm-60`. The commands were `bash run-chunk.sh`, `bash run-medium.sh`
and `bash run-fp8.sh` from that directory. Inspect
`{chunk,chunk-medium,fp8-67,fp8-2055}/reference/comparison.json` for the
four independent comparisons and `chunk/stage-compare.json` for the trace.

### FP8 activation rounding on the rebased branch

The PCC patches rebased cleanly onto upstream `c605d5447`. The Qwen4 loader
and stable-QSA tests passed on `llm-60` at fork commit `226e8b2cb` using
the installed CUDA extensions. The 67-token FP8 trace on this revision
reproduced the previous frontier digest. On the same layer input, every
GDN, QSA and lexical-embedding module matched the independent evaluator.
All 40 expert blocks differed, starting with 42,031 of 137,216 BF16 output
elements in layer zero. Quantizing that block's actual input produced 166
different E4M3 codes across the 137,216 elements.

The next worker run used explicit FP32 division for the 128-element
activation groups before rounding to E4M3. All 248,320 short-fixture logits
then matched Torch exactly. At 2,055 tokens, top-1 still matched (ID 400).
Maximum error fell to 1.7548828125 and RMS to 0.289570, above the frozen
limits. Neither run used reference activations or expert selections.

In the same evidence directory, `bash run-fp8-trace.sh` captures the
short trace, `fp8-activation-quant-detail.log` records the encoding
comparison, and `bash run-rebased-arithmetic.sh` produces
`explicit-{67,2055}/reference/comparison.json`. The focused test log is
`../vllm-rebase-c605d5447.zYJI4y/focus.log`.

### Compressed-key precision in the independent evaluator

The installed Transformers indexer averages each group in FP32, converts
the mean back to the raw keys' BF16 dtype, then applies key normalization
and RoPE. The independent evaluator promoted the pooled keys to FP32 a
second time before normalization. On the 2,055-token FP8 fixture, the
first changed layer was sparse attention at layer 3. At position 2,052 the
evaluator selected a different four-token block, changing eight mask bits.
Removing the extra promotion matched the upstream indexer at all eight
tested boundary positions, with E4M3 storage modeled after RoPE.

Using the original saved captures and the frozen limits, independent Torch
then reproduced all 248,320 FP8 logits at both lengths. The 2,055-token row
has SHA-256 `afa827947fa4a98075d366a4e2b7d62233fa4c439422e66b9489cc0da6c05c05`.
This corrects the independent comparison reported immediately above. The
optimized FP8 profile on the rebuilt fork still failed, with maximum/RMS
errors of 2.930664/0.452250 at 67 and 2.359375/0.519852 at 2,055.
Its disk restarts passed at both lengths.

On `llm-60`, `vllm-bf16-native-precision.xljt0Q/indexer-audit.json` records
the official indexer comparison. In `vllm-reference-arithmetic.1xXvEg`,
`validate-native-fp8.sh` reevaluates the saved experimental captures and
records separate optimized results in `native-optimized-fp8-{67,2055}`.
Run `python -m pytest -q tools/pcc/test_torch_reference.py` for the small
regression fixture. It fails with the previous evaluator and passes with the
corrected key dtype.

## Public generation and expert matrix shapes

The `public` probe issues a normal `LLM.generate` request for the saved
token IDs. vLLM returns the complete vocabulary at each position with
`logprobs_mode="raw_logits"`. The probe verifies that every returned FP32
value matches the capture at its token ID, including the eight continuation
rows. Run it after `capture` using the same checkpoint directory and engine
options.

```bash
.venv/bin/python tools/pcc/probe.py public "$trial" --model "$model" \
    --engram disk --moe-backend triton --gdn-prefill-backend triton
```

On the unmodified model path at `e1ce19a14`, public generation matched all
nine rows and tokens of the optimized FP8 capture at both fixture lengths.
The command log is `vllm-reference-arithmetic.1xXvEg/test-stock-public.sh`.

In a BF16 model prototype based on `e1ce19a14` with rebuilt extensions,
the public request and disk probe agreed on all nine rows and greedy tokens
at both lengths. The frontier matched independent Torch at both lengths.
The prototype used PyTorch grouped matrix multiplication on vLLM's loaded
expert weights. GPU profiling showed that the installed Torch version
copied the per-expert row counts to the CPU during each grouped multiply.

A second prototype used vLLM's device-side Triton expert projections, with
the same explicit routing, nonlinearities and BF16 addition order. It passed
public generation versus capture and exact disk restore at both lengths,
but failed the independent comparison: maximum/RMS 2.875/0.535033 at
67 tokens and 2.59375/0.508632 at 2,055. Resolving expert arithmetic while
keeping routing on the GPU remains part of this check-in.

On `llm-60`, the grouped run is in `vllm-reference-arithmetic.1xXvEg`
(`generate-public.sh`, `group-prof.log` and `native-bf16-{67,2055}`).
The Triton run is in `vllm-device-experts.3nT0JT` (`test-device-experts.sh`
and `bf16-{67,2055}`). Each fixture has independent, restore and public
results in `reference/comparison.json`, `result.json` and `public.json`.

## Eager reference arithmetic through the public engine

The model option is `--additional-config '{"qwen4_reference_arithmetic":true}'`
at commit `2c233c349` on upstream `98c7ff973`. The GPU run used the
pre-rebase commit `085e4d14c`. The upstream change added the NUMA wrapper
to wheel packaging. SHA-256 verification matched the tested model and
checkpoint sources after the rebase.
The upstream engine loads the official weights, schedules the request and
samples its tokens. The model uses the native PLE lookup, sparse indexer,
cache allocation and cache writes. It computes the Qwen4 residual, GDN,
routed and shared expert, and sparse attention operations at the reference's
rounding boundaries. The FP8 profile stores the routed weights as E4M3,
rounds activation groups to E4M3 using FP32 scales, and evaluates the
dequantized expert projections in FP32. Both profiles use BF16 attention KV.

Per-expert row counts can change which cuBLAS multiplication runs and how
its output rounds. The eager profile selects each expert's unpadded matrix
shape on the GPU. Its two reusable graph trees serve every decoder layer.
The CUDA graphs retain their child captures and cuBLAS workspace streams
for the model's lifetime.

The measured scope is one eager text sequence, a single prefill, greedy
single-token decode, one Blackwell GPU and MTP off. FP8 uses GPU PLE and an
E4M3 indexer. BF16 uses disk-backed PLE and a BF16 indexer. Both use stable
QSA block ordering. The independent reference ran Transformers 5.24.1
and Torch 2.14.0+cu132, reading the original shards. Each comparison used
the previously frozen maximum error of 0.05 and RMS error of 0.005.

Independent Torch and vLLM produced identical bytes across all 248,320
FP32 logits for each measured frontier.

| Checkpoint | Prefix tokens | Max / RMS error | Restored prefix forwards | Exact new rows | Exact public rows |
| --- | ---: | ---: | ---: | ---: | ---: |
| BF16 | 67 | 0 / 0 | 0 | 8 | 9 |
| BF16 | 2,055 | 0 / 0 | 0 | 8 | 9 |
| FP8 | 67 | 0 / 0 | 0 | 8 | 9 |
| FP8 | 2,055 | 0 / 0 | 0 | 8 | 9 |

For each fixture, capture and reopen run in separate OS processes. The
public generation process uses ordinary `LLM.generate` with the prompt IDs
and raw logits. Its nine greedy token IDs and all nine full rows must match
the capture, including the stored frontier. On restore the first forward
consumes the new token at position 67 or 2,055.

Run the following against the pinned checkout on `llm-60` with its rebuilt
CUDA libraries. Use the same profile arguments for capture, reopen and
public generation.

```bash
export PYTHONPATH="$PWD/tools/pcc${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_USE_DEEP_GEMM_E8M0=0
trial=$(mktemp -d)
model=/mnt/fast_cache/models/Qwen4-35B-A3B-FP8
profile=(--model "$model" --engram gpu --indexer-dtype fp8
         --moe-backend triton --gdn-prefill-backend triton --reference-arithmetic)
.venv/bin/python tools/pcc/probe.py capture "$trial" "${profile[@]}" --tokens 2055
.venv/bin/python tools/pcc/torch_reference.py "$trial/state.safetensors" \
    --model "$model" --output "$trial/reference"
.venv/bin/python tools/pcc/probe.py reopen "$trial" "${profile[@]}"
.venv/bin/python tools/pcc/probe.py check "$trial"
.venv/bin/python tools/pcc/probe.py public "$trial" "${profile[@]}"
```

For BF16, use the official BF16 model directory, `--engram disk` and
`--indexer-dtype auto`. Replace `--tokens 2055` with `--tokens 67` for the
short fixture. The evidence directory on `llm-60` is
`/mnt/fast_cache/work/pcc-qwen4-integration/vllm-strict-public.5ENJb5`.
The four joined results are in `qualification-summary.json`.
Its `verified-source.log`, `strict-source.commit` and `verified-native.json`
identify the Python code and rebuilt native extensions. Each fixture has
`reference/comparison.json`, `result.json` and `public.json`. Two focused
GPU tests reproduced every row count from zero through 67 after releasing
the allocator cache. The measured BF16 expert and GDN prefill operations
showed no device-to-host copy or host synchronization in `hot-path-profile.log`.

The public eager profile also generated 512 tokens from “The capital of
France is” for each checkpoint. Separate four-token requests returned
“ Paris. The capital” and matched the first four tokens of the longer
requests. The outputs and timings are in `{fp8,bf16}-public-text.json`.
A fresh worker using optimized arithmetic refused the eager FP8 disk
checkpoint before restoring its pages. The error and exit-status audit are
in `mismatch.log` and `mismatch-exit-status`.

## Independent cached BF16 continuation at 2,055 tokens

The official BF16 checkpoint ran with BF16 attention and indexer KV,
disk-backed lexical lookup, reference arithmetic and MTP off. vLLM and
Torch both consumed the original 2,055-token fixture followed by IDs
400, 493, 5, 123 and 123 in individual forwards. Both started from an
identical full-vocabulary row. At the first decode step, layer zero had
identical input and convolution state, while its FP32 GDN recurrent state
differed by up to 0.0000001192. At layer two, 17 BF16 GDN output values
changed on identical input, with maximum difference 0.0009765625.

vLLM computed the prediction and readout using batched matrix-vector
products on value-by-key state. A GPU control transposed the state
to contiguous key-by-value layout and used the independent decoder's
elementwise product and key-axis sum. The table compares complete
248,320-logit rows after each consumed position.

| Position | Original maximum / RMS | Changed reduction maximum / RMS |
| ---: | ---: | ---: |
| 2,055 | 0 / 0 | 0 / 0 |
| 2,056 | 1.71875 / 0.334886 | 0 / 0 |
| 2,057 | 2.46875 / 0.442078 | 0 / 0 |
| 2,058 | 2.56250 / 0.453692 | 0 / 0 |
| 2,059 | 2.25000 / 0.347821 | 0 / 0 |
| 2,060 | 2.44922 / 0.473852 | 0 / 0 |

Across the prefill and five decoded positions, all 486 sampled module
boundaries had identical final-position input and output, including all
40 layers. On `llm-60`, `bash diagnose.sh` repeats either capture in
the receipt's `control_directory` or `candidate_directory`. Both used
the source at `cc91a59dd`. Each independent row and both native sequences were read
back from their saved tensors. This comparison covers incremental BF16
arithmetic. The compiled FP8 profile is evaluated separately in check-in 04.
[Measured tensors, diagnostic source hashes and all six rows](https://github.com/CC-David-CC/Private_Context_COW/blob/qwen4-35b-a3b-integration/experimental/branching_context/evidence/runs/qwen4-vllm-bf16-cached-gdn-reduction-20261205.json)

Select `--reference-gdn-sum` with the reference text service or pass
`reference_gdn_sum=True` to `PCCBackend` to use the measured key-axis
reduction during cached decode. The worker binds
`gdn_decode_reduction=torch-key-axis-sum-v1` to its checkpoint profile.
The raw numerical probe accepts the flag with `--reference-arithmetic`.

On the integrated engine at `6758fe9cf`, both 67- and 2,055-token
prefills matched independent Torch exactly. In fresh processes both
checkpoints reopened with zero prefix forwards. The saved rows, all eight
following rows and all nine greedy IDs matched standalone vLLM generation.
At 2,055 tokens, the five cached decode rows also matched the independently
saved full-vocabulary rows above byte for byte. On `llm-60`, the
`vllm-bf16-gdn-release.GDI3F4` directory contains `release.sh` and
`verify.py`, which reads the raw checkpoints and continuation tensors.
[Runtime profile and full-row readback](https://github.com/CC-David-CC/Private_Context_COW/blob/qwen4-35b-a3b-integration/experimental/branching_context/evidence/runs/qwen4-vllm-bf16-gdn-sum-recovery-20261205.json)
