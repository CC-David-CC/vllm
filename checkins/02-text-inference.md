# 02 Text inference

Status pending. The independent BF16 numerical gate failed.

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
extensions. The independent FP8 comparisons and the full fork build
qualification remain pending. The BF16 comparison is in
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
