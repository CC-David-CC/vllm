# 07 Blackwell FP8 execution and cache formats

Check-in 07 passed on the RTX PRO 6000 in `llm-60`. The
official FP8 checkpoint uses E4M3 expert weights, 128-by-128 weight
blocks, FP32 block scales and dynamic activation quantization. The
reference engine uses BF16 dense projections, GPU lexical embeddings,
stable QSA block selection, and synchronous scheduling for MTP.

## Numerical comparisons

Four arms use the same model, token IDs, expert arithmetic and GPU.

| Attention K/V | Sparse indexer | Comparison |
| --- | --- | --- |
| BF16 | BF16 | FP8 weight execution with both caches in BF16 |
| BF16 | E4M3 | Change indexer precision |
| NVFP4 | BF16 | Change attention-cache precision |
| NVFP4 | E4M3 | Use both compressed caches |

Each arm consumes both the 67- and 2,055-token fixtures. Independent
Torch rounds indexer keys and post-rotary attention K/V according to
the selected formats. The limits from check-in 02 apply to the full
248,320-logit row. All entries must be finite, the top token must agree,
maximum absolute error must be at most 0.05 and RMS at most 0.005.

Each capture also reopens in a fresh worker with zero prefix forwards
and compares eight continuation IDs and full rows byte for byte. Public
generation checks the original frontier and all eight subsequent rows.
For the combined NVFP4/E4M3 profile, depth three is checked against depth
zero and a separate disk round trip captures the native proposer state
after rejection.

Commit `e13b51182b71d9832922ee9f62aeee8a05be0aa2` reads the
checkpoint's native packed QSA rows with vLLM's existing NVFP4
dequantizer. Each K or V head contains E2M1 data followed by one E4M3
scale per 16 values. Reference attention consumes those expanded BF16
values. The CPU control checked both nibbles, all 16 codes including
signed zero, distinct K and V rows, two heads and distinct group scales.

The run directory is
`/mnt/fast_cache/work/pcc-qwen4-integration/vllm-reference-cache-formats.CRxIu4`.
The source audit matched 3,853 vLLM and 451 PCC blobs. The executable
scripts below create fresh output directories.

```bash
bash quality.sh
bash speed.sh
```

## Serving measurement

Timing starts after all four accuracy arms pass. The single-client
and four-client measurements use the authenticated PCC streaming API,
a resident prompt, greedy sampling and a 512-token cap. Five prompts
rotate across clients. Each concurrency level gets a warmup and five
measured trials at MTP depths zero and three.

Per-stream measurements include token count, time to first token,
decode rate from the first to the last token, and latency through the
durable receipt. The aggregate rate includes queueing and publication,
from the earliest request start to the latest receipt. All completed
streams for a given prompt must reproduce the same token digest and
terminal logit row at both depths and both concurrency levels.

## First GPU matrix

Six of eight cases matched independent Torch byte for byte. The error
limits remained 0.05 maximum and 0.005 RMS. Each cell below compares the
captured FP32 row with Torch using the same declared cache precision.

| Attention K/V | Sparse indexer | 67 positions max / RMS | 2,055 positions max / RMS |
| --- | --- | ---: | ---: |
| BF16 | BF16 | 0 / 0 | 0.28125 / 0.0582203 |
| BF16 | E4M3 | 0 / 0 | 0 / 0 |
| NVFP4 | BF16 | 0 / 0 | 0 / 0 |
| NVFP4 | E4M3 | 0 / 0 | 2.0703125 / 0.2665894 |

The six passing cases also reproduced the first row and eight
continuation rows through public generation and fresh-process disk
restore, with zero prefix forwards. On the combined 67-token case,
public depth three matched depth zero, and its fresh worker resumed
after a draft rejection at position 70 and matched through position 75.
The failing medium cases stopped at the independent comparison. Their
top five token IDs agreed in order in both cases.

Changing the attention cache from BF16 to NVFP4 at 67 tokens changed
246,584 of 248,320 vLLM logits, with maximum 2.6953125 and RMS 0.49669.
The two cache formats each matched their own independent reference
exactly. Changing the indexer precision there left the whole row
identical. The 2,055-token prompt crosses the 2,048-token sparse
selection budget.

Five focused tests passed, including the CUDA packed-page reader test.
The matrix exited 1 and the serving timing gate stayed closed.
[Raw row hashes, measured errors and restart counters](https://github.com/CC-David-CC/Private_Context_COW/blob/qwen4-35b-a3b-integration/experimental/branching_context/evidence/runs/qwen4-vllm-blackwell-cache-matrix-20261205.json)

## Text indexer rotary rounding

The first changed attention output on NVFP4/E4M3 was at layer 7,
position 2,053. With 513 complete groups competing for 512 slots,
vLLM excluded four-token group 264 and Torch excluded group 165.
On BF16/BF16 the first changed attention output was at layer 23,
position 2,052. vLLM excluded group 266 and Torch excluded group 277.
The main attention inputs and stored K/V were byte-identical at each
of those layers. Applying Torch's mask to vLLM's operands reproduced
the complete Torch attention output exactly in both cases. Across all
ten NVFP4 layers, vLLM's packer and reader also reproduced the
independently rounded K/V on identical input values.

The indexer's query and key values already differed before the dot
products. Recomputing the rankings in FP64 from each engine's operands
reproduced its excluded group in both cases. Commit
`00e2991b60df9c56d7705703d7b6a15ba4d89f76` uses the existing reference
rotary implementation for the text indexer and records its precision in
the disk profile. The earlier fused operation rounded the rotary terms
differently. Using the reference operations gives each product its BF16
rounding before addition.

| 2,055-token prefill | Original max / RMS | Changed text rotation max / RMS |
| --- | ---: | ---: |
| BF16 attention KV, BF16 indexer | 0.28125 / 0.0582203 | 0 / 0 |
| NVFP4 attention KV, E4M3 indexer | 2.0703125 / 0.2665894 | 0 / 0 |

Both new workers matched the archived independent Torch SHA-256 across
all 248,320 logits. The following matrix covers disk restart and public
generation on the corrected engine. The compiled DeepGEMM profile uses a separate path.
[QSA operands, excluded groups and corrected full-row hashes](https://github.com/CC-David-CC/Private_Context_COW/blob/qwen4-35b-a3b-integration/experimental/branching_context/evidence/runs/qwen4-vllm-text-indexer-rope-20261205.json)

## Corrected GPU matrix

All eight cases passed on `llm-60` at
`00e2991b60df9c56d7705703d7b6a15ba4d89f76`. The integration commits
`ac2582ce6` and `78cb81a04` carry the same engine and numerical probe.
The source audit verified 3,853 vLLM and 451 PCC files.

| Attention K/V | Sparse indexer | 67 positions max / RMS | 2,055 positions max / RMS |
| --- | --- | ---: | ---: |
| BF16 | BF16 | 0 / 0 | 0 / 0 |
| BF16 | E4M3 | 0 / 0 | 0 / 0 |
| NVFP4 | BF16 | 0 / 0 | 0 / 0 |
| NVFP4 | E4M3 | 0 / 0 | 0 / 0 |

Each entry compares all 248,320 logits with independent Torch at the same
precision. In every case a fresh worker performed zero prefix forwards,
reproduced the frontier and eight continuation rows byte for byte, and
matched the public scheduler's greedy IDs and full rows. With NVFP4 KV and
an E4M3 indexer, public depth three matched depth zero. The fresh MTP workers
reopened after a rejected draft at positions 70 and 2,060 and matched through
positions 75 and 2,063. Check-in 04 measures the compiled DeepGEMM profile.

In `/mnt/fast_cache/work/pcc-qwen4-integration/vllm-text-indexer-rope.7SZjDM`,
`bash quality.sh` ran the eight GPU cases and `python3 verify-rows.py`
rechecked the safetensors payloads, hashes, worker IDs and forward positions.
[Full GPU receipts and cache-precision comparisons](https://github.com/CC-David-CC/Private_Context_COW/blob/qwen4-35b-a3b-integration/experimental/branching_context/evidence/runs/qwen4-vllm-blackwell-corrected-matrix-20261205.json)

## Qualified serving results

On the official FP8 checkpoint with FP32 block scales, NVFP4 attention KV
and the E4M3 indexer, the authenticated service at `a367f73f1` produced
the same token sequence and terminal FP32 row for each of the five prompts
at both MTP depths and both client counts. The source audit matched 3,853
vLLM and 451 PCC files (PCC `470682949`). The earlier benchmark received
an HTTP error before timing when it used the namespaced fork contract for
a raw token history. This run used the token-history fork contract.

| MTP depth | Clients | Median stream decode (tok/s) | Median time to first token (ms) | Median stream latency to durable receipt (s) | Median aggregate through receipt (tok/s) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1 | 27.86 | 65.28 | 18.91 | 23.64 |
| 0 | 4 | 31.04 | 18,788.95 | 29.15 | 29.66 |
| 3 | 1 | 15.82 | 168.25 | 33.49 | 15.04 |
| 3 | 4 | 15.83 | 33,396.80 | 55.67 | 14.98 |

There were five measured trials per configuration after warmup. At each
depth the single-client runs generated 1,668 tokens and the four-client
runs generated 6,672. The worker admitted one active generation at a time.
Four-client time to first token includes that queue. Depth three accepted
908 of 2,271 proposed tokens with one client and 3,632 of 9,084 with four
(40.0% in each case). MTP reduced throughput here. The single-stream
100 tok/s performance target remains open.

In `/mnt/fast_cache/work/pcc-qwen4-integration/vllm-blackwell-http-timing.7HyvEg`,
`bash measure.sh` executed the benchmark. `python3 verify-timings.py`
recomputed timing from delivery timestamps and verified all 60 completed
streams, including ten warmups. It checked the durable token IDs, sealed
payload digests, model and execution identities, and terminal rows of
248,320 FP32 logits. The work counters recorded one full-row export in
57 requests and two in three four-client depth-three requests. The counters
include source image loading as well as generation.
[Serving receipts, work counters and timing measurements](https://github.com/CC-David-CC/Private_Context_COW/blob/qwen4-35b-a3b-integration/experimental/branching_context/evidence/runs/qwen4-vllm-blackwell-qualified-serving-20261205.json)

The same corrected text rotation passed the independent BF16-weight
frontiers at 67 and 2,055 tokens with zero maximum and RMS error.
Cold workers consumed zero prefix tokens, and the public depth-zero and
depth-three paths reproduced all nine corrected rows at each length.
Compared with the archived engine, the row five tokens after the longer
prefix changed by 0.0625 maximum and 0.009834 RMS across 154,167 logits.
All nine greedy IDs and the other eight rows agreed. The 67-token records
agreed throughout.

A separate independent Transformers run consumed the 2,055-token prefix and
five subsequent single tokens with a live cache. At position 2,060 both BF16
workers chose Torch's top ID 88. The corrected row differed from Torch by
2.44921875 maximum and 0.473852 RMS. The previous row differed by
2.44921875 maximum and 0.473741 RMS. Independent BF16 decode agreement at
this position is open. In `vllm-chunked-torch-oracle.YkVE1d` on the same
host, `bash env.sh compare.py bf16-decode` runs the scheduled reference and
`bash env.sh bf16-row-check.py` compares both archived engine rows.
[BF16 regression, old and new row hashes and independent prefill scores](https://github.com/CC-David-CC/Private_Context_COW/blob/qwen4-35b-a3b-integration/experimental/branching_context/evidence/runs/qwen4-vllm-bf16-text-rope-regression-20261205.json)
