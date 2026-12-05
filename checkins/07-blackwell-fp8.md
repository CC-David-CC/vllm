# 07 Blackwell FP8 execution and cache formats

Qualification is in progress on the RTX PRO 6000 in `llm-60`. The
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
