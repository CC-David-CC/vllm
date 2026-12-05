# 08 Million-position retrieval and four agents

The first bounded-prefill pilot failed the 2,055-token independent logit
test. The million-position retrieval, its cold restart and the real
four-client sharing run remain open on the vLLM backend.

## Bounded prefill

vLLM at `45011916ef8139133e6bc46d04e4e1f04fe1a058` and PCC at
`4706829492b722eb997a96f8d47ba65670b87929` ran on the RTX PRO 6000
in `llm-60`. The official FP8 checkpoint used GPU lexical embeddings,
reference expert arithmetic, BF16 attention KV and E4M3 indexer KV.
The context capacity was 4,096 and the maximum prefill batch was 1,024.
Independent Torch consumed the complete prompt using the same cache
precision. The full-row limits were 0.05 maximum and 0.005 RMS.

| Prompt tokens | Actual prefill batch sizes | Max error | RMS error | Prefix forwards on cold restore |
| ---: | --- | ---: | ---: | ---: |
| 67 | 67 | 0 | 0 | 0 |
| 2,055 | 1,024 + 1,024 + 7 | 2.421875 | 0.45590276 | 0 |

Both workers chose the same first token as Torch. A new GPU worker
reopened each snapshot, reproduced eight continuation IDs and matched
the complete terminal row. At 2,055 tokens the prefill had already
produced a different row before the save. On disk, all six logical
cache groups had differing bytes between the split and single-batch
runs. At 67 tokens those groups matched byte for byte.

In `/mnt/fast_cache/work/pcc-qwen4-integration/vllm-bounded-prefill.yroS0u`,
`bash pilot.sh` runs capture and cold reopen. The independent result is
`torch_pass` in each `fp8/capture-*.json` file. The separate
`fp8/reopen-*.json` files record prefix work and terminal hashes.

## Earliest measured partition differences

At the same 4,096-token capacity, two new workers reproduced the
original independent row in one batch and the failing pilot row in
three batches. In layer 0, the input to GDN already differed at
position 9, before the first 1,024-token batch boundary. Maximum
input difference was 0.0078125 and RMS was 0.00005855 across the
2,055 rows. In that layer, 76 positions chose different expert sets,
starting at position 50. This places a numerical difference before
the first sparse-attention layer, without any checkpoint restore.
The trace used the real model inputs, outputs and routed IDs in
`vllm-chunk-layer-trace.OwVPxH/trace.sh` on the same host.

The isolated layer-zero residual mixer reproduced both workers' saved GDN
inputs byte for byte. Its normalized embeddings were identical. The first
different tensor was the BF16 output of the mixer's down projection.
Partitioning the same rows into 1,024, 1,024 and seven altered 187 entries
there, with maximum absolute difference 0.125. After the gate and residual
mixing, 746 entries passed to the GDN differed, with maximum 0.0078125.
Padding the three matrix multiplications to the original 2,055-row shape
matched every measured value including the injection weights. Padding to
4,096 rows matched the mixed state but changed 747 injection values.
This single-layer control does not qualify padded long-context inference.
On `llm-60`, `vllm-chunk-mixer-shape.EuVROW/mixer.sh` writes
`mixer-results.json` from the original weight tensors and native traces.

## Full-length and four-client fixtures

The retrieval driver reads the original Strata prompt of 1,048,064
token IDs. The prompt file SHA-256 is
`52d9418a536bcc1d54b96837f16fddd5534839fc31d84881a30846ef30026d28`.
The gate requires 512 generated positions, three label/value retrievals,
capacity refusal for the next position and a fresh-process replay from
the saved prefix with exact prefix and terminal rows, identical generated
IDs and zero repeated prefix forwards.

The independent four-client fixture uses 16,384 tokens with SHA-256
`f847a523eb0dc7b348b4a114caf96a970b29d05bd996243ee493a40a17591cd4`.
Its driver starts four simultaneous authenticated branches, checks their
retrieved answers, reads physical allocation ownership, and records GPU
memory, time to first token, request latency and actual prefix work.
The drivers are in `tools/pcc/long_context_probe.py` and
`tools/pcc/shared_agents_probe.py`.
