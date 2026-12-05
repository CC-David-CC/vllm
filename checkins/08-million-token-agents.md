# 08 Million-position retrieval and four agents

The official FP8 model passed million-position retrieval and fresh-process
disk recovery on `llm-60`. Four authenticated branches separately retrieved
their assigned answers from one physically shared 16,384-token prefix with
zero prefix replay.

Independent Torch matched the 3,584-token retrieval prefill. On that
pilot the grouped vLLM profile exceeded the full-logit limits on the
first cached decode step and all 39 subsequent measured steps. A separate
dense-attention profile with Torch's GDN reduction order matched every
logit at all 41 measured positions and after a fresh-process restore.

## Full-length disk recovery

On one RTX PRO 6000 Blackwell, vLLM `54466e688` and PCC `daeaf47da`
used FP32 expert block scales, NVFP4 attention KV, an E4M3 indexer,
grouped reference attention and MTP off. Worker 1697425 consumed
1,048,064 prompt tokens in 256 batches, ending 512 tokens into a
2,112-token attention page. It saved the branch, generated 512 tokens
and refused the next position. The visible answer gave Orchard 6839,
Cape 7413 and Basin 2951. They occurred separately near the beginning,
middle and end of the prompt.

| Operation | Elapsed seconds | Result |
| --- | ---: | --- |
| Prefill | 9,648.22 | 1,048,064 input forwards |
| Publish checkpoint | 15.97 | 6,491,719,016 bytes |
| Generate from the resident prefix | 132.30 | 512 tokens, 3.87 tokens/s |
| Restore in fresh worker 1815820 after engine startup | 9.21 | 0 prefix forwards |
| Generate from the restored prefix | 103.69 | Same 512 tokens, 4.94 tokens/s |

Both workers returned identical SHA-256 digests for the complete
248,320-logit rows at the saved and terminal positions. The independent
verifier checked the entire stored token history, native tensor digests
and controller state. The saved controller selected the original first
token from the stored row. Applying the 512 committed IDs reproduced
the terminal controller and snapshot.

After capture, file-specific eviction left zero checkpoint pages resident
in the Linux file cache. The fresh PCC process
opened the recorded inode and was charged 6,491,721,728 bytes of storage
reads across the file open and close. A separate direct read from NVMe
also reproduced the full payload and frontier hashes. The original and
restored runs used the same execution profile. Independent Torch
comparisons on this profile cover the shorter fixtures below.

The last 261,632 input positions took 4,181.90 s, or 62.56 tokens/s.
Native PCC on the same input IDs with FP16 attention KV took 2,394.93 s
in its recorded forwards, or 109.24 tokens/s. During that vLLM interval
159 machine-wide samples recorded 87,711–97,303 MiB of GPU memory in use
and at least 34,333 MiB of available host RAM.

On `llm-60`, the million stage of `vllm-balanced-million.Dpd56p/run.sh`
invokes `tools/pcc/long_context_probe.py capture` and `reopen`.
`vllm-cold-file-watch.S1ShUf/observe-full.sh` observed the actual file
read. The receipt includes the full commands, profile, process identities,
row and payload digests, and separate four-client timings.
[Million-position GPU, disk and agent receipts](https://github.com/CC-David-CC/Private_Context_COW/blob/qwen4-35b-a3b-integration/experimental/branching_context/evidence/runs/qwen4-vllm-million-context-cold-nvme-20261205.json)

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

Padding the projections in every residual mixer to 2,055 rows did not
recover the single-batch result. The complete partitioned prefill gave
2.5 maximum and 0.500349 RMS error. The fresh worker matched that saved
row and its continuation with zero repeated prefix forwards. The full
control and restore are in `vllm-bounded-residual-replay.avJnmg`.

## Independent cached Torch execution

Commit `b1d3c1dcb` ran the Hugging Face decoder with a live cache at each
layer and the same three input batches as the vLLM worker. Four focused
tests passed, including a cached indexer crossing partial and complete
four-token groups. The 67- and 2,055-token single-batch controls matched
the original Torch and vLLM row hashes. With batches of 1,024, 1,024 and
seven, vLLM and Torch both chose ID 400. Across all 248,320 logits, maximum
absolute error was 0.515625 and RMS was 0.109009. Matching the batch
schedule reduces the discrepancy from 2.421875 and 0.455903 against
single-batch Torch. Both comparisons exceed the frozen limits.

In `vllm-chunked-torch-oracle.YkVE1d` on `llm-60`, `bash run.sh`
runs the controls and saves the complete independent FP32 rows. The
vLLM chunked row SHA-256 begins `d2e588d7852e`, the corresponding
scheduled Torch row begins `547671aca3a3`, and single-batch Torch
begins `afa827947fa4`. The cache state and model output on the
million-position fixture still require qualification.

The reference path with corrected text-indexer rotary rounding at
`5484dc1c8` reproduced the scheduled Torch rows at both lengths byte for
byte. For 2,055 positions, both row hashes begin `547671aca3a3`. The
independent single-batch row still differed by 2.578125 maximum and
0.466539 RMS. A fresh worker reopened both exact scheduled frontiers
with zero repeated prefix forwards and reproduced eight continuation IDs
and the full terminal rows. The staged GPU command was
`bash repeat-corrected-chunks.sh` in `vllm-qualified-long-agents.4MVj1y`.
[Verified rows for both batch schedules](https://github.com/CC-David-CC/Private_Context_COW/blob/qwen4-35b-a3b-integration/experimental/branching_context/evidence/runs/qwen4-vllm-matched-chunk-prefill-20261205.json)

## Million-position allocation

Fresh MTP-off workers opened the official FP8 model with native capacity
1,048,576, an E4M3 indexer and a maximum prefill batch of 4,096. They read
the canonical prompt digest and reported the allocator's actual group
geometry with zero model forwards.

| Attention cache | Available pool blocks | Blocks for one full request | Estimated checkpoint slabs (GiB) | GPU pool (GiB) |
| --- | ---: | ---: | ---: | ---: |
| BF16 | 1,237 | 969 | 20.42 | 26.09 |
| NVFP4 | 2,183 | 505 | 6.04 | 26.12 |

Both profiles had sufficient cache blocks for one request. The estimate
covers native slabs. Attention scratch space, serialization and retrieval
are separate measurements. In `vllm-qualified-long-agents.4MVj1y` on
`llm-60`, `tools/pcc/long_context_probe.py capacity` generated both
`capacity-*/capacity.json` receipts. The working sources were vLLM
`5484dc1c8` and PCC `1d76b11c8`.

## Native attention control

A separate experiment at `7eac3e9e4` kept the reference projections,
text rotation, indexer selection and expert arithmetic. It ran vLLM's
native sparse attention using BF16 KV and its native CAKE attention
using NVFP4 KV. All six prefill comparisons exceeded the frozen
full-logit limits.

| Prompt tokens | BF16 KV max / RMS | NVFP4 KV max / RMS |
| ---: | ---: | ---: |
| 67 | 1.875 / 0.362383 | 2.652344 / 0.490891 |
| 2,055 | 2.40625 / 0.335748 | 2.671875 / 0.560820 |
| 4,099 | 3.160156 / 0.495835 | 3.359375 / 0.663766 |

The first launch stopped during IPC initialization. Repeating with a
short Unix socket path started all six workers. In
`vllm-native-qsa-reference.1FJ2s1`, `bash retry-sparse.sh` recorded
the captures and `reference/comparison.json` for each case. The
million-token run using these kernels remains unqualified.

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

## Measured four-agent sharing

On the official FP8 model with NVFP4 KV and an E4M3 indexer, four
authenticated clients forked concurrently from a 16,384-token root. The
worker consumed it once in 49.03 s. Each branch appended 16 prompt tokens
and produced 64 output tokens. All four answers passed retrieval. The
forward counter advanced from 16,384 to 16,704, exactly the four suffixes
and outputs. The root stayed at 16,384. All five checkpoint payloads and
their stored full rows passed a separate readback and SHA-256 check.

| Branch | Time to first token (s) | Request latency (s) |
| --- | ---: | ---: |
| Orchard | 16.128 | 19.103 |
| Cape | 1.774 | 8.575 |
| Basin | 12.598 | 15.626 |
| Copper | 9.081 | 12.092 |

Together the clients generated 13.40 tokens/s. The five live snapshots
occupied 667,729,920 physical bytes. All five shared 89,886,720 bytes,
and each also owned 115,568,640 private bytes. GPU memory after the root
and after the last client was 88,909 MiB. The tested revisions were
`5484dc1c8` and PCC `1d76b11c8`. On `llm-60`, the agent stage of
`vllm-qualified-long-agents.4MVj1y/qualify-long.sh` runs
`tools/pcc/shared_agents_probe.py`.
[Per-client timings, page accounting and durable hashes](https://github.com/CC-David-CC/Private_Context_COW/blob/qwen4-35b-a3b-integration/experimental/branching_context/evidence/runs/qwen4-vllm-four-agent-sharing-20261205.json)

## 4,096-position retrieval and fresh restart

The first pilot stopped after prefill because the native sampling API
accepted at most 1,024 explicitly allowed IDs. Excluding two end tokens
required 248,318 IDs. At `8ced906c0`, persistent turns use vLLM's native
sampling bitmask for large allowed sets. The GPU controls at depths zero
and three exercised masks permitting 248,317 and 124,158 IDs. Every arm
matched the existing serial controller for six IDs, controller state and
the complete terminal logits. The first test driver used the wrong
serial-result field and was corrected before these comparisons.
[Token-mask controls](https://github.com/CC-David-CC/Private_Context_COW/blob/qwen4-35b-a3b-integration/experimental/branching_context/evidence/runs/qwen4-vllm-static-token-masks-20261205.json)

The pilot used NVFP4 attention KV, E4M3 indexer KV, MTP off and PCC at
`9af58f26b`. It consumed 3,584 positions in 12.22 s and saved
130,443,176 bytes in 0.340 s. A separate worker reopened the checkpoint
in 0.247 s with zero prefix forwards. Each worker committed 512 tokens,
retrieved all three requested codes and refused position 4,097. The saved
and terminal rows matched across workers, as did all 512 output IDs.
On `llm-60`, run `tools/pcc/long_context_probe.py` in `capture` and
`reopen` modes with `--capacity 4096 --prefill-chunk 4096
--kv-cache-dtype nvfp4` and the same prefix file. The raw receipts are
in `vllm-long-mask.5gxff2/retrieval`.
[Verified payload, full rows and continuation](https://github.com/CC-David-CC/Private_Context_COW/blob/qwen4-35b-a3b-integration/experimental/branching_context/evidence/runs/qwen4-vllm-4096-retrieval-restart-20261205.json)

## Bounded attention at 4,099 positions

The long-context kernel reads one physical KV head at a time and shares
it across its query heads. It reproduced eight recorded attention outputs
on the 2,055-token fixture. On new full-model runs, BF16 and NVFP4 KV
both matched independent Torch at 67 and 2,055 positions. Fresh workers
restored each frontier with zero prefix forwards and matched public
generation for the following eight steps.

At 4,099 positions, chunking attention into 2,046, 2,046 and seven query
rows, all against the full available keys, exceeded the frozen limits.
An instrumented run hashed each input and output row in every decoder
layer. The first measured difference in the NVFP4 run was a single
attention output at zero-based position 4,097 in layer three. All 4,099
input rows and selected group sets at that layer matched independent Torch.

A replay divided the same query rows into 1,367, 1,367 and 1,365.
It used the same keys, scoring operations, memory cap and weights.
Both complete prefill rows then matched independent Torch.

| Attention KV | Original maximum / RMS | Balanced maximum / RMS |
| --- | ---: | ---: |
| NVFP4 | 2.542480 / 0.464923 | 0 / 0 |
| BF16 | 3.609375 / 0.649249 | 0 / 0 |

The controls used official FP8 weights, the E4M3 indexer, MTP off and
the engine at `cc91a59dd`. On `llm-60`, `bash run.sh` in the receipt's
`controls_directory` repeats the two captures. `python3 verify.py` reads
both native and both independent Torch tensors. The integrated long
kernel at `ceaf01dd2` binds the query partition to its execution identity.
[GPU results, trace and full-row digests](https://github.com/CC-David-CC/Private_Context_COW/blob/qwen4-35b-a3b-integration/experimental/branching_context/evidence/runs/qwen4-vllm-fp8-balanced-attention-4099-20261205.json)

## Fresh-process recovery with balanced attention

At `54466e688`, all four single-batch prompts below matched independent
Torch across all 248,320 logits. Each new GPU worker reopened the saved
row with zero prefix forwards. Its eight subsequent rows and generated
IDs matched both the original process and a separate ordinary vLLM
generation. The readback verified each raw checkpoint and hashed the
stored rows from capture and restart.

| FP8 weight checkpoint, E4M3 indexer | Prompt tokens | Maximum error | RMS error | Matching public rows |
| --- | ---: | ---: | ---: | ---: |
| NVFP4 attention KV | 67 | 0 | 0 | 9 |
| NVFP4 attention KV | 2,055 | 0 | 0 | 9 |
| NVFP4 attention KV | 4,099 | 0 | 0 | 9 |
| BF16 attention KV | 4,099 | 0 | 0 | 9 |

The worker used FP32 expert scales, MTP off and
`--reference-arithmetic --reference-grouped-qsa`. On `llm-60`, the
`qualify` calls in `vllm-balanced-million.Dpd56p/run.sh` run capture,
independent Torch, reopen and public generation. The receipt includes the
commands, workers and vocabulary row hashes for each case.
[Verified public and fresh-process rows](https://github.com/CC-David-CC/Private_Context_COW/blob/qwen4-35b-a3b-integration/experimental/branching_context/evidence/runs/qwen4-vllm-balanced-qsa-public-recovery-20261205.json)

## Matched 4,096-token batches and retrieval pilot

The PCC worker consumed the 4,099-token numerical fixture in two
batches, 4,096 and three. Independent cached Torch used the same two
batches. All 248,320 logits matched exactly. A fresh PCC worker restored
with zero prefix forwards and reproduced eight generated IDs and the
terminal row. Using a single batch in both engines also gave exact
agreement. Comparing Torch's two batch schedules with each other gave
3.041016 maximum absolute error and 0.581953 RMS, with the same top
token, ID 46135.

On the separate retrieval fixture, the balanced worker consumed 3,584
positions in 12.28 s and saved 130,443,224 bytes in 0.337 s. A fresh
process restored in 0.246 s with zero prefix forwards, generated the
same 512 IDs, matched the terminal row and refused position 4,097.
All three codes appeared in the visible answer.

The dense and grouped pilots had the same starting row and first 40
outputs. For output 41 dense attention chose ID 18985 and grouped
attention chose ID 8129. Both versions of the grouped kernel generated
identical 512-token sequences. Cross-process recovery was exact within
each profile.

Independent Torch consumed that same 3,584-token prefill and the first
40 generated IDs one at a time. Its next choice at output 41 was 8129
with a 0.375-logit lead over 18985. The complete vocabulary row still
exceeded the frozen limits in both vLLM attention modes. The grouped
worker had 2.3125 maximum and 0.286472 RMS error. Dense had 1.78125
maximum and 0.278693 RMS. The prefill was byte-exact in both. At the
first cached step grouped already had 2.296875 maximum and 0.396895 RMS
error, and dense had 3.453125 maximum and 0.581599 RMS. All 40 comparisons
used matching token histories. The million-position run above verifies
retrieval and restart under its recorded grouped profile.
[All 41 full-row comparisons and commands](https://github.com/CC-David-CC/Private_Context_COW/blob/qwen4-35b-a3b-integration/experimental/branching_context/evidence/runs/qwen4-vllm-fp8-cached-retrieval-step-41-20261205.json)

The same two attention paths were also tested with the explicit sum
reduction in the GDN recurrent decode step. The table compares the
3,584-token prefill and 40 successive one-token forwards against Torch.
Each engine consumed the same history. Each row contains 248,320 logits.

| Attention | GDN reduction | Byte-exact rows | First cached step over limits | Final maximum / RMS error |
| --- | --- | ---: | ---: | ---: |
| Dense | Batched matmul | 1/41 | 1 | 1.78125 / 0.27869 |
| Grouped | Batched matmul | 1/41 | 1 | 2.31250 / 0.28647 |
| Grouped | Explicit sum | 6/41 | 6 | 1.36328 / 0.22957 |
| Dense | Explicit sum | 41/41 | None | 0 / 0 |

The fixed-token control reproduced every row from the original grouped
run. All three new runs also chose the 40 fixed IDs when scored over the
eligible vocabulary. At position 3,624, two fresh workers reopened the
grouped/sum and dense/sum checkpoints with zero prefix forwards. Each
reproduced its original full row. The dense/sum row also matched Torch.
The receipt records the separate profile and payload hashes for each.
[Compared tensors, restore receipts and commands](https://github.com/CC-David-CC/Private_Context_COW/blob/qwen4-35b-a3b-integration/experimental/branching_context/evidence/runs/qwen4-vllm-fp8-cached-gdn-sum-20261205.json)

On the grouped/sum profile, two diagnostic workers reproduced all seven
original vocabulary rows from prefill through cached step six. Independent
Torch hooks measured the last-token input and output at 81 modules per
position. The first detectable module difference appeared at cached step
two in attention layer 11, while the output vocabulary still matched.
At step six the first differing module was attention layer 35, where five
output values changed by at most 0.00048828125. The vocabulary difference
at that position reached 0.125 maximum and 0.024761 RMS.

On four observed layer/step pairs, grouped and dense execution produced
identical attention scores and softmax probabilities from the same live
queries, keys, values and mask. Multiplying the probabilities by the
cached values in head groups reproduced the small attention-output
differences. Using the dense batch of heads for that multiplication
reproduced the dense projected attention output on all four pairs,
including when it used the grouped path's probabilities.
[Per-layer traces, operand controls and commands](https://github.com/CC-David-CC/Private_Context_COW/blob/qwen4-35b-a3b-integration/experimental/branching_context/evidence/runs/qwen4-vllm-fp8-grouped-cached-value-product-20261205.json)

The dense/sum profile then generated a 512-token greedy continuation with
248,318 eligible IDs. Worker 1838701 delivered 25.69 tokens/s in that
turn. Fresh worker 1839897 reopened the 3,584-token prefix in 0.247 s
after engine startup, forwarded zero prefix tokens and delivered 25.64
tokens/s. Both runs returned the same 512 IDs and full terminal row,
retrieved all three codes in the visible answer and refused position
4,097. The rates include the final logit export and describe one turn
per worker. Run the 4,096-position pilot with `--reference-gdn-sum`,
`--kv-cache-dtype nvfp4` and `--prefill-chunk 4096`.
[Pilot timings, frozen parser inputs and verified checkpoint](https://github.com/CC-David-CC/Private_Context_COW/blob/qwen4-35b-a3b-integration/experimental/branching_context/evidence/runs/qwen4-vllm-fp8-dense-sum-pilot-20261205.json)

On `llm-60`, `vllm-balanced-million.Dpd56p/run.sh` records the matched
numerical and pilot commands. The full 1,048,576-position retrieval and
restart use a separate capture.
[Chunk schedules, raw logits, checkpoint and retrieval evidence](https://github.com/CC-David-CC/Private_Context_COW/blob/qwen4-35b-a3b-integration/experimental/branching_context/evidence/runs/qwen4-vllm-balanced-chunk-and-retrieval-pilot-20261205.json)

## Retrieval evidence from original token IDs

The canonical 1,048,064-token input contains each four-digit code once.
The question starts at token 1,048,038 and contains none of the codes.
Offsets below are zero-based. Distance counts the intervening tokens from
the end of the code to the start of the question.

| Label | First token of code | Tokens before question |
| --- | ---: | ---: |
| Orchard | 34 | 1,048,000 |
| Cape | 524,049 | 523,985 |
| Basin | 1,048,031 | 3 |

At `6a383dc3b` the probe uses the official Qwen4 response parser from
PCC `aa23549d0` on the original output IDs. It checks the visible answer
separately from the raw generation and the stored logits. The dense and
both grouped 4,096-position pilots each returned all three correct pairs
in their visible answers. The first visible four-digit number answered
the requested question in all four of the archived concurrent agent runs.
Controls covered answers confined to reasoning, an unfinished reasoning
block, correct visible answers, ordinary IDs spelling a reasoning delimiter
and a wrong four-digit code occurring before the expected one.

On `llm-60` the receipt's `verify.sh` repeats these CPU readbacks and
measures the distances above with the checkpoint's tokenizer. To check a
completed long run, use `tools/pcc/long_context_probe.py verify RUN
--model MODEL --prefix-ids IDS --capacity N` with the original files.
[Prompt positions, tokenizer digests and visible retrieval receipts](https://github.com/CC-David-CC/Private_Context_COW/blob/qwen4-35b-a3b-integration/experimental/branching_context/evidence/runs/qwen4-vllm-visible-retrieval-fixtures-20261205.json)

At the 3,584-token saved boundary, the dense and both grouped pilots
had identical bytes throughout the 128,409,600-byte cache slab and the
993,280-byte frontier. Their logical block tables and nine cache group
descriptions also matched. The native profile records differed only in
the attention kernel field. The first different generated ID at output
41 therefore occurred after all three workers started decoding from the
same numerical data. On `llm-60`, the receipt's verification command
compares each byte from the three files in 4 MiB slices and checks the
inner and outer hashes.
[Compared checkpoint bytes and profile fields](https://github.com/CC-David-CC/Private_Context_COW/blob/qwen4-35b-a3b-integration/experimental/branching_context/evidence/runs/qwen4-vllm-grouped-pilot-prefix-bytes-20261205.json)

At `77687ff20` the offline verifier also checks the PCC execution schedule,
the complete disk payload SHA-256 and the serialized 248,320-logit
frontier. It accepted all three 4,096-position pilot files. On a copy
of the balanced pilot it detected a changed native-state byte, a
changed trailing logit byte, a rechecksummed manifest with a different
prefill schedule and a mismatched expected frontier. The intact copy
passed after the controls.

The same tokenizer and visible-answer check also recovered all three
codes from the archived native PCC/Strata run at 1,048,576 positions.
Its original and reopened terminal FP32 files matched byte for byte. The
native timing was 6.72 s for 512 outputs and 8.10 s for cold restore.
That worker used FP16 attention KV and an FP8 indexer. The vLLM million
run uses NVFP4 attention KV and has its own retrieval and recovery gates.
[Payload controls and full-length native comparison](https://github.com/CC-David-CC/Private_Context_COW/blob/qwen4-35b-a3b-integration/experimental/branching_context/evidence/runs/qwen4-vllm-long-payload-and-retrieval-controls-20261205.json)

The earlier offline verifier accepted two altered copies of the balanced
pilot. One omitted the parent containing the 3,584 prompt tokens. In the
other, token 1 repeated token 0 and the altered history had valid object
hashes. Both copies still held the original GPU checkpoint payload.
At `a8031f273` the verifier walks the PCC history and compares every
saved token with the fixture. It rejected both copies and a third copy
whose cold receipt reported one prefix forward.

The intact pilot passed. Its capture worker logged one completed prefill
of 3,584 tokens. The fresh worker logged zero prefill batches between
engine initialization and shutdown, matching the recorded zero forward
count. The receipt includes both worker PIDs, the log digests and the
commands to repeat the checks on `llm-60`.
[History, worker logs and altered-pilot results](https://github.com/CC-David-CC/Private_Context_COW/blob/qwen4-35b-a3b-integration/experimental/branching_context/evidence/runs/qwen4-vllm-long-history-and-prefix-work-20261205.json)

After the GPU restart, a separate process read the 130,443,224-byte pilot
payload from the ext4 NVMe filesystem with Linux `O_DIRECT`. The complete
payload and its 993,280-byte FP32 frontier reproduced both SHA-256 digests.
Linux charged 130,445,312 bytes of storage reads to the process. A second
read with `dd iflag=direct` reproduced the digests. These measurements
cover independent reads of the published file after the GPU restore.

The four-agent driver also records the first visible four-digit code
for each question. On the original output IDs these were 6839 for Orchard,
7413 for Cape, 2951 for Basin and 5027 for Copper. A wrong first answer
followed by the expected code failed the check, as did an answer confined
to reasoning. The receipt includes the original output hashes and the
commands for both sets of checks.
[Direct reads, agent answers and controls](https://github.com/CC-David-CC/Private_Context_COW/blob/qwen4-35b-a3b-integration/experimental/branching_context/evidence/runs/qwen4-vllm-direct-checkpoint-and-agent-answers-20261205.json)

At `de81b5f3c` the verifier reconstructed the PCC greedy controller from
the original prompt and the official tokenizer's two end markers. On all
three 4,096-position pilots, the saved row selected token 248068 from
248,318 eligible IDs. Replaying the 512 recorded output IDs reproduced
each pilot's stored terminal controller and history. The verifier rejected
a changed first output ID, a policy restricted to one ID and a store
missing the terminal object.
[Saved rows, controller digests and replay command](https://github.com/CC-David-CC/Private_Context_COW/blob/qwen4-35b-a3b-integration/experimental/branching_context/evidence/runs/qwen4-vllm-durable-turn-controllers-20261205.json)

## Prefill timing through position 786,432

Both engines ran on `llm-60` with the official FP8 weights, the E4M3
indexer and the same canonical million-position input IDs. The table
counts newly consumed input positions. Native PCC used FP16 attention
KV and internal prefill groups of 32. vLLM used NVFP4 attention KV and
4,096-token batches.

| Positions already consumed | Positions at end | Native PCC input tokens/s | vLLM input tokens/s |
| ---: | ---: | ---: | ---: |
| 16,384 | 65,536 | 164.94 | 313.98 |
| 65,536 | 131,072 | 158.03 | 280.81 |
| 131,072 | 262,144 | 149.87 | 230.56 |
| 262,144 | 524,288 | 136.81 | 154.02 |
| 524,288 | 786,432 | 121.88 | 95.09 |

The vLLM timer uses worker timestamps for completed batches. The native
timer sums the recorded forward time for the same input positions,
excluding intermediate checkpoint writes. The intervals exclude model
startup and generation. From positions 147,456 to 524,288, 75 system
samples recorded GPU memory use from 87,609 to 97,157 MiB and at least
34,217 MiB of available host RAM. The GPU allocator reported failed
allocations after positions 385,024 and 479,232. The same worker completed
the next 4,096 positions in each case.

In `vllm-balanced-million.Dpd56p` on the GPU host, run
`python3 compare-completed-prefill.py 524288 > checked-prefill-524288.json`
and `python3 halfway-readback.py`. The readback verifies the actual prompt
bytes, chunk counts and worker identity over the measured intervals.
[Timings, memory samples and allocator warning evidence](https://github.com/CC-David-CC/Private_Context_COW/blob/qwen4-35b-a3b-integration/experimental/branching_context/evidence/runs/qwen4-vllm-strata-prefill-524288-20261205.json)

Between positions 524,288 and 786,432, vLLM took 2,756.71 s for
262,144 new tokens. Native PCC took 2,150.80 s in its recorded forwards.
The vLLM rate fell 38.3% from the preceding interval, and the native
rate fell 10.9%. Across 92 samples, machine-wide GPU memory use ranged
from 87,479 to 97,141 MiB, and at least 33,906 MiB of host RAM was
available. Four allocator warnings in this interval were each followed
by another completed batch from the same engine.
[Matched input IDs, timings, memory and reproduction command](https://github.com/CC-David-CC/Private_Context_COW/blob/qwen4-35b-a3b-integration/experimental/branching_context/evidence/runs/qwen4-vllm-strata-prefill-786432-20261205.json)
