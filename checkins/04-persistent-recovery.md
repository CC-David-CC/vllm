# 04 Persistent recovery

The MTP-off reference profiles passed the fresh-process, corruption,
publication and explicit reconstruction tests below for BF16 and FP8.
With MTP enabled, both checkpoints also passed fresh-process recovery
at draft depths one through three, including interrupted and rejected
drafts. [MTP recovery commands and results](06-vllm-mtp.md)

The initial probe runs an isolated vLLM worker through the existing worker
extension interface. It allocates pages through `KVCacheManager`, uses the
stock offloader's page views, and runs the existing model and sampler. The
worker stores the consumed frontier and continues in one process. A second
process reopens the pages at different physical addresses and forwards each
new continuation token. The files preserve the entire raw 248,320-element
logit row and the probe compares each new raw row byte for byte.

## Observed results

These runs used the installed vLLM `0.1.dev26393+gf247de72b` build on `llm-60`.

| Profile | Consumed tokens | Cache groups | Prefix forwards | Saved frontier | New continuation |
| --- | ---: | ---: | ---: | --- | --- |
| FP8 weights, FP8 indexer, NVFP4 KV, GPU PLE | 67 | 9 | 0 | Byte-identical | Eight matching tokens and full logit rows |
| BF16 weights and default cache dtypes, SSD PLE | 2,055 | 6 | 0 | Byte-identical | Failed, 2.75 maximum and 0.37128 RMS on the first new row |
| BF16, Triton GDN and MoE, SSD PLE | 2,055 | 6 | 0 | Byte-identical | Failed, 2.140625 maximum and 0.35249 RMS on the first new row |
| BF16, stable QSA selection, Triton GDN and MoE, SSD PLE | 2,055 | 6 | 0 | Byte-identical | Eight matching tokens and full logit rows |

A BF16 audit compared each layer's allocated cache rows before and after
relocation and found equal bytes. Two clean, separately instrumented BF16
captures of the same prompt differed at the frontier by up to 1.71875, with
0.30160 RMS. Both picked token 400. An identical-instrumentation rerun
identified the first QSA layer as the first divergent layer. In another
run, the same QSA scores and selected block set yielded different selection
orders at the first divergent layer. Stable ordering also passed BF16
recovery using the fork's Python code with the installed CUDA extensions.
That runtime combination passed the FP8 proof at tokens 67 and 2,055 with
an FP8 indexer and BF16 attention KV. The 2,055-token run used the default
stable QSA selection and reproduced the frontier plus all eight new full
logit rows.

The stock `OffloadingConnector` with its filesystem tier wrote zero files for
this diagnostic's 2,051-token FP8 prompt. Its 2,112-token cache page size
exceeded that prompt length. The restarted server reported zero cached tokens.
The ordinary prefix-cache path also reserves the final prompt token for a
forward to obtain logits. For exact disk recovery the PCC adapter needs a
path that restores both cache state and logits at the consumed frontier.

## Reproduction

Run each command from the fork with the intended vLLM runtime active. Run the
commands sequentially so the previous GPU process has exited before reopening.

```bash
trial=$(mktemp -d)
model=/mnt/fast_cache/models/Qwen4-35B-A3B-FP8
profile=(--model "$model" --engram gpu --cache-dtype nvfp4 --indexer-dtype fp8)
.venv/bin/python tools/pcc/probe.py capture "$trial" "${profile[@]}" --tokens 67
.venv/bin/python tools/pcc/probe.py reopen "$trial" "${profile[@]}"
.venv/bin/python tools/pcc/probe.py check "$trial"
```

For the BF16 trial use `--model /mnt/fast_cache/models/Qwen4-35B-A3B --engram disk`
and `--tokens 2055`. Add `--moe-backend triton --gdn-prefill-backend triton` to
both GPU commands for the Triton trial. Use `--indexer-topk torch` for stable
selection, which is the PCC probe default. Use `--indexer-topk auto` to
reproduce the original selection path. For the fork source reproduction,
pass the external config using `--hf-config`. The current probe embeds the token
history, selected next token, execution profile, and tensor digests in one
atomically published file. The initial FP8 and BF16 measurements used a
scratch version of the probe with a separate evidence file.

Evidence is under `/mnt/fast_cache/work/pcc-qwen4-integration` on `llm-60`.

- `vllm-stock-disk-probe.WvmaHy/result.json`
- `vllm-exact-restore.FImvIz/result.json`
- `vllm-bf16-restore.BNRrg7/result.json`
- `vllm-bf16-restore-audit.dxkHH9/`
- `vllm-bf16-strict.BZw0nK/result.json`
- `vllm-bf16-qsa-audit.Gmy8eX/`
- `vllm-bf16-stable-qsa.YecjUt/result.json`
- `vllm-fork-source.tZEG66/result.json`
- `vllm-fork-source.tZEG66/fork-bf16-2055/result.json`
- `vllm-fork-source.tZEG66/fork-fp8-default-2055/result.json`
- `vllm-fork-source.tZEG66/corruption-result.json`

The probe refused a copy with one corrupt cache-page byte. Production
scheduler admission, PCC transaction and controller integration, explicit
reconstruction, and MTP recovery are pending.

## Reusing pages in a different order

The first relocation test moved each physical page by the same offset.
It did not exercise a change in allocation order. A second test reused
the original 2,055-token checkpoints after reversing vLLM's free page queue.
The seven source pages numbered 1 through 7. Their logical positions now
mapped to physical pages 63 through 57. The old restore sorted both tables
independently and wrote six of seven BF16 pages to the wrong logical positions.
A physical readback in that same sorted order had passed.

The probe now translates saved IDs to live IDs by cache group and logical
position, validates aliases and null pages, and copies the original serialized
rows to those destinations. Both original checkpoint files reopened in new
workers. Both matched all 248,320 frontier logits, forwarded only positions
2,055 through 2,062, and reproduced all eight continuation rows and tokens.
The comparison checks the actual logit files against the worker digests.
This test exercises the fork's Python source with the installed CUDA libraries.

On `llm-60`, `vllm-page-relocation.F5Gpm2/before/page-audit.json` records
the failing logical-page comparisons. From that directory, `run-after.sh`
records the two fresh-process invocations. Their outputs are `bf16/result.json`
and `fp8/result.json`. The `reopen` command in the reproduction above now
uses the reversed allocation.

## Disk recovery with the independent-logit fixtures

At both 67 and 2,055 consumed tokens, the experimental BF16 arithmetic
profile in check-in 02 produced a frontier that matched independent Torch.
A new worker restored each frontier from disk with its free page queue
reversed. Both restored workers forwarded zero prefix tokens and matched
every byte of the eight new full-vocabulary rows and every greedy token
from the corresponding uninterrupted worker. The same disk checks passed
for the experimental FP8 profile at both lengths, although its original
frontier exceeded the independent Torch limits.

On `llm-60`, the four `result.json` files in
`vllm-bf16-native-precision.xljt0Q/{chunk,chunk-medium,fp8-67,fp8-2055}`
record the source and restored worker PIDs, forwarded positions, logit
comparisons and token comparisons. These are single-request, MTP-off
worker tests on fork Python source `20a468bb7` with installed CUDA extensions.

The follow-up FP8 activation-rounding experiment at `226e8b2cb` also
restored both fixture lengths with zero prefix forwards, matching frontier
bytes, and eight matching continuation rows and tokens. Its results are
in the same evidence root under `explicit-67` and `explicit-2055`.

## Disk refusal, host parking and atomic branch publication

The PCC controller from `Private_Context_COW` commit `8978b45` ran
against the vLLM backend at `4bc9f4c6c` on one RTX PRO 6000 Blackwell.
The starting save contained a 2,055-token prefill, three accepted branch
tokens, the complete next-token logit row and the sampler at draw three.
These measurements used the eager BF16 and FP8 text profiles with MTP off.
Every fault was injected in a private copy of the store.

| Profile | Consumed tokens | Serialized state bytes before the outer frontier | Strict reopen seconds | Park to host seconds | Prefix forwards |
| --- | ---: | ---: | ---: | ---: | ---: |
| BF16 | 2,058 | 161,882,424 | 0.380 | 0.449 | 0 |
| FP8 | 2,058 | 159,445,352 | 0.375 | 0.437 | 0 |

These are single observations after engine startup. Both runtimes refused
a flipped payload byte, truncated payload, truncated manifest, missing
manifest, mismatched requested schedule and access from an ungranted
principal. A save retry also refused a corrupt payload. An ordinary
request for logits on missing state raised an error. The canonical history,
sampler, branch head, native image count and free page count survived all
eight refusal checks, with zero model forwards. Restoring the original
file, parking its image in host RAM and reading the full logits each
reproduced the saved frontier.

Four injected exceptions exercised mid-payload write, mid-manifest write,
durable manifest before branch publication and committed branch before
acknowledgment. The first three retained the original head. The last one
advanced its revision once. Retrying the operation returned the same
receipt twice and left no staging files. Two threads also generated
independent branches from the same restored snapshot. The token grammar
and two-token stop sequence stopped one after two tokens. The official EOS
stopped the other after one. Across both branches the worker forwarded
exactly three tokens and retained the source controller and logits.

The original commands were `bash env.sh tools/pcc/recovery_probe.py
bf16-2055 --capacity 2071 --model /mnt/fast_cache/models/Qwen4-35B-A3B`
and the corresponding `fp8-2055` command with the `-FP8` checkpoint.
The logs, driver used and complete JSON measurements are in
`/mnt/fast_cache/work/pcc-qwen4-integration/vllm-pcc-api.e6FIQS`
on `llm-60`. Each profile has a `recovery-faults.json`. These exception
tests exercise the running filesystem. Process-death retries and full
state reconstruction have separate qualification runs.

## Full-state comparison after history reconstruction

The v2 worker envelope uses one canonical metadata field. The previous
two-field safetensors envelope produced two file hashes in 24 saves of
identical input tensors. The new writer produced one hash in 24 saves.
The reader also accepted a valid v1 file and refused an altered v1
digest. Logical page ordinals preserve aliases across relocation.

With v2, fresh-process disk restore passed for BF16 and FP8 at position
2,058, including the full frontier, all five remaining continuation rows
and zero prefix forwards. A separate FP8 reconstruction in a clean
worker reproduced all 159,445,376 serialized state bytes. The test that
reconstructed after cancellation and other work in the same process
found different payload hashes in both profiles. Both still reproduced
the schedule, controller and full frontier with exactly 2,058 forwards.
Raw captures, restore receipts and comparison logs are under
`/mnt/fast_cache/work/pcc-qwen4-integration/vllm-pcc-recovery.hwQYcf`
on `llm-60`.

The failing workload produced the same payload hashes again under byte
instrumentation. The cache planner overlays groups starting at offset
zero of a shared block layout. The ring occupies 11,200 bytes across ten
layers. Each GDN layer uses 2,146,304 bytes of a 2,228,224-byte slot.
The saved page includes the gaps and the rest of the physical row.

| Profile | Changed ring slack (bytes) | Changed GDN slack (bytes) | Changed model state bytes | Changed checksum characters in header | Matching continuation rows |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP8 | 21,370,522 | 2,081,977 | 0 | 122 | 5 of 5 |
| BF16 | 21,371,583 | 2,776,308 | 0 | 121 | 5 of 5 |

All changed page bytes had been zero in the original. Both copies of the
saved frontier and every attention page matched. Each continuation row
contained 248,320 FP32 logits. See `{fp8,bf16}-2055/workload-diff.json`
and `workload-ownership.json` in the same directory.

Commit `ff68a83ba` initializes the full backing rows of newly allocated
PCC pages before native state writes or child copies. The same interrupted
rebuild on `llm-60` then matched the complete published checkpoint hash
in both profiles. Each interruption forwarded 2,055 prefill tokens. Each
completed rebuild forwarded 2,058 tokens, preserved the controller, and
reproduced the next five tokens and full logit rows. Explicitly reopening
the existing disk checkpoint used zero prefix forwards. Final native free
page counts returned to 1,292 for FP8 and 764 for BF16.

`/mnt/fast_cache/work/pcc-qwen4-integration/vllm-pcc-page-audit.txgz12/pcc_page_audit.sh`
on `llm-60` records the commands. To repeat the reconstruction on a
temporary store copy, run the `tools/pcc/recovery_probe.py` command above
from this directory. The two `recovery-faults.json` files contain the original
and rebuilt hashes, counters and worker PIDs. Four checkpoint I/O tests
also passed, including a recycled private page initially filled with
nonzero bytes alongside a shared parent and the null page.

### Cost of initializing private pages

On one RTX PRO 6000, each precision ran the original worker method from
`c949341ae` and the implementation from `ff68a83ba` in the same loaded
engine. After one warmup per variant, six alternating pairs timed a
2,055-token prefill and 12 single-client PCC output tokens from the same
resident boundary. All timings exclude startup and restore. MTP was off.
The test verified the generated tokens, final full row, and actual number
of forwards in every sample. Rates are total tokens divided by total time.

| Profile | Decode before (tokens/s) | Decode after | Change | Prefill before (tokens/s) | Prefill after |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP8 | 9.842 | 9.867 | +0.25% | 277.343 | 276.938 |
| BF16 | 13.788 | 13.769 | −0.13% | 446.007 | 446.595 |

The paired decode changes spanned −1.43% to +2.23% for FP8 and −0.85%
to +1.30% for BF16. Each profile's `page-speed.json` contains the timing
samples. `tools/pcc/pcc_page_speed.py` and `pcc_page_speed_worker.py` in
the evidence directory implement the comparison. This exercise measured
the per-token PCC branch API in the eager correctness profile.

### Recovery after process death

Both profiles lost their writer and GPU worker once during the payload
write and again after branch commit but before acknowledgment. The first
restart observed the old branch and reclaimed the orphan staging file.
The second restart observed revision one and the published checkpoint.
It recovered the same receipt twice, using zero model forwards. All three
processes agreed on the payload hash. Each `crash-recovery.json` in the
page-audit directory records the three workers, interrupted writers,
final revision, receipt and forward count.

### Streaming a turn to a checkpoint boundary

`PCCBranchingModel.generate_turn(snapshot, max_tokens, on_token=...,
interrupted=...)` gives the callback a token ID at delivery. Its return
value contains the final snapshot ID, committed token IDs, interruption
status and the full next-token logits. Call `save_branch` to make that
snapshot durable. The first implementation covers greedy text and forced
single-token support on a single MTP-off worker.

The native scheduler and sampler keep one writable request throughout the
turn. On an interrupt the worker consumes the last delivered token once,
exports one full row, and publishes one branch snapshot. During a fork
the native runner applies its page copies after its zeroing pass. The
first accepted token enters the request as generated output. A trial that
copied the pages before the runner's zeroing and put the token in the
prompt failed the full-row comparison despite emitting the expected IDs.

The GPU qualification in `vllm-native-boundary.HWgyXh` interrupted both
precisions after three tokens and read the saved state in fresh drivers
and GPU workers. Each exported one row on interrupt, used zero restore
forwards, and matched the public oracle after five further tokens with
one final row export. Unrestricted greedy generation matched serial
PCC on all four tokens, the controller and the final full row. In six
warmed 12-token pairs from a 2,058-token boundary, throughput including
the boundary export went from 9.87 to 11.33 tokens/s for FP8 and from
13.61 to 16.61 tokens/s for BF16. Both used the eager reference math.

The signed implementation at `6d4049d5f` repeated both fresh-process
tests in `vllm-turn-release.jevYy7`. Its 2,058-position checkpoints
reopened in 0.385 s (FP8) and 0.393 s (BF16) with zero prefix forwards.
The next five tokens required five forwards and one full-row export.
The six-pair median rates including the boundary were 9.75 to 11.22
tokens/s (FP8) and 13.54 to 16.63 tokens/s (BF16).

### Experimental Blackwell FP8 turns

The performance target is at least 100 generated tokens/s for one warmed
FP8 text stream with MTP off, while retaining the frozen independent-logit
limits and exact disk restart. Report decode and whole-turn rates
separately. The native PCC baseline at `8978b45` measured 106.88 tokens/s
in five matched 512-token greedy trials with GPU n-grams, FP16 attention
KV and an FP32 indexer. Its cache formats differ from the vLLM profiles.

In PCC's separate HTTP serving test with identical prompt IDs and MTP
off, native PCC delivered 105.98 tokens/s and ordinary vLLM at
`f247de72b` delivered 182.16. The median aggregate with four clients was
95.93 and 466.24 tokens/s, respectively. vLLM used NVFP4 KV and an FP8
indexer. Single-client medians covered complete 512-token runs (five PCC,
four vLLM). The 26.71 tokens/s below measures this fork's accuracy-qualified
PCC integration on a different five-prompt workload.

On the RTX PRO 6000, `execution_profile="experimental-blackwell-fp8"`
selects the official FP8 weights, GPU PLE, an E4M3 indexer, stable Torch
block selection, NVFP4 attention KV and vLLM's compiled decode. MTP is
off. The profile uses FlashInfer 0.7.6's CAKE attention kernel and
DeepGEMM with E8M0 scales. The named profile and compilation settings
are bound to the saved state. The default is the independent-Torch
reference profile from check-in 02.

The first SM120 load failed at the fork's NVFP4 capability check.
Commit `f16ae05d7` dispatches to the installed CAKE kernel on compatible
Blackwell hardware. Its GPU kernel test passed against the existing
dequantized-page reference at the existing tolerance. Using the reference
profile's FP32 scale setting with automatic DeepGEMM then failed during
expert warmup. The experimental profile requires E8M0 scales at startup.

Run the following from the qualified environment on `llm-60`. Capture,
reopen and ordinary vLLM generation each get a fresh process. The
engine and timing probe are at `cfe072fa0`.

```bash
export VLLM_USE_DEEP_GEMM_E8M0=1
model=/mnt/fast_cache/models/Qwen4-35B-A3B-FP8
trial=$(mktemp -d)
for stage in capture reopen public; do
    .venv/bin/python tools/pcc/turn_benchmark.py "$stage" "$trial" \
        --model "$model" --profile experimental-blackwell-fp8
done
```

On the 67- and 2,055-token qualification fixtures, every saved frontier
and all eight subsequent rows matched across processes. Each of the
nine rows also matched standalone `LLM.generate` across all 248,320
logits. The restore performed zero prefix forwards in both cases.
The evidence directory is
`/mnt/fast_cache/work/pcc-qwen4-integration/vllm-fast-turn-stable.63ziXh`.
The `quality-67` and `quality-2055` subdirectories contain the full
rows, process IDs, continuation positions and public hashes. For the
in-process branching API, `release` contains the five timed turns and
the separate interruptions after 17 generated tokens and after three
generated tokens past the 2,055-token prefix.

One warmup preceded five timed greedy turns. They emitted 77, 394, 33,
512 and 90 tokens. Median streamed decode was **139.95 tokens/s**
(138.94–141.38). Including controller setup from an already resident
prompt and the final full-row export, the median was **124.01 tokens/s**.
Sealing took a median 60 ms from last token delivery to return. The
timer ends before an explicit branch save. Each turn exported one row
and consumed exactly as many new positions as it emitted tokens.

The ordinary vLLM scheduler on the same fork, GPU, profile, prompts and
stopping rules delivered a median **169.07 tokens/s**. All five output
sequences matched. The PCC turn path delivered 82.8% of that decode
rate. Its fresh process reopened the interrupted 40- and 2,058-position
branches in 0.358 and 0.336 s with zero prefix forwards. Both matched the
uninterrupted generation after eight more tokens, including the full
logit row.

The independent Torch prefill comparison failed at both lengths. With
E8M0 expert scales and NVFP4 KV rounding applied in Torch, the maximum
and RMS differences were 2.67969 and 0.50709 at 67 tokens and 3.00000
and 0.50864 at 2,055. The frozen limits are 0.05 and 0.005. Both
implementations chose the same next token at each frontier. Full
reports are in `quality-{67,2055}/independent/comparison.json`. This
profile has passed the listed disk and continuation checks. Independent
numerical qualification and the MTP and multi-client tests remain open.

The comparison used the Torch probe at `4a5d5a05b`. Its two reference
unit tests passed. On the existing reference-profile FP8 67-token state
it reproduced the frozen frontier with zero numerical error. To run the
optimized comparison, use the capture command from check-in 02 with
`--cuda-graphs --engram gpu --indexer-dtype fp8 --cache-dtype nvfp4
--indexer-topk torch --moe-backend auto`, set
`VLLM_USE_DEEP_GEMM_E8M0=1` and omit `--reference-arithmetic`. Run the
same Torch command against that capture. The GPU run directory contains
the exact command sequence in `qualify.sh` and `torch-qualify.sh`.

### Locating the optimized FP8 discrepancy

The native Strata binary from the 105.98 tokens/s serving benchmark
was also tested on the exact 2,055 input IDs from the two vLLM runs.
Each implementation used its own precision-matched independent Torch
reference. The earlier native FP8 result of 0.019760 maximum and
0.003245 RMS used a different prompt.

| Official FP8 execution profile | Maximum error | RMS error | Logits above 0.05 |
| --- | ---: | ---: | ---: |
| Strata, FP16 attention KV and FP32 indexer | 0.216185 | 0.038597 | 46,237 |
| Compiled vLLM, NVFP4 KV and E4M3 indexer | 3.000000 | 0.508642 | 228,163 |
| Reference vLLM, NVFP4 KV and E4M3 indexer | 0 | 0 | 0 |

All three chose ID 400. The two vLLM Torch references themselves differed
by 2.65625 maximum and 0.552405 RMS under the compiled and reference
scale settings. The rates cited above came from the separate serving
benchmarks. On `llm-60`, run `compare.py` in `native` mode from
`strata-vllm-matched-2055.GDfH0l` to reproduce the native and Torch
rows and check the archived vLLM tensors.
[Matched input IDs, binary hashes and full-row results](https://github.com/CC-David-CC/Private_Context_COW/blob/qwen4-35b-a3b-integration/experimental/branching_context/evidence/runs/qwen4-vllm-strata-matched-2055-20261205.json)

The error is present in the original prefill, before saving or restoring
a branch. At 2,055 tokens, 228,163 of 248,320 NVFP4-profile logits
differed from independent Torch by more than 0.05. The median absolute
difference was 0.34375, and three of the top five IDs agreed. Removing the
mean signed difference from the row still left 0.45322 RMS. At 67 tokens,
227,840 entries exceeded 0.05 and all five top IDs agreed as a set.
These counts use the stored FP32 rows after verifying both SHA-256 digests.

| Prefix tokens | Absolute error above 0.05 | Above 1.0 | Above 2.0 |
| ---: | ---: | ---: | ---: |
| 67 | 227,840 | 12,364 | 69 |
| 2,055 | 228,163 | 11,797 | 108 |

The effect on token probabilities varied by prompt. Applying softmax in
FP64 to those same rows at 2,055 tokens gave ID 400 a probability of
99.99763% in compiled vLLM and 99.99859% in Torch. The largest absolute
logit difference of 3.0 was on ID 19153. At 67 tokens the top ID also
agreed, but the probability of ID 10107 was 6.47% in vLLM and 3.52%
in Torch. Total variation distance (half the sum of the absolute
probability differences) was 0.00001060 at 2,055 tokens and 0.08317 at
67 tokens. Qualification still uses the frozen bounds on the raw logits.

Changing the compiled worker's attention cache from NVFP4 to BF16 kept
the official FP8 weights, E8M0 expert scales, E4M3 indexer, stable block
selection and MTP-off settings. Torch used the matching KV semantics for
each comparison. The implementation and storage layout of attention can
change with its cache format.

| Prefix tokens | NVFP4 KV max / RMS | BF16 KV max / RMS |
| ---: | ---: | ---: |
| 67 | 2.67969 / 0.50709 | 3.68750 / 0.51347 |
| 2,055 | 3.00000 / 0.50864 | 2.31250 / 0.59786 |

Both BF16-cache frontiers kept the Torch top token. The error remained
well above the frozen limits in both runs. This rules out changing the
attention-cache format alone as a fix. The control reused the compiled
worker and Torch comparator from the 139.95 tokens/s run above and changed
only `--cache-dtype nvfp4` to `--cache-dtype auto` in its capture command.
`vllm-fp8-cache-ab.iZXlvr/run.sh` on the same GPU host reproduces the two
captures and their independent comparisons. Throughput was not timed for
this control.

A second experiment isolated the mixture-of-experts block during decode.
An isolated copy of `0c5eb2f4e` ran the reference worker through 67 input
tokens. Its complete saved page and raw frontier matched the qualified
control byte for byte. For single-token forwards only, the experiment
dispatched the 40 expert blocks to their ordinary vLLM implementation.
It kept reference attention, recurrent layers, residual mixing, BF16 KV
and FP32 expert scales. Feeding token 123 once gave a maximum difference
of 2.19922 and RMS of 0.33564 against the qualified continuation. After
feeding the same token three times, the two workers chose different next
IDs (88 in the experiment and 198 in the control).

This probe measures the decode expert path with the Triton backend. The
139.95 tokens/s profile also changes other operators and uses DeepGEMM.
`vllm-fp8-decode-moe-ab.6BE8BC/run.sh` reproduces the short capture.
Its `compare.py` verifies the starting row against the independent Torch
digest and compares continuation rows only while their inputs agree.

Repeating the experiment separately for the routed and shared expert
paths used the same source and prefix. All three arms ran their one-row
expert call outside its CUDA graph so the ordinary and reference code
could be selected independently. The reference control matched all eight
saved continuation rows. Both experimental arms started with the same
physical page contents and frontier as the control.

| Single-token expert implementation | First forward max / RMS | Second forward max / RMS | First changed greedy choice |
| --- | ---: | ---: | --- |
| Both reference, control | 0 / 0 | 0 / 0 | All eight agreed |
| Ordinary routed, reference shared | 1.87500 / 0.32178 | 2.58670 / 0.34694 | Third forward |
| Reference routed, ordinary shared | 0 / 0 | 0.13086 / 0.02301 | All eight agreed |

The ordinary routed expert path alone changed the third greedy choice.
The ordinary shared expert first exceeded the limits on the second forward
and reached 2.33301 maximum and 0.47034 RMS on the eighth. The runs used
`vllm-fp8-expert-split.Y24kRI/{run.sh,control.sh}` and recorded all
same-history comparisons in `{routed,shared,control}-result.json`.

### Isolating routed experts during FP8 prefill

On `llm-60`, a diagnostic based on `a6a073f16` dispatched only the
multi-token routed expert calls to vLLM's ordinary Triton implementation.
It kept reference attention, BF16 KV, the E4M3 indexer, FP32 expert
scales, shared experts, recurrent layers and single-token arithmetic.
The comparison read the raw frontier after the original prefill, before
any save could influence generation.

| Prompt tokens | Max absolute error vs Torch | RMS error | Logits above 0.05 | Torch and diagnostic top ID |
| ---: | ---: | ---: | ---: | ---: |
| 67 | 2.75928 | 0.45446 | 225,001 | 123 |
| 2,055 | 2.52344 | 0.44698 | 224,666 | 400 |

Fresh unmodified workers matched the frozen independent Torch row byte
for byte at both lengths with identical tokens and execution settings.
The routed expert path alone can produce a large discrepancy during
prefill. The 139.95 tokens/s configuration uses DeepGEMM, NVFP4 KV and
additional optimized operators. The individual contributions to its 3.0
maximum error have yet to be measured.

The GPU work directory `vllm-fp8-prefill-routed.py1r2j` contains
`run.sh`, `control.sh`, full tensors and the comparisons at each length.
To reproduce the dispatch change in `ReferenceMoE._compute`, call
`self.experts(hidden_states=hidden_states, router_logits=hidden_states)`
in place of `routed_experts(...)` when `hidden_states.shape[0] > 1`.
The scratch `reference_arithmetic.py` SHA-256 is
`1e32461758c7e0cf1565f2418777719678e54c1619a227e4462608bded7abe97`.

### DeepGEMM routed experts on identical inputs

On the original 139.95 tokens/s compiled profile, a probe captured the actual
hidden activations, eight selected experts, FP32 routing weights and BF16
routed output for layers 0, 20 and 39. Both observed full-vocabulary rows
reproduced the original compiled digests. The independent Torch expert
calculation used the official FP8 weights and the same E8M0 scaling as the
compiled engine.

For both prompt lengths, Torch selected the same expert sets for every input
position in all three sampled layers when given vLLM's hidden activations.
The first comparison below holds those activations, expert IDs and routing
weights fixed. The second holds Torch expert arithmetic fixed and switches
from the recorded routing to its own router weights. Values describe BF16
routed block outputs before the shared expert and residual addition.

| Prompt tokens | Layer | Native vs Torch with identical routing, max / RMS | Routing change within Torch, max / RMS |
| ---: | ---: | ---: | ---: |
| 67 | 0 | 0.0004883 / 0.0000014 | 0.0039062 / 0.0001466 |
| 67 | 20 | 0.0009766 / 0.0000027 | 0.0009766 / 0.0000902 |
| 67 | 39 | 0.0039062 / 0.0000346 | 0.0312500 / 0.0010322 |
| 2,055 | 0 | 0.0019531 / 0.0000118 | 0.0039062 / 0.0001364 |
| 2,055 | 20 | 0.0009766 / 0.0000068 | 0.0009766 / 0.0000726 |
| 2,055 | 39 | 0.0078125 / 0.0000402 | 0.0312500 / 0.0006685 |

At 2,055 tokens the complete vocabulary still differed by 3.0 maximum and
0.50864 RMS. These local comparisons span three of 40 layers and use the
compiled worker's inputs. The first differing layer in independent
end-to-end inference remains open. On `llm-60`, `bash diagnostic.sh`
in `vllm-fast-expert-operands.uZ5EaR` under the check-in 04 work directory
repeats the two captures and the independent comparisons.
[Tensor hashes and per-layer results](https://github.com/CC-David-CC/Private_Context_COW/blob/qwen4-35b-a3b-integration/experimental/branching_context/evidence/runs/qwen4-vllm-fp8-deepgemm-operands-20261205.json)

A compiled follow-up rounded the router weights through BF16 before
DeepGEMM consumed them at every layer. On the 2,055-token fixture, maximum
error decreased from 3.0 to 2.375 and RMS from 0.50864 to 0.42145. At 67
tokens maximum error increased from 2.67969 to 3.09570 and RMS from
0.50709 to 0.62834. Both runs kept the same top token as Torch and both
failed the full-logit limits. This experiment used the original compressed
KV and E8M0 expert scales, with MTP off. Throughput was not timed.
[Router-rounding controls and verified row hashes](https://github.com/CC-David-CC/Private_Context_COW/blob/qwen4-35b-a3b-integration/experimental/branching_context/evidence/runs/qwen4-vllm-fp8-router-rounding-20261205.json)

### Independent prefill reaching the first experts

A fresh independent Torch run started from the prompt IDs and compared its
own expert inputs with tensors captured from the 139.95 tokens/s compiled
worker. Both engine frontiers reproduced their original SHA-256 digests
at each length. The model, E8M0 expert scales, NVFP4 attention KV, E4M3
indexer and selected prompt IDs were held fixed.

| Prompt tokens | Layer (zero-based) | Expert input max / RMS | Positions choosing a different set of eight experts |
| ---: | ---: | ---: | ---: |
| 67 | 0 | 0.02771 / 0.00181 | 4 / 67 |
| 67 | 20 | 2.30859 / 0.17774 | 58 / 67 |
| 67 | 39 | 1.98828 / 0.25200 | 58 / 67 |
| 2,055 | 0 | 0.03125 / 0.00175 | 155 / 2,055 |
| 2,055 | 20 | 3.60547 / 0.17810 | 1,843 / 2,055 |
| 2,055 | 39 | 3.75000 / 0.27035 | 1,908 / 2,055 |

The inputs to the first routed experts already differ at token position
zero. The first expert-set change is at position two on both prompts.
By layer 39 the engines route most positions differently. The previous
same-input control found matching sets at all sampled positions when
both routers received vLLM's own activations. Together these observations
place a numerical difference before the first expert multiplication.
The layer-zero residual mixer trace below identifies an earlier difference.

On `llm-60` run `bash run.sh` in
`/mnt/fast_cache/work/pcc-qwen4-integration/vllm-fast-reference-inputs.UBrV7y`.
[Independent and compiled frontiers, activation errors and routing counts](https://github.com/CC-David-CC/Private_Context_COW/blob/qwen4-35b-a3b-integration/experimental/branching_context/evidence/runs/qwen4-vllm-fp8-independent-expert-inputs-20261205.json)

### First residual gate on the 139.95 tok/s compiled profile

On the 2,055-token fixture, the compiled worker and independent Torch
produced byte-identical embeddings, normalized states, down projections,
SiLU outputs, up projections and injection logits in the first mixer.
The next operation combines four residual streams. The compiled gate
kernel computes the sigmoid, product and accumulation in FP32, then
stores BF16. The Torch graph rounds the sigmoid and each product to
BF16 before averaging. The operands entering this gate were identical.

| Prompt positions | Changed values in the mixed state | Positions affected | Maximum difference | RMS difference |
| ---: | ---: | ---: | ---: | ---: |
| 67 | 25,387 | 67 | 0.0625 | 0.0016349 |
| 2,055 | 776,564 | 2,055 | 0.0625 | 0.0016342 |

Replaying Torch's gate on the compiled worker's own operands reproduced
the full discrepancy in this mixed state at both lengths. A parallel
injection projection also differed on 30 rows of the 67-token run.
Both instrumented workers reproduced the original vocabulary hashes.
This locates a divergence before the first GDN and first routed expert.
The final 3.0 error includes all subsequent layers.

On `llm-60`, `vllm-fast-first-mixer.sUGOIm/run.sh` repeats both captures
under the check-in 04 work directory. `python3 verify-first-mixer.py`
checks the archived and new full frontiers, operand file hashes and
the same-input comparison.
[Measured gate operands, rounding differences and independent output hashes](https://github.com/CC-David-CC/Private_Context_COW/blob/qwen4-35b-a3b-integration/experimental/branching_context/evidence/runs/qwen4-vllm-fp8-first-residual-gate-20261205.json)

A controlled kernel change rounded the sigmoid to BF16 and its product
with each residual stream to BF16 before FP32 accumulation. It ran at
every call to the compiled gate kernel. The first mixer's output then
matched Torch byte for byte at both prompt lengths. The 2,055-token
vocabulary maximum fell from 3.0 to 2.72265625, while RMS increased from
0.508642 to 0.554005. At 67 tokens the maximum fell from 2.679688 to
2.460938 and RMS went from 0.507093 to 0.507365. Both top tokens agreed
with Torch. Both full rows exceeded the frozen limits. The change was
tested in isolation, and throughput was unmeasured. On `llm-60`,
`vllm-fast-gate-rounding.lJGYeo/run.sh` repeats both captures and
`python3 verify.py` checks the complete rows from disk.
[Isolated gate change, raw frontier digests and full-vocabulary errors](https://github.com/CC-David-CC/Private_Context_COW/blob/qwen4-35b-a3b-integration/experimental/branching_context/evidence/runs/qwen4-vllm-fp8-residual-gate-rounding-20261205.json)

### Faster single-token reference arithmetic

Commit `1ded578b68fd18936064f245aaf0f491bd030ca3` records the existing
single-token MoE operations in
one CUDA graph per decoder layer. Replaying the graph with the new hidden
state still routes to the experts selected by that token. Each graph uses
the same projections, quantization and reductions as its eager execution.
All 40 graphs were ready before the first client request. Available KV
memory changed from 27.27 to 27.22 GiB for FP8 and from 16.38 to
16.35 GiB for BF16 on this GPU.

In six warmed 12-token pairs at the same 2,058-position boundary, the
FP8 native turn went from 11.22 to **25.08 tokens/s** and BF16 from
16.63 to **25.27 tokens/s**. These times include the final logit export.
Both profiles reproduced the frozen independent-Torch frontier at 67 and
2,055 positions. They also matched the expected short greedy continuation,
the interrupted 2,058-position full row and the final row after a
five-token continuation in a new process. Each disk restore consumed
zero prefix tokens.

Evidence is in
`/mnt/fast_cache/work/pcc-qwen4-integration/vllm-accurate-release.hHF2aB`
on `llm-60`. Its `run.sh` invokes `tools/pcc/native_turn_probe.py` with
the frozen `cow-oracle.json` for each precision, and `env.sh` supplies
the 67-token public replay through `--short-oracle`. Each profile's
`turn.json`, `turn-reopen.json` and `turn-speed.json` record the graph
count, worker processes, positions, counters, row digests and timings.

The same five natural prompts used in the Blackwell benchmark yielded
66, 512, 37, 512 and 512 tokens under the accurate FP8 profile. Median
streamed decode was **26.71 tokens/s** (26.59–26.95). Including setup
from a resident prompt and the final row, the median was **26.43 tokens/s**.
The `sustained/speed.json` file contains every trial. Run
`tools/pcc/turn_benchmark.py` with `--profile reference` and
`VLLM_USE_DEEP_GEMM_E8M0=0` to repeat this measurement.
The separate `reopen` process restored the greedy turns at positions
40 and 2,058 with zero prefix forwards and matched all eight subsequent
tokens and the terminal full row for each.

A follow-up FP8 experiment fused expert selection and weight dequantization
with Torch Inductor. It kept the reference cuBLAS projections. On the same
five warmed prompts, the median streamed rate moved from 26.71 to 26.81
tokens/s, and throughput including the turn boundary from 26.43 to 26.49.
All five token sequences and terminal rows matched the baseline. The frozen
67- and 2,055-token frontiers and the cold-interrupt probes also passed.
The measured difference fell within the variation across the prompts,
so the reference profile keeps the original implementation. The experiment
and exact commands are in `vllm-reference-weight.mZlxnW/qualify.sh` under
the same GPU work directory. Its experimental `reference_experts.py`
has SHA-256 `457bb458ac7455fd1c830b70cf2b8fc4728718916ada45aad09e9aef89a385af`.

On the unchanged reference engine, eight warmed single-token steps took
36.63 ms each inside the worker. In a second set of eight, CUDA events
around the model operations raised this to 41.75 ms. Per token, the
expert layers occupied 18.60 ms on the CUDA stream, residual mixing
7.82 ms, QSA 7.43 ms, GDN 4.81 ms, residual combination 0.65 ms and PLE
0.12 ms. These intervals include host submission gaps on the stream.
`vllm-reference-decode-profile.Zw1HGc/profile_turn.py`, the instrumented
worker in that directory, and `profile.json` preserve the probe and
results. The run used MTP off, FP8 weights, a short resident prompt and
one forced output token per step.

### Single-token residual mixing

Commit `45f06548e` also records the reference residual mixer's one-token
operations in CUDA graphs. The 80 decoder mixers keep the same BF16
rounding and cuBLAS projections. Longer inputs use the existing eager
operations. During engine startup, available KV memory moved from 27.22
to 27.21 GiB for FP8 and from 16.35 to 16.33 GiB for BF16.

| MTP-off reference measurement | Before, tokens/s | After, tokens/s |
| --- | ---: | ---: |
| FP8, warmed 12-token turn including the final row | 25.08 | 27.06 |
| BF16, same 12-token turn | 25.27 | 32.90 |
| FP8, median streamed decode on five natural prompts | 26.71 | 28.80 |
| FP8, same five turns including boundary work | 26.43 | 28.57 |

All five FP8 token sequences and terminal rows matched their baseline
digests. At 67 and 2,055 positions both precisions reproduced the frozen
independent Torch frontiers. At the interrupted 2,058-position boundary
each fresh worker restored the frontier without any prefix forward and
matched the next five tokens and the final row.

On `llm-60`, `vllm-reference-mix.FDCZHp/run.sh` under the same work
directory runs both profiles through `native_turn_probe.py` and FP8
through `turn_benchmark.py`. The timing prototype's
`reference_arithmetic.py` has SHA-256
`5afcfb1f6184ea37a54898a6479372b61057d4ce145ec7bbd230094949cb68df`.
The committed version adds type declarations and checks that the MoE graph
exists before replay. Check-in 05 records the HTTP qualification.

The committed worker at `0c5eb2f4e` repeated all five FP8 prompts. Median
streamed decode was 28.78 tokens/s (28.73–28.92 across prompts), up 7.7%
from 26.71. Including the turn boundary, the median was 28.53 tokens/s.
All five output sequences and final logit rows matched the previous
reference worker byte for byte. A fresh worker reopened the interrupted
turns at 40 and 2,058 tokens with zero prefix forwards. At each boundary
the restored row, the next eight tokens and their final row matched. The
run used `release-speed.sh` under
`vllm-branchwrite-resident.iR19y3` on the same host.

### Two durable futures in the same store

With the engine at `cf408ba7d`, each reference profile forked the same
2,173-token root into two named branches in its own store. The left
branch stopped on a full attention page at 2,176 and the right branch
used the next page at 2,177. Both saves were idempotent. A fresh driver
and GPU worker opened the heads in reverse order after seven capture-side
cache evictions. Each restored the original controller, history and
248,320 logits with zero prefix forwards. Four new forwards on the right
and five on the left reproduced the independent vLLM replay through
position 2,181. The root still matched. Releasing the cache returned all
759 originally free BF16 scheduler pages and all 1,287 FP8 pages.

On `llm-60`, run `bash run.sh` in a fresh copy of
`/mnt/fast_cache/work/pcc-qwen4-integration/vllm-boundary-store.ZOPbwz`
with empty `bf16` and `fp8` output directories. It invokes
`tools/pcc/branch_model_probe.py boundary-capture` and `boundary-reopen`
with `--tokens 2173` and the corresponding public replay from check-in
03. Each profile's `boundary-forks.json` and `boundary-reopen.json` record
the worker identities, logits digests, disk receipts and measured work.

### BF16 cached-reduction profile binding

At `6758fe9cf`, a fresh worker using the earlier GDN arithmetic reopened
the earlier 2,055-token raw BF16 checkpoint and reproduced the saved
frontier and all eight continuation rows. The same configuration refused
a checkpoint written with `--reference-gdn-sum` at the live-profile check.
Both manifest profiles were identical except for the new reduction field.
This checks the native serialization boundary. A PCC branch also binds
the runtime source digest in its execution profile.

In `vllm-bf16-gdn-release.GDI3F4` on `llm-60`, `bash legacy.sh` runs
both reopens. `python3 verify-legacy.py` checks the previous checkpoint
digest, output rows and cross-profile refusal.
[Native checkpoint identity, workers and refusal](https://github.com/CC-David-CC/Private_Context_COW/blob/qwen4-35b-a3b-integration/experimental/branching_context/evidence/runs/qwen4-vllm-bf16-gdn-sum-recovery-20261205.json)
