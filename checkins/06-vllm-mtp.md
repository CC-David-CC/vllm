# 06 Native Qwen4 MTP

Both official checkpoints passed native MTP text qualification on `llm-60`
at depths zero through three. The public vLLM scheduler and the authenticated
PCC service reproduced the depth-zero tokens and full logits. Fresh
processes resumed interrupted turns, rejected drafts, constrained-token
histories and divergent branches on either side of a page boundary.
The reference service uses one synchronous sequence on a single GPU.

## Official checkpoint configuration

On llm-60, vLLM at `a6a073f16` resolved the trained `Qwen4ExpMTP`
draft model from each official checkpoint at requested depths 1, 2, 3
and 4. Each configuration passed through the ordinary EngineArgs parser.
The fork's reference decoder accepted depth zero and explicitly refused
all four positive depths for both precisions. The check used a 256-cell
capacity, a single eager sequence on one GPU, BF16 attention KV, stable
Torch block selection, the Triton expert layout and FP32 FP8 scales.
FP8 used GPU lexical embeddings and the E4M3 indexer. BF16 used
disk-backed lexical embeddings and the BF16 indexer.

The configuration results are recorded in `config-result.json` under
`vllm-mtp-reference-diagnostic.3lMJ76` in the check-in 04 work directory.
Run the following from the pinned image release directory on llm-60.

```bash
trial=../vllm-mtp-reference-diagnostic.3lMJ76
bash env.sh - "$trial/config-result.json" < "$trial/config-check.py"
```

## Reference worker startup

An isolated FP8 diagnostic enabled the native depth-three proposer and
bypassed the reference decoder's configuration guard. During engine
startup, the GDN reference implementation requested the ordinary recurrent
state indices while the speculative batch supplied speculative state
indices. The worker stopped at the assertion in `ReferenceGDN.forward`
during the runner's dummy forward. It produced no user tokens or logits.
The working directory above contains `diagnose.sh`, `diagnose.log` and
the scratch source for this earlier experiment.

## Native FP8 control

The native vLLM target at `a6a073f16` ran the 67-token check-in 02
fixture at depths zero and three on the same GPU. The runs used the
official FP8 checkpoint, BF16 attention KV, E4M3 indexer, FP32 expert
scales, stable sparse block selection, Triton experts and eager execution.
Each fresh engine returned nine complete raw FP32 rows through
`LLM.generate` with greedy sampling. Each row covered all 248,320 token
IDs. Repeated sampled-token entries had identical bits.

At depth three the native proposer drafted 12 tokens in four windows.
The target accepted four, with counts of three, one and zero at draft
positions one through three. The two target runs agreed byte for byte
at the prompt boundary. Both exceeded the independent Torch limits there
with 2.93066 maximum and 0.45225 RMS error. The first forward after
the prompt had 2.51172 maximum and 0.39854 RMS error between depths,
with identical input IDs. The first six emitted tokens agreed. On the
seventh token the depth-zero engine chose ID 257 and depth three chose
ID 262. Comparisons of logits end at that decision while the input
histories still match.

Repeating both depths in two more fresh processes reproduced every row
hash, all token IDs and the depth-three proposal and acceptance counts.
The repeated evidence is under `native-repeat`.

The GPU directory above contains the full rows in
`native-depth{0,3}.safetensors` and metrics in `native-depth{0,3}.json`.
The probe SHA-256 is
`1242345c7a50ace9d23a0b805f4b59d19c400e813c7bb7c44321535467472fad`.
Run the following from that directory.

```bash
for depth in 0 3; do
    bash ../vllm-image-branchwrite-release.wvOTVW/env.sh "$PWD/native-control.py" "$depth"
done
```

## Native proposer with reference verification

Engine `06aaa58ac9153c9265977aff5e6c819a2ccb122d` uses the vLLM
proposer and rejection sampler. Its single-sequence reference target runs
each candidate through the same one-token projections and attention extent
as depth zero. It stores each candidate's GDN recurrent state in the native
slot and retains every candidate convolution window for GDN and PLE.
The next verification selects the last accepted state. The drafter receives
the per-position target hidden states from the complete window.

An FP8 layer trace at position 72 isolated the first difference on a
committed token under asynchronous scheduling. The first 23 decoder
layers agreed. Layer 23's indexed attention used a CPU upper bound of 76
for a 73-position history. Its output differed, and the full row had
0.484375 maximum error. With synchronous scheduling the same attention
used length 73 and its output digest matched depth zero. All nine output
IDs had agreed even in the failing run. The traces are in
`vllm-mtp-serial-verify.Kiee8z/{off,on,sync}-trace.jsonl` on `llm-60`.

All 16 public `LLM.generate` cases matched nine greedy IDs and nine full
rows on the RTX PRO 6000. Every row contains 248,320 FP32 logits. Each
prompt frontier matched independent Torch byte for byte. The eight
continuation rows matched the depth-zero trajectory. Each process handled
the short and long prompts in sequence with capacity 2,071. Counts below
are per-request differences in the native accepted and proposed counters.

| Precision | Prompt tokens | Depth 0 | Depth 1 accepted / proposed | Depth 2 accepted / proposed | Depth 3 accepted / proposed |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP8 | 67 | 0 / 0 | 3 / 5 | 4 / 8 | 4 / 12 |
| BF16 | 67 | 0 / 0 | 2 / 6 | 3 / 10 | 3 / 15 |
| FP8 | 2,055 | 0 / 0 | 4 / 5 | 6 / 8 | 7 / 12 |
| BF16 | 2,055 | 0 / 0 | 4 / 5 | 5 / 8 | 5 / 12 |

Use the capture inputs from check-in 02 in a new output directory and
the corresponding model, indexer and embedding placement from that
check-in. This invocation verifies every vocabulary entry, token ID and
the speculative counters.

```bash
.venv/bin/python tools/pcc/probe.py public "$trial" --model "$model" \
    --mtp-depth 3 --reference-arithmetic --engram "$engram" \
    --indexer-dtype "$indexer" --indexer-topk torch --moe-backend triton \
    --gdn-prefill-backend triton
```

The GPU run is in `vllm-mtp-reference-depths-20261205`. Run `bash pair.sh` there
to repeat both prompts at all four depths. FP8 used GPU lexical
embeddings and an E4M3 indexer. BF16 used disk-backed lexical embeddings
and a BF16 indexer. Both used BF16 attention KV and MTP's single trained
draft model. The CPU suite passed 15 tests covering recurrent slot selection,
all four possible acceptance offsets at depth three, checkpoint integrity
and the existing independent Torch and retained-video controls.

The initial depth-four FP8 experiment reported a CUDA memory access error
before it returned any request logits. The cause remains open. The reference
engine checks the requested depth before executing it. The host's
`config-check.py` verified that both official profiles accept depths zero
through three with synchronous scheduling, refuse depth four, and refuse
asynchronous depth three.

## Checkpoint after a rejected proposal

Probe `60f8adb7676689c291c273ec18db5f003c022711` saves the consumed
history, original prompt length, frontier logits, next token, pending
draft IDs and accepted length (including the correction token). The state
file contains each native target and draft page. This includes the draft
layer's raw index keys, compressed keys and attention cache. The worker
saves at the first rejected proposal while there are still committed
tokens to compare.

The cold directory starts with only `state.safetensors`. A fresh worker
allocates different physical pages, restores the tensors and registers
the request in a zero-token step. The offline comparison verifies every
new target input position, proposal, sampled token and full verified row
against the uninterrupted windows. It also compares all committed rows
with an independently recorded depth-zero trajectory. Only the offline
checker reads that trajectory.

| Precision | Prompt length | Restored position | Final position | Post-restore windows | Target rows compared after restore, including rejected candidates |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP8 | 67 | 70 | 75 | 3 | 10 |
| BF16 | 67 | 70 | 75 | 4 | 13 |
| FP8 | 2,055 | 2,060 | 2,063 | 2 | 4 |
| BF16 | 2,055 | 2,058 | 2,063 | 3 | 8 |

The run directory on `llm-60` is `vllm-mtp-disk-final.g3Lmxo` under
`/mnt/fast_cache/work/pcc-qwen4-integration`. Run
`bash run.sh fp8-3-2055 bf16-3-2055 fp8-3-67 bf16-3-67` in a fresh
copy. Each case records the worker identities, physical page tables,
forwarded positions, draft windows and SHA-256 of every verified row.

The first long FP8 reopen at `fd3431e43` restored the right frontier
and terminal row. Its first verification window accepted one token fewer.
Registration had put previously generated IDs and the pending seed in
vLLM's prefill range. At `60f8adb76`, registration loads the original
prompt, stages the sampled history separately and sets its total length.
The first window then matched both accepted tokens and every verified row.
The failing run is retained in `vllm-mtp-disk-release.oWCoXI/fp8-3-2055`.

Use the model and cache arguments from the public run above. Run each
step in a separate process. `oracle` is the matching check-in 02 directory
containing the depth-zero `public.json`.

```bash
flags=(--mtp-depth 3 --model "$model" --reference-arithmetic
       --engram "$engram" --indexer-dtype "$indexer" --indexer-topk torch
       --moe-backend triton --gdn-prefill-backend triton)
.venv/bin/python tools/pcc/probe.py mtp-capture "$trial" --tokens "$length" "${flags[@]}"
mkdir "$trial/cold"
cp "$trial/state.safetensors" "$trial/cold/"
.venv/bin/python tools/pcc/probe.py mtp-reopen "$trial/cold" "${flags[@]}"
cp "$trial/cold/mtp-reopen.json" "$trial/"
.venv/bin/python tools/pcc/probe.py mtp-check "$trial" --oracle "$oracle"
```

## Interrupting a verified window on the worker

A second worker experiment cut the first depth-three verification window
at positions 68 and 69 of the 67-token fixture. In both precisions the
native sampler had already returned three tokens including the correction.
The experiment kept only the delivered prefix, selected its recurrent
slot and discarded its pending proposals. The next forward consumed one
new token with speculation suppressed for that step. The native proposer
then supplied new drafts for the shortened history.

The control limited the initial verification to the same delivered length.
For each of the four comparisons the cut and control matched the frontier,
all subsequent proposals, every verified row and the terminal history.
The committed rows also matched depth zero through position 75. The first
forward after the cut began at the saved cursor in all four runs.

Run `bash env.sh interrupt.py fp8` and `bash env.sh interrupt.py bf16`
under `vllm-mtp-interrupt.iYLQEH` on the same host. This experiment used
the worker and restore logic at `60f8adb76` with an in-process simulated
interrupt.

## Authenticated MTP turns and interruption

vLLM `8296a264d45d9b4602e304c4515533f9fce0674a` and PCC
`4706829492b722eb997a96f8d47ba65670b87929` ran on the RTX PRO 6000
with a 2,071-position capacity. The service used synchronous native
MTP, BF16 attention KV and the reference arithmetic from check-in 02.
FP8 used the E4M3 indexer and GPU lexical embeddings. BF16 used the BF16
indexer and disk-backed lexical embeddings.

The authenticated client streamed four tokens, forked the consumed
snapshot and generated eight more. Cancelling a second stream preserved
the source head. A new server resumed that head with zero prefix forwards.
All six cases reproduced the eight depth-zero token IDs and its 248,320
terminal logits byte for byte. The original 67- and 2,055-token frontiers matched
independent Torch for both formats.

| Weights | MTP depth | Committed tokens | Verified target positions | Accepted / proposed drafts | Full rows exported, warm / cold |
| --- | ---: | ---: | ---: | ---: | ---: |
| BF16 | 1 | 8 | 8 | 4 / 4 | 1 / 2 |
| FP8 | 1 | 8 | 8 | 4 / 4 | 1 / 2 |
| BF16 | 2 | 8 | 9 | 6 / 6 | 1 / 2 |
| FP8 | 2 | 8 | 9 | 6 / 6 | 1 / 2 |
| BF16 | 3 | 8 | 8 | 6 / 6 | 1 / 2 |
| FP8 | 3 | 8 | 9 | 5 / 6 | 1 / 2 |

A separate PCC controller test forked at each of the first eight
generated positions. Every full row matched the depth-zero trajectory.
It then interrupted after two delivered tokens, published that cut, and
reopened it in a fresh process. The next six tokens, terminal row,
controller digest and native verification schedule matched the warm
continuation. All 12 cases restored their saved frontier with zero prefix
forwards. The table counts target positions verified after reopening to
deliver six additional tokens.

| MTP depth | BF16, 67-token prompt | BF16, 2,055 | FP8, 67 | FP8, 2,055 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 10 | 7 | 8 | 7 |
| 2 | 13 | 8 | 10 | 8 |
| 3 | 17 | 10 | 13 | 10 |

On `llm-60`, the commands below run from
`/mnt/fast_cache/work/pcc-qwen4-integration/vllm-mtp-service-qualification.56kmn4`
in a copy with empty output directories. The audit matched 3,852 vLLM
and 451 PCC source blobs to the two commits. The vLLM CPU suite passed
31 cases and the PCC selected-token suite passed seven.

```bash
bash matrix.sh http-bf16-3 turn-fp8-3 turn-bf16-3 http-fp8-3 \
    turn-fp8-1 turn-bf16-1 turn-fp8-2 turn-bf16-2 \
    http-fp8-1 http-bf16-1 http-fp8-2 http-bf16-2
```

### Constrained generation and page boundaries

With depth three configured, the llguidance 1.9.1 constrained-token path
selected one legal target token per forward. It proposed zero drafts.
Both precisions stopped on the seven-token depth-zero answer. Cancelling
another stream preserved its branch. Each fresh server resumed after two
tokens and consumed exactly five new positions. The final controller and
248,320 logits matched uninterrupted generation. Removing the numerical
checkpoint required explicit reconstruction with the saved parser. Each
reconstruction consumed 30 positions and reproduced the original payload.

Two independent futures started from a 2,173-token root. One stopped at
position 2,176, the other at 2,177. After seven capture-side cache evictions,
a cold worker reopened the branches in reverse order. Both full rows at
the saved positions and both terminal rows at 2,181 matched the forced-token
depth-zero replay. The five-token left continuation verified 17 target
positions, and the four-token right continuation verified four, in both
precisions. All nine committed positions were new. The original root
remained exact. Releasing the snapshots returned all 618 BF16 or 1,129
FP8 free pages.

On the same GPU, the final MTP-off HTTP regression reopened the saved head
and reproduced the original eight tokens and terminal row for both
checkpoints with eight forwards. The cold path exported two full rows,
including the restored frontier. The release keeps depth four disabled.
Serving throughput is measured in check-in 07.

Run the grammar cases in the service directory above. The page and depth-zero
cases ran under `vllm-mtp-service-boundaries.MsHfSY` in the same work
directory. The latter used the same engine and PCC commits with the boundary
probe from vLLM `3726d05ec`. Both source audits covered 3,852 vLLM blobs
and 451 PCC blobs.

```bash
bash matrix.sh grammar-fp8-3 grammar-bf16-3
# In the page-boundary work directory
bash boundary-06.sh
```

[Service, grammar and page receipts](https://github.com/CC-David-CC/Private_Context_COW/blob/qwen4-35b-a3b-integration/experimental/branching_context/evidence/runs/qwen4-vllm-mtp-service-20261205.json)

## BF16 cached GDN reduction

With `--reference-gdn-sum`, the official BF16 worker at `6758fe9cf`
matched its corrected depth-zero public target on the 67- and 2,055-token
fixtures at each speculative depth. Every arm checked nine full rows and
a turn interrupted after two tokens. Each new process restored the
interrupted row with zero prefix forwards, committed the same next six
IDs and matched the uninterrupted terminal row and controller. Extra
target positions verified during speculation are included in the counts.

| Depth | Target forwards for six committed tokens after the 67-token fixture's cut | Target forwards after the 2,055-token fixture's cut |
| ---: | ---: | ---: |
| 1 | 10 | 7 |
| 2 | 13 | 8 |
| 3 | 17 | 10 |

On `llm-60`, run `tools/pcc/mtp_turn_probe.py` in `capture` and
`reopen` modes with `--reference-gdn-sum`, the depth and the depth-zero
public oracles recorded in `vllm-bf16-gdn-release.GDI3F4/release.sh`.
A separate SHA-256 readback checked the six stored payloads and
interrupted frontier rows against the depth-zero oracles.
[Per-depth restart and continuation evidence](https://github.com/CC-David-CC/Private_Context_COW/blob/qwen4-35b-a3b-integration/experimental/branching_context/evidence/runs/qwen4-vllm-bf16-gdn-sum-recovery-20261205.json)
