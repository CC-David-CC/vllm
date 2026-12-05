# 05 BranchWrite

Both official reference profiles passed the authenticated BranchWrite checks
for text, still images and bounded two-frame video, including streaming,
cancellation, fork, save and fresh-server resume. FP8 also completed the
coding CLI workflow with two verified repairs. Commit `a415ce2e0` introduced
the connection to PCC's HTTP coordinator, text renderer and disk-backed store.

## Authenticated text

The test uses PCC `8978b45eaf18015abc08d64ae75d87b1c28253f6` and
BranchWrite `1aaa28e968bdad83a364f055c46ea5f3e0d32874` (0.1.0.dev75).
It runs each official checkpoint on one logical GPU with capacity 512,
MTP off, the Python Qwen4 tokenizer, and the default official chat renderer.
Both cache formats and PLE placement follow check-in 02. The service
advertises its native text and checkpoint capabilities and its actual
model and execution profile IDs.

The client sends “Count from one to one hundred in words.” and streams
four tokens. It forks that published head and generates eight more tokens
on the fork. On the source, a second stream triggers an authenticated
cancellation when the client receives text. The client verifies that the
source head and revision survived and the cancelled operation has no
durable result.

After restarting on the same port, a new process opens the captured
store. The client resumes the saved source and compares the token IDs
and the bytes of the final 248,320 FP32 logits with the warm fork. The
coordinator records actual forwards in the response. Restoring a saved
row and exporting the final row are the only two full-row transfers to
the driver during that cold continuation. Anonymous discovery returned
HTTP 401 and the client refused a mismatched model identity.

| Checkpoint | Cold tokens | Prefix forwards | Final full row SHA-256 |
| --- | ---: | ---: | --- |
| FP8 | 8 | 0 | `08d67eef35984ef58cfa3bbb9e29277721192fc5a7c84ffdf7f507f284eec45b` |
| BF16 | 8 | 0 | `9bb285b547665a198923306ea255a2f5c7faa9ed6cbf388ff666b0f4a90fed5a` |

On FP8, the eight-token warm fork took 0.315 s to generate, followed by
0.369 s to prepare its checkpoint for publication. The serialized native
state at that boundary was 136,805,408 bytes, plus the full FP32 logit row.
The warm HTTP request also transferred two full logit rows to the driver.
At that PCC revision the coordinator recognized a resident source by its
concrete Strata image type and reloaded vLLM sources from the shared pool.
Check-in 04 measures sustained decode from resident prompts over longer
turns.

## Reproduction

On `llm-60`, the run is under
`/mnt/fast_cache/work/pcc-qwen4-integration/vllm-branchwrite-release.fRna9N`.
Its `env.sh` supplies the pinned vLLM runtime, the PCC repository and
branching-context sources, and the actual BranchWrite client. Each
profile has separate client journals, server logs, checkpoints and a
`result.json` with both server PIDs, stream text, token IDs, counter
deltas, profile IDs and the full-row digest.

```bash
bash env.sh tools/pcc/branchwrite_text_probe.py fp8-repeat \
    --model /mnt/fast_cache/models/Qwen4-35B-A3B-FP8
bash env.sh tools/pcc/branchwrite_text_probe.py bf16-repeat \
    --model /mnt/fast_cache/models/Qwen4-35B-A3B
```

Each output directory must be new. For an interactive client, set
`PCC_API_KEY` in the server environment and give BranchWrite the same
key. Start the service with the same PCC and vLLM import paths.

```bash
bash env.sh tools/pcc/serve_text.py --model /mnt/fast_cache/models/Qwen4-35B-A3B-FP8 \
    --capacity 512 --store /path/to/store --port 8765 --trust-remote-code
```

## Resident source reuse

With vLLM `0c5eb2f4e` and PCC `607015d69`, the coordinator recognizes
the vLLM worker's resident image type. The same BranchWrite client repeated
the workflow for FP8 and BF16 with capacity 2,071 and speculation off.
For each checkpoint the client created a 67-token and a 2,055-token snapshot
through the authenticated HTTP API. All 248,320 persisted FP32 logits at
each boundary matched the independent Torch bytes.

| Eight-token continuation | Model forwards | Prefix forwards | Full logit rows exported |
| --- | ---: | ---: | ---: |
| Fork on the live worker | 8 | 0 | 1 (turn end) |
| Reopen the source after server restart | 8 | 0 | 2 (restore and turn end) |

Both precisions reproduced the final digests in the table above. Each
cancelled stream left its source head intact. The two runs and their
`result.json` receipts are under `vllm-branchwrite-resident.iR19y3` in
the same work directory on `llm-60`. To repeat in the pinned environment,
use a fresh output directory, the official checkpoint and the corresponding
independent Torch fixture directories from check-in 02.

```bash
python tools/pcc/branchwrite_text_probe.py "$OUT" --model "$MODEL" \
    --reference-fixtures "$SHORT_FIXTURE" "$LONG_FIXTURE"
```

## Constrained text across a restart

vLLM `54dfa9003` and PCC `5ce7c60` use PCC's existing grammar catalog,
token mask and persistent parser state. Enable the catalog with
`serve_text.py --grammar-store DIR`. The reference worker chooses the
highest raw logit among the legal token IDs and acknowledges the exact ID
it consumed. The coordinator can stream each token while its full logit
row stays on the worker until the turn ends. The optional catalog uses
`llguidance==1.9.1` and the checkpoint's tokenizer and stop IDs.

The probe registers a grammar with two colors and ten possible digits.
It compares an uninterrupted answer, a warm fork after two generated
tokens, and a continuation from the same point after restarting the server.
It also checks cancellation, refusing a different grammar on resume, and
agreement with a CPU grammar chooser on the raw partial row. A third worker
opens a copy of the canonical history with the numerical checkpoints omitted
to exercise the separate, explicit reconstruction path.

```bash
python tools/pcc/branchwrite_grammar_probe.py "$OUT" --model "$MODEL" \
    --reference-fixtures "$SHORT_FIXTURE" "$LONG_FIXTURE"
```

Both reference profiles passed on `llm-60` with capacity 2,071 and
speculation off. Both matched the independent Torch rows at 67 and 2,055
tokens. Both produced “red number 7 confirmed”. Resuming after two tokens
took five new forwards, including the final stop token, with zero prefix
forwards. The warm fork exported one full row and the fresh server exported
two. Both matched the uninterrupted terminal logits and recovered the saved
parser state. Cancellation and a mismatched grammar left their source heads
intact.

| Profile | Terminal full-logit SHA-256 | Explicit reconstruction forwards |
| --- | --- | ---: |
| FP8 | `28dbf619f3c0ebdc5db1818df95e97d8d886fb52f2e3c47940b29dde347ca556` | 30 |
| BF16 | `3241c38e7ad1f509611bfa10185768d863a1b85840623f36c7ea30c681df09f0` | 30 |

In each reconstruction store, strict restore of the missing checkpoint and
a rebuild without the required grammar both refused before any forward.
The explicit rebuild with the registered grammar reproduced the entire
original checkpoint payload digest. The run directory is
`vllm-grammar-release.Y2v8DC` under the work directory above.

BranchWrite's coding preset explicitly sends zero temperature and Min-P,
zero top-k and top-p of one. On `54dfa9003`, PCC returned HTTP 409 for
that request because it uses PCC's sampled controller even at zero
temperature. vLLM `ea5a83085` and PCC `00ba9de` bind the explicit
unfiltered greedy settings to the same masked-argmax worker. The
controller persists the explicit policy and keeps its draw cursor at
zero. Positive temperature and active sampling filters remain outside
this profile.

The probe above repeated with `--explicit-greedy` on both checkpoints.
It checked the partial saved controller (schema 3), CPU token selection,
all four independent Torch rows, and both terminal hashes in the table.
Each cold continuation again used five new forwards. Each explicit
30-position rebuild reproduced the original payload. Results are in
`vllm-explicit-greedy.gSyRU3/{fp8,bf16}/result.json`.

## Two coding candidates on the FP8 worker

The pinned BranchWrite CLI used the official FP8 checkpoint, MTP off,
capacity 6,144, explicit greedy settings and reasoning effort off.
The granted project had a subtraction bug in `calculator.py` and two
unchanged unit tests. The CLI read files, edited two private workspaces,
ran the permitted test command and selected the first verified candidate.
An independent invocation of the same tests passed in both workspaces.
The first used `return a + b` and the second used `return sum((a, b))`.
The source project retained its original subtraction.

The first CLI invocation stopped at its intentional 80-step budget, with
exit code 3 and status `step_budget_exhausted`. The test driver initially
treated that exit code as a failure. The continuation used the saved
workflow, its existing journals and a fresh authenticated server on the
same port and execution profile. It finished with status `complete` and both
candidates verified. All five pre-restart and all three post-restart model
calls forwarded exactly the newly appended and generated positions. The
first post-restart call added 643 positions to a 2,048-position source.
The two candidates finished at 3,378 and 3,365 positions.

The `workflow` subdirectory under `vllm-explicit-greedy.gSyRU3` holds
the CLI arguments and fixture in `qualification.py`, the fresh-server
continuation in `resume_qualification.py` and the per-request counter
comparison in `forward-audit.json`. A new run uses `branchwrite connect`,
`branchwrite code` with `--explore --thinking off --instructions compact
--max-steps 80 --select-candidate first`, the two approach strings and
the `python3 -m unittest -q` verification command. After restarting the
server, run `branchwrite resume "$STATE" --max-steps 450`.

## Retained still image in the vLLM worker

At `d46124626`, the reference profile accepts the 64 embeddings from
PCC's existing 256 × 256 synthetic image. The merged grid is 8 × 8 and
begins at logical position 17. Each image row has a temporal, height and
width coordinate. Logical sequence positions determine causal visibility
and which four-token groups have closed. The three image coordinates
determine the rotary embedding. The first text position after the
103-token prompt has logical index 103 and rotary coordinates (47, 47, 47).
The longer fixture appends the first 1,952 tokens of check-in 02's
repeating fixture to the same prompt, crossing the 2,048-token sparse
attention threshold.

The negative control enabled image input with the previous attention
arithmetic. On the short FP8 prompt it selected token 1919. Independent
Torch selected 760. The full-row difference was 13.125 maximum and
2.03572 RMS. Using logical visibility and all three rotary axes reproduced
the independent 248,320 logits exactly on both short runs.

The capture used vLLM's native image embedding cache and model state.
The independent Transformers decoder used the same hash-verified PCC
embedding, the original placeholder IDs for the lexical layers and
Transformers' own three-axis positions. A fresh worker opened the disk
file with the original grid binding, consumed zero prefix tokens and
continued for eight steps. Ordinary `LLM.generate` separately accepted
the embedding through its public API. All four public replays matched the
worker's frontier and eight subsequent full rows byte for byte. This
experiment measures language execution from retained encoder output.
The binding checks rejected an incorrect digest, a 4 × 16 declaration
for the 8 × 8 embedding, a replaced placeholder and a shifted offset.

| Weights | Positions | Original vs. Torch max / RMS | Disk bytes | Restored vs. original max / RMS |
| --- | ---: | ---: | ---: | ---: |
| FP8 | 103 | 0 / 0 | 136,805,856 | 0 / 0 |
| BF16 | 103 | 0 / 0 | 138,894,760 | 0 / 0 |
| FP8 | 2,055 | 0.765625 / 0.147672 | 159,445,512 | 0 / 0 |
| BF16 | 2,055 | 0 / 0 | 161,882,584 | 0 / 0 |

The original long FP8 prefill exceeded the frozen 0.05 maximum and
0.005 RMS limits. Its ordered top five still matched Torch. At the long
frontier, both precisions resumed at rotary coordinates (1999, 1999, 1999).
With the same source, the authenticated text probe reproduced the four
frozen independent rows at 67 and 2,055 tokens. Each restarted server
reproduced the eight-token warm fork with eight new forwards. The six
cache I/O and Torch reference tests and PCC's 58 G0 cases also passed.

Use the check-in 02 environment on `llm-60` with PCC's
`experimental/branching_context/src` on `PYTHONPATH`. In
`/mnt/fast_cache/work/pcc-qwen4-integration/vllm-mixed-qsa.LD1ahs`,
`disk.sh` runs the short fixture and `long.sh` constructs and runs the
long fixture. The commands below reproduce the short FP8 arm. For BF16,
use the BF16 checkpoint, `--engram disk` and `--indexer-dtype auto`.

```bash
export VLLM_USE_DEEP_GEMM_E8M0=0
model=/mnt/fast_cache/models/Qwen4-35B-A3B-FP8
embedding=/mnt/fast_cache/work/pcc-qwen4-integration/qwen4-vision-probe.3KQ6Yb/native.sve
fixture=tools/pcc/fixtures/qwen4-image.json
trial=$(mktemp -d)
flags=(--model "$model" --engram gpu --indexer-dtype fp8 --moe-backend triton
       --gdn-prefill-backend triton --reference-arithmetic)
.venv/bin/python tools/pcc/probe.py capture "$trial" "${flags[@]}" \
    --image-fixture "$fixture" --embedding "$embedding"
.venv/bin/python tools/pcc/probe.py reopen "$trial" "${flags[@]}"
.venv/bin/python tools/pcc/probe.py public "$trial" "${flags[@]}" --embedding "$embedding"
.venv/bin/python tools/pcc/probe.py check "$trial"
.venv/bin/python tools/pcc/torch_reference.py "$trial/state.safetensors" \
    --model "$model" --embedding "$embedding" --output "$trial/independent"
```

### Sparse block selection on the long FP8 image prompt

The first changed block selection was at decoder layer 3, logical position
2,054. With identical projected indexer inputs, the vLLM reference worker
excluded compressed block 328 and Torch excluded block 152. The first
three expert layers had identical input and output rows. In layer 3,
the input to the expert block had already changed at that one position.

Commit `e7277c398` uses the reference attention's BF16 rotary arithmetic
for the image-enabled sparse indexer's queries and pooled keys. It rounds
each product before adding the two rotated components. It retains vLLM's
paged indexer, scoring, stable selection and cache layout. A controlled
replay changed only that rotary calculation. Three of the 80 inspected
mask sets differed before the change and all 80 matched afterward.
Every expert input and output row across 40 layers then matched the
independent run's per-token hashes. The original full-row FP8 SHA-256
changed to the independent Torch value
`79390b5a2c44934213d85aeb11feb5534b5b6612b1aab5c11a61a6768f153d20`.
The original and controlled traces are under `vllm-mixed-qsa.LD1ahs`
in `audit-image.sh`, `compare-audit.py` and `audit-summary.json`.

On the committed numerical path all four image frontiers matched their
previously saved independent Torch rows byte for byte. In all four runs
the original and fresh-process continuation and ordinary public generation
matched across nine full rows, with zero prefix work during restore.
`qualify.sh`, `qualify-remaining.sh` and the four `*-oracle.json`
files in `vllm-image-indexer.PKmXTC` reproduce these comparisons.

The image-enabled worker also ran the two original plain-text prompts
through public generation. Both precisions matched all nine historical
text-only rows at 67 positions. On the 2,055-token text fixture, both
matched the independent frontier. Comparing later rows against the old
text-only execution profile first found a difference at decode step one
for FP8 and step five for BF16. Commit `680a608aa` gives the corrected
image execution profile its own disk identity, `exact-shape-image-rope-v1`.
The text-only profile continues to use `exact-shape-v1`.

At `680a608aa`, each new 2,055-position image checkpoint was opened in a
fresh GPU worker. The worker first attempted the old image checkpoint
at the same position and precision. The arithmetic identifier was the
only differing profile field. Each attempt refused before any forward
or request registration. Each worker then opened its current checkpoint,
performed zero prefix forwards and reproduced all nine public logit rows.
The new files held 159,445,528 bytes for FP8 and 161,882,592 for BF16.
`vllm-bound-image-profile.37Ol2Z/bound.sh` and the two
`incompatible.json` receipts record both cases.

## Authenticated still-image recovery

Engine `a6a073f16` and PCC `f9d81dc` use the existing PCC image encoder,
content-addressed embeddings and immutable input history. The optional
`--vision-config` service profile passes the retained embedding and grid
to vLLM. On an existing branch, incremental prefill ends at the last new
image's closing delimiter. Each following text token uses direct decode.
This boundary can be recovered from canonical history after all numerical
checkpoints are lost.

BranchWrite uploaded two distinct 256 × 256 PNGs. Its 103-position root
matched all 248,320 independent Torch logits for each precision. From
that root it streamed two grammar-constrained answers. An interrupted
stream left the source head intact. From the 105-position branch it
appended a second image. A new server reopened that branch and repeated
the append in 84 new forwards, with zero prefix forwards. The accepted
tokens, canonical history and complete 189-position logit row matched
the warm result. The original root and sibling retained their rows.
Changing the second image while keeping the output tokens fixed changed
the terminal logits in both precisions.

Each profile then attempted strict restore in a copy of the store
with the numerical manifests and state files removed.
Strict restore refused the missing numerical payload without a forward.
Explicit reconstruction consumed 103 positions for the root and 189 for
the descendant. It reproduced each original numerical payload SHA-256,
full logits and controller.

| Precision | Root state bytes | Two-image state bytes | Two-image full logit SHA-256 |
| --- | ---: | ---: | --- |
| FP8 | 136,806,088 | 136,806,776 | `1acbea8514669ac3b97eeca79723fa0e6e5452185bf81892fe4cd3d9b09f0164` |
| BF16 | 138,894,992 | 138,895,688 | `2468abade846c94ec1f00ab3dc98a8d43f97b98fa01c1c74499a2cd4ecca5244` |

The state sizes exclude PCC's separate 993,280-byte full logit row.
The GPU run directory is `vllm-image-branchwrite-release.wvOTVW` under
the check-in 04 work directory. Its `qualify.sh` runs both precisions.
Each precision's `result.json` records the image-sensitive control and
the recovered frontier hash. Its `cpu.sh` passed 44 tests and 42 subtests
covering checkpoint I/O, reference arithmetic, selection, and PCC media
bindings and schedules. PCC's G0 suite passed 58 cases.

Run the following in the check-in 02 environment on `llm-60` with the
pinned PCC server and BranchWrite client on `PYTHONPATH`. The frozen oracle
is the independent short-image row from the preceding section.

```bash
.venv/bin/python tools/pcc/branchwrite_image_probe.py "$trial" \
    --model "$checkpoint" --vision-config "$encoder_config" --oracle "$comparison_json"
```

## Bounded video through BranchWrite

Engine `861e03bc9` uses PCC's existing two-frame CFR MP4 protocol. Start
the service with `--two-frame-video --vision-config "$encoder_config"`.
The pinned CPU projector consumes both frames in one temporal patch.
vLLM receives the original video token IDs and a native `video_grid_thw`
feature. Its embedding mask covers the pad cells between the two vision
delimiters. The timestamp and delimiters keep their text embeddings.

The fixture is a 256 × 256 MP4 with two frames at 2 fps. Its 64 retained
rows match the previously checked temporal projector payload byte for
byte. That projector's 131,072 FP32 values had 0.004742 maximum difference
and 0.000455 RMS against the independent temporal encoder. The language
comparison feeds the same retained rows into both engines. It uses the
full 248,320 logits and the frozen 0.05 maximum and 0.005 RMS limits.

BranchWrite `1aaa28e96` has a typed context API. The harness uploads
the binary clip to the authenticated PCC video endpoint, checks the
receipt and uses `CowClient.load_context` to bind the returned video ID
to a branch. A forged upload digest was refused. Two forks streamed
different constrained text. Cancelling a third stream preserved its
source head. A fresh server then continued the original root.

For each precision, all 248,320 logits at the 108-position video root
matched independent Torch byte for byte. All three position axes matched
Transformers at the root and at the 128-position terminal boundary.
Each fresh server performed 20 new forwards with zero prefix work and
reproduced the warm sequence and terminal row. In a separate store,
strict restore rejected missing files and same-length, one-byte corruptions
at both boundaries before running a forward. Explicit reconstruction
reproduced the original numerical payloads in 108 and 128 forwards.

| Precision | Root max / RMS vs Torch | Terminal full logit SHA-256 |
| --- | ---: | --- |
| BF16 | 0 / 0 | `b76a43d1d3bad6e680b65664072953006d9fdf3c602211e37cc2da4eaf9e299b` |
| FP8 | 0 / 0 | `a78a4c9cba3ae02256c90f1e03f0a55a05776a954d3cac8563979a68417f5e3c` |

Run `qualify.sh` in `vllm-video-branchwrite.y8WwMB` on `llm-60` under
the check-in 04 work directory. Use this command for one precision.

```bash
.venv/bin/python tools/pcc/branchwrite_video_probe.py "$trial" \
    --model "$checkpoint" --vision-config "$encoder_config" \
    --clip "$clip" --reference-embedding "$temporal_sve"
```

## Tested scope

The two-candidate coding workflow has been exercised on FP8. The BF16
result covers constrained text through the authenticated client.
The media runs use the pinned PCC projector and greedy constrained text.
The video upload used the PCC HTTP endpoint. The pinned BranchWrite client
has a convenience upload method for still images.
