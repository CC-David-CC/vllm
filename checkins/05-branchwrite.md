# 05 BranchWrite

Partial. Commit `a415ce2e0` connects the vLLM reference worker to PCC's
HTTP coordinator, text renderer, workspace and disk-backed store. BranchWrite's
ordinary HTTP client can prepare text, stream greedy output, cancel a request,
fork a saved head and resume it after the server restarts.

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

## Open scope

Tool-based coding and selection between independently verified repairs
require a separate BranchWrite CLI workflow.
Image and video admission are disabled on the vLLM text worker. Each
needs its encoder, native input state, independent reference and restart
evidence.
