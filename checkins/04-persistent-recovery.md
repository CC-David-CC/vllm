# 04 Persistent recovery

Status pending. The isolated fresh-process recovery gate passed for BF16
and FP8 at 2,055 tokens.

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
