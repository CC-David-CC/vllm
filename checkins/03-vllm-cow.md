# 03 Resident copy-on-write forks

Both MTP-off reference profiles passed the resident COW gate on `llm-60`.
Two children shared the same complete GPU pages, wrote private tails,
and matched both independent continuations with zero repeated prefix
forwards. The controller and broader release gates are recorded below.

Commit `345644c38` transfers the pages of a consumed request into an
immutable resident snapshot. It retains the native block-pool references
and retires the source request. Each writable child adopts complete
attention pages before admission. The existing vLLM worker copies mutable
recurrent and convolution state, the raw-key ring, and any partially
filled attention page into child-owned pages before its first forward.
The source and destination stay pinned until that dispatch completes.
Each child can then grow through the same cache manager.

## Physical sharing and independent replay

The test uses the single-sequence, eager, MTP-off profiles from check-in 02.
One process consumes a prefix once. The left child then consumes token
123 eight times and the right child consumes token 400 eight times,
alternating writes. The test repeats from the retained root with the order reversed.
A separate public vLLM process replays the prompt for each future and
returns every raw vocabulary logit at all nine frontiers.

| Model | Prefix tokens | Shared resident bytes | Private bytes per child after eight writes | Scheduler pages copied on first write |
| --- | ---: | ---: | ---: | ---: |
| BF16 | 67 | 0 | 137,871,360 | 6 |
| BF16 | 1,088 | 22,978,560 | 137,871,360 | 5 |
| BF16 | 2,055 | 22,978,560 | 137,871,360 | 6 |
| BF16 | 2,173 | 22,978,560 | 160,849,920 | 6 |
| FP8 | 67 | 0 | 135,782,400 | 6 |
| FP8 | 1,088 | 22,630,400 | 135,782,400 | 5 |
| FP8 | 2,055 | 22,630,400 | 135,782,400 | 6 |
| FP8 | 2,173 | 22,630,400 | 158,412,800 | 6 |

At 67 tokens the root has only an open attention page. The longer
fixtures share one complete page at identical GPU addresses in the root
and both children. Eight appends from 2,173 cross the 2,176 boundary and
allocate another private page for each child. The quantities above count the
byte ranges in the canonical vLLM cache views. The 1,088-token prefix ends
at a full attention page. At token 2,055 each child also copies the open
attention page. Every retained root and untouched sibling passed a byte
hash check after each write. All nine 248,320-logit rows matched the
public oracle byte for byte in both orders. The branch forward positions
start at the consumed prefix length. Returning both branches and the
root restored all 63 originally free scheduler pages. An injected
cancellation and a fork refused for lack of pages also restored ownership.

The exact commands and per-step results are in
`/mnt/fast_cache/work/pcc-qwen4-integration/vllm-cow-qualification.mXCIn5`
on `llm-60`. Run `bash test-cow.sh` there to repeat both profiles.
`verified-source.log` records the source check. Each fixture's
`cow.json` includes page IDs, device addresses, byte sizes, copies,
positions and hashes. `cow-oracle.json` contains the public replay, and
`cow-check.json` records equality and repeated prefix work.

## PCC controller and fresh-process branch resume

At fork commit `4bc9f4c6c`, PCC's unmodified `BranchingModel` and `Store`
from `Private_Context_COW` commit `8978b45` drove the vLLM backend. Each
precision used a 2,055-token root. Both branches matched the separate
public vLLM replay at all nine full rows. The test checked the sampler's
draw cursor after every accepted token, a stale head update, an idempotent
save retry, rewind, a nested feed and cancellation before publication.

A second driver and GPU worker reopened the saved left branch after its
third token. Loading the saved full logits and sampler cursor consumed zero
prefix tokens. The next five forwards reproduced all five canonical
snapshot IDs and all five full logit rows in both precisions.
Run `bash test-branch-model.sh` under
`/mnt/fast_cache/work/pcc-qwen4-integration/vllm-pcc-api.e6FIQS` on
`llm-60`. Each precision has separate `capture.json` and `reopen.json`.
A separate public vLLM process then forced three tokens 123 followed by
two tokens 400 using trace replay. At the nested frontier all 248,320
logits matched the PCC result for both checkpoints. The trace also matched
the first four left-branch logit rows. Run `bash nested.sh` in the same
directory for the `nested-oracle` commands and inspect
`{bf16,fp8}-2055/nested-oracle.json`.

## Controller lifecycle and shared-store gates

Both qualified runtimes held the same restored parent across two concurrent
PCC callers. One child stopped on a two-token DFA sequence and the other
on the official Qwen4 EOS. The idle and stopped paths consumed no additional
tokens. The parent kept its sampler cursor and full logits, and releasing
all cache entries returned the native pool to its original free-page count.
The two `recovery-faults.json` files under `vllm-pcc-api.e6FIQS` contain
the grammar, stop progress, RNG cursors and worker counters.

PCC's unmodified `scripts/verify.py --gate G0 --no-write` at `8978b45`
passed all 58 model-free cases. The G1–G5 release runner uses a separate
frozen native backend profile and oracle. The vLLM fixtures in this
check-in have their own raw evidence and targeted checks. Cumulative
G1–G5 certification remains open.

The same-store cold sibling test in check-in 04 also preserved both heads
after resident eviction and restart at adjacent page boundaries.
