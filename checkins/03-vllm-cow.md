# 03 Resident copy-on-write forks

The numerical fork passed the tests below on `llm-60`. PCC controller
integration and the full branch lifecycle are under qualification.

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
One process consumes a prefix once. Each of two children then consumes
eight different-from-its-sibling tokens, alternating with the other
child. The test repeats from the retained root with the order reversed.
A separate public vLLM process replays the prompt for each future and
returns every raw vocabulary logit at all nine frontiers.

| Model | Prefix tokens | Shared resident bytes | Private bytes per child after eight writes | Scheduler pages copied on first write |
| --- | ---: | ---: | ---: | ---: |
| BF16 | 1,088 | 22,978,560 | 137,871,360 | 5 |
| BF16 | 2,055 | 22,978,560 | 137,871,360 | 6 |
| FP8 | 1,088 | 22,630,400 | 135,782,400 | 5 |
| FP8 | 2,055 | 22,630,400 | 135,782,400 | 6 |

The shared scheduler page in each case is backed by the same device
addresses in the root and both children. The quantities above count the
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
