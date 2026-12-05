# 06 Native Qwen4 MTP

In progress. The MTP-off reference engine has full-logit and cold-restart
evidence in check-ins 02 through 05. The backend currently enables only
depth zero.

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
The qualified engine retains its depth-zero guard. The working directory
above contains `diagnose.sh`, `diagnose.log` and the scratch source.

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

## Open qualification

Positive-depth acceptance requires the target's complete next-token rows
and committed tokens to match the depth-zero oracle on the same history.
Rejected proposals and cancellation must preserve the consumed boundary.
A fresh process must reopen the target and draft state without prefix
forwards and reproduce the uninterrupted continuation.
